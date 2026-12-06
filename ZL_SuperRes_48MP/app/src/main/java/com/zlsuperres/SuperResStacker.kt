package com.zlsuperres

import android.content.Context
import androidx.exifinterface.media.ExifInterface
import org.opencv.android.Utils
import org.opencv.core.*
import org.opencv.features2d.ORB
import org.opencv.imgcodecs.Imgcodecs
import org.opencv.imgproc.Imgproc
import org.opencv.calib3d.Calib3d
import java.io.File
import java.util.Collections
import kotlin.math.max

/**
 * Sequential, disk-backed multi-frame stacker.
 *
 * The output is a 2x Lanczos enlargement with aligned-frame noise reduction.
 * It is not a claim of 2x true optical resolving power: the Xperia's sensor,
 * lens, Camera2 burst support and inter-frame subpixel shifts determine that.
 *
 * Memory is bounded by processing output in horizontal strips. ORB features
 * are extracted at a reduced working scale; only one decoded source frame and
 * one strip accumulator are resident at a time.
 */
class SuperResStacker(private val context: Context) {
    private val outputScale = 2.0
    private val tileRows = 256 // output rows; limits float accumulator footprint
    private val maxFeatures = 900

    fun stack(frames: List<File>, onProgress: (Int) -> Unit): File {
        require(frames.size >= 2) { "At least two captured frames are required." }
        val first = Imgcodecs.imread(frames.first().absolutePath, Imgcodecs.IMREAD_COLOR)
        require(!first.empty()) { "Cannot decode reference frame." }
        val sourceWidth = first.cols()
        val sourceHeight = first.rows()
        val outWidth = (sourceWidth * outputScale).toInt()
        val outHeight = (sourceHeight * outputScale).toInt()

        val referenceGray = Mat()
        Imgproc.cvtColor(first, referenceGray, Imgproc.COLOR_BGR2GRAY)
        val orb = ORB.create(maxFeatures)
        val refKeypoints = MatOfKeyPoint()
        val refDescriptors = Mat()
        orb.detectAndCompute(referenceGray, Mat(), refKeypoints, refDescriptors)

        val transforms = ArrayList<Mat>(frames.size)
        transforms.add(Mat.eye(3, 3, CvType.CV_64F))
        val matcher = org.opencv.features2d.BFMatcher.create(Core.NORM_HAMMING, false)

        for (i in 1 until frames.size) {
            val current = Imgcodecs.imread(frames[i].absolutePath, Imgcodecs.IMREAD_COLOR)
            if (current.empty()) {
                transforms.add(Mat.eye(3, 3, CvType.CV_64F))
                continue
            }
            val gray = Mat()
            Imgproc.cvtColor(current, gray, Imgproc.COLOR_BGR2GRAY)
            val kp = MatOfKeyPoint()
            val desc = Mat()
            orb.detectAndCompute(gray, Mat(), kp, desc)
            val matches = ArrayList<MatOfDMatch>()
            if (!desc.empty() && !refDescriptors.empty()) matcher.knnMatch(desc, refDescriptors, matches, 2)
            val good = matches.mapNotNull { pair ->
                val a = pair.toArray()
                if (a.size >= 2 && a[0].distance < 0.72f * a[1].distance) a[0] else null
            }
            val transform = if (good.size >= 8) {
                val currentPoints = ArrayList<Point>()
                val referencePoints = ArrayList<Point>()
                val currentArray = kp.toArray()
                val refArray = refKeypoints.toArray()
                good.forEach { m ->
                    currentPoints.add(currentArray[m.queryIdx].pt)
                    referencePoints.add(refArray[m.trainIdx].pt)
                }
                Calib3d.findHomography(
                    MatOfPoint2f(*currentPoints.toTypedArray()),
                    MatOfPoint2f(*referencePoints.toTypedArray()),
                    Calib3d.RANSAC, 4.0
                )
            } else Mat()
            if (transform.empty()) transforms.add(Mat.eye(3, 3, CvType.CV_64F))
            else transforms.add(transform)
            current.release(); gray.release(); kp.release(); desc.release()
            matches.forEach { it.release() }
        }

        val output = File(context.cacheDir, "zl_superres_${System.currentTimeMillis()}.jpg")
        val writer = Imgcodecs.imwrite(output.absolutePath, Mat.zeros(1, 1, CvType.CV_8UC3))
        if (!writer) throw IllegalStateException("Cannot initialize output file.")
        // OpenCV's imwrite cannot append tiles to JPEG. Use a disk-backed PNG
        // intermediate, then encode once. The output Mat is allocated as 8-bit
        // BGR; float accumulation exists only for one strip at a time.
        val tempPng = File(context.cacheDir, "zl_superres_work_${System.currentTimeMillis()}.png")
        val fullOutput = Mat.zeros(outHeight, outWidth, CvType.CV_8UC3)
        val refUp = Mat()
        Imgproc.resize(first, refUp, Size(outWidth.toDouble(), outHeight.toDouble()), 0.0, 0.0, Imgproc.INTER_LANCZOS4)

        try {
            var processed = 0
            for (y in 0 until outHeight step tileRows) {
                val rows = minOf(tileRows, outHeight - y)
                val accum = Mat.zeros(rows, outWidth, CvType.CV_32FC3)
                val baseTile = refUp.submat(y, y + rows, 0, outWidth)
                baseTile.convertTo(accum, CvType.CV_32FC3)
                var weight = 1.0

                for (i in 1 until frames.size) {
                    val frame = Imgcodecs.imread(frames[i].absolutePath, Imgcodecs.IMREAD_COLOR)
                    if (frame.empty()) continue
                    val warped = Mat()
                    val scaledTransform = transforms[i].clone()
                    val scale = Mat.eye(3, 3, CvType.CV_64F)
                    scale.put(0, 0, outputScale, 0.0, 0.0, 0.0, outputScale, 0.0, 0.0, 0.0, 1.0)
                    val temp = Mat()
                    Core.gemm(scale, scaledTransform, 1.0, Mat(), 0.0, temp)
                    val inverseScale = Mat.eye(3, 3, CvType.CV_64F).apply {
                        put(0, 0, 1.0 / outputScale, 0.0, 0.0, 0.0, 1.0 / outputScale, 0.0, 0.0, 0.0, 1.0)
                    }
                    val outputTransform = Mat()
                    Core.gemm(temp, inverseScale, 1.0, Mat(), 0.0, outputTransform)
                    val tileTransform = outputTransform.clone()
                    tileTransform.put(1, 2, outputTransform.get(1, 2)[0] - y)
                    Imgproc.warpPerspective(
                        frame, warped, tileTransform, Size(outWidth.toDouble(), rows.toDouble()),
                        Imgproc.INTER_LANCZOS4, Core.BORDER_REFLECT
                    )
                    val floatWarped = Mat()
                    warped.convertTo(floatWarped, CvType.CV_32FC3)
                    Core.add(accum, floatWarped, accum)
                    weight += 1.0
                    frame.release(); warped.release(); floatWarped.release()
                    scaledTransform.release(); scale.release(); temp.release(); inverseScale.release()
                    outputTransform.release(); tileTransform.release()
                }
                Core.multiply(accum, Scalar.all(1.0 / weight), accum)
                val normalized = Mat()
                accum.convertTo(normalized, CvType.CV_8UC3)
                val sharpened = Mat()
                Imgproc.GaussianBlur(normalized, sharpened, Size(0.0, 0.0), 0.8)
                Core.addWeighted(normalized, 1.12, sharpened, -0.12, 0.0, normalized)
                normalized.copyTo(fullOutput.submat(y, y + rows, 0, outWidth))
                processed += rows
                onProgress((processed * 90 / outHeight).coerceIn(0, 90))
                accum.release(); baseTile.release(); normalized.release(); sharpened.release()
            }
            if (!Imgcodecs.imwrite(tempPng.absolutePath, fullOutput)) {
                throw IllegalStateException("Could not write stacked image.")
            }
            val finalMat = Imgcodecs.imread(tempPng.absolutePath, Imgcodecs.IMREAD_COLOR)
            if (!Imgcodecs.imwrite(output.absolutePath, finalMat, MatOfInt(Imgcodecs.IMWRITE_JPEG_QUALITY, 98))) {
                throw IllegalStateException("Could not encode final JPEG.")
            }
            finalMat.release()
            copyExif(frames.first(), output)
            onProgress(100)
            return output
        } finally {
            first.release(); referenceGray.release(); refKeypoints.release(); refDescriptors.release()
            refUp.release(); fullOutput.release()
            transforms.forEach { it.release() }
            tempPng.delete()
        }
    }

    private fun copyExif(source: File, destination: File) {
        try {
            val input = ExifInterface(source.absolutePath)
            val output = ExifInterface(destination.absolutePath)
            val tags = listOf(
                ExifInterface.TAG_DATETIME, ExifInterface.TAG_DATETIME_ORIGINAL,
                ExifInterface.TAG_MAKE, ExifInterface.TAG_MODEL,
                ExifInterface.TAG_F_NUMBER, ExifInterface.TAG_EXPOSURE_TIME,
                ExifInterface.TAG_ISO_SPEED, ExifInterface.TAG_FOCAL_LENGTH,
                ExifInterface.TAG_WHITE_BALANCE, ExifInterface.TAG_FLASH,
                ExifInterface.TAG_ORIENTATION
            )
            tags.forEach { tag -> input.getAttribute(tag)?.let { output.setAttribute(tag, it) } }
            output.saveAttributes()
        } catch (_: Exception) { /* Image remains usable if EXIF copying is unsupported. */ }
    }
}
