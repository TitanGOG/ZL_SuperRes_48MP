package com.zlsuperres

import android.Manifest
import android.content.ContentValues
import android.content.pm.PackageManager
import android.graphics.SurfaceTexture
import android.hardware.camera2.*
import android.hardware.camera2.params.MeteringRectangle
import android.media.Image
import android.media.ImageReader
import android.net.Uri
import android.os.*
import android.provider.MediaStore
import android.util.Size
import android.view.Surface
import android.view.TextureView
import android.widget.*
import android.app.Activity
import androidx.core.app.ActivityCompat
import androidx.core.content.ContextCompat
import kotlinx.coroutines.*
import org.opencv.android.OpenCVLoader
import java.io.File
import java.io.FileOutputStream
import java.util.concurrent.ArrayBlockingQueue
import java.util.concurrent.atomic.AtomicInteger

class MainActivity : Activity() {
    private lateinit var preview: TextureView
    private lateinit var status: TextView
    private lateinit var cameraInfo: TextView
    private lateinit var progress: ProgressBar
    private lateinit var shutter: Button
    private lateinit var viewLast: Button
    private lateinit var frameChoices: RadioGroup
    private lateinit var lockSwitch: Switch
    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.Main)
    private var cameraDevice: CameraDevice? = null
    private var session: CameraCaptureSession? = null
    private var reader: ImageReader? = null
    private var previewRequest: CaptureRequest? = null
    private var cameraThread: HandlerThread? = null
    private var cameraHandler: Handler? = null
    private var selectedSize = Size(4128, 3096)
    private var lastPhotoUri: Uri? = null
    private var captureActive = false
    private val framesWritten = AtomicInteger(0)
    private var captureTarget = 12
    private lateinit var burstDir: File

    companion object { private const val REQUEST_PERMISSIONS = 44 }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)
        preview = findViewById(R.id.preview)
        status = findViewById(R.id.status)
        cameraInfo = findViewById(R.id.cameraInfo)
        progress = findViewById(R.id.progress)
        shutter = findViewById(R.id.shutter)
        viewLast = findViewById(R.id.viewLast)
        frameChoices = findViewById(R.id.frameChoices)
        lockSwitch = findViewById(R.id.lockExposure)

        if (!OpenCVLoader.initLocal()) {
            status.text = "OpenCV initialization failed. Check the OpenCV Maven artifact."
        }
        preview.surfaceTextureListener = surfaceListener
        shutter.setOnClickListener { beginBurst() }
        viewLast.setOnClickListener {
            lastPhotoUri?.let { uri ->
                startActivity(android.content.Intent(android.content.Intent.ACTION_VIEW).apply {
                    setDataAndType(uri, "image/jpeg")
                    addFlags(android.content.Intent.FLAG_GRANT_READ_URI_PERMISSION)
                })
            }
        }
        ensurePermissions()
    }

    private fun ensurePermissions() {
        val needed = mutableListOf(Manifest.permission.CAMERA)
        if (Build.VERSION.SDK_INT <= 28) needed += Manifest.permission.WRITE_EXTERNAL_STORAGE
        val missing = needed.filter {
            ContextCompat.checkSelfPermission(this, it) != PackageManager.PERMISSION_GRANTED
        }
        if (missing.isNotEmpty()) ActivityCompat.requestPermissions(this, missing.toTypedArray(), REQUEST_PERMISSIONS)
        else startCameraThreadAndOpen()
    }

    override fun onRequestPermissionsResult(requestCode: Int, permissions: Array<out String>, results: IntArray) {
        super.onRequestPermissionsResult(requestCode, permissions, results)
        if (requestCode == REQUEST_PERMISSIONS && results.isNotEmpty() && results.all { it == PackageManager.PERMISSION_GRANTED }) {
            startCameraThreadAndOpen()
        } else status.text = "Camera and storage permissions are required."
    }

    private fun startCameraThreadAndOpen() {
        if (cameraThread == null) {
            cameraThread = HandlerThread("ZL-Camera").also { it.start() }
            cameraHandler = Handler(cameraThread!!.looper)
        }
        if (preview.isAvailable) openCamera()
    }

    private val surfaceListener = object : TextureView.SurfaceTextureListener {
        override fun onSurfaceTextureAvailable(surface: SurfaceTexture, width: Int, height: Int) {
            if (ContextCompat.checkSelfPermission(this@MainActivity, Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED) openCamera()
        }
        override fun onSurfaceTextureSizeChanged(surface: SurfaceTexture, width: Int, height: Int) = Unit
        override fun onSurfaceTextureDestroyed(surface: SurfaceTexture): Boolean = true
        override fun onSurfaceTextureUpdated(surface: SurfaceTexture) = Unit
    }

    private fun openCamera() {
        val manager = getSystemService(CAMERA_SERVICE) as CameraManager
        try {
            val cameraId = manager.cameraIdList.firstOrNull { id ->
                manager.getCameraCharacteristics(id).get(CameraCharacteristics.LENS_FACING) == CameraCharacteristics.LENS_FACING_BACK
            } ?: manager.cameraIdList.first()
            val chars = manager.getCameraCharacteristics(cameraId)
            val map = chars.get(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP)
                ?: throw IllegalStateException("Camera has no stream configuration map")
            val jpegSizes = map.getOutputSizes(android.graphics.ImageFormat.JPEG)
            selectedSize = jpegSizes?.firstOrNull { it.width == 4128 && it.height == 3096 }
                ?: jpegSizes?.maxByOrNull { it.width.toLong() * it.height }
                ?: throw IllegalStateException("No JPEG output size is available")
            val hardware = chars.get(CameraCharacteristics.INFO_SUPPORTED_HARDWARE_LEVEL)
            cameraInfo.text = "Capture: ${selectedSize.width}×${selectedSize.height} • Camera2 level: $hardware"
            reader?.close()
            reader = ImageReader.newInstance(selectedSize.width, selectedSize.height, android.graphics.ImageFormat.JPEG, 3)
            reader!!.setOnImageAvailableListener({ source ->
                var image: Image? = null
                try {
                    image = source.acquireNextImage()
                    if (image != null && captureActive) {
                        val index = framesWritten.getAndIncrement()
                        if (index < captureTarget) {
                            val file = File(burstDir, "frame_%02d.jpg".format(index + 1))
                            FileOutputStream(file).use { out ->
                                val buffer = image.planes[0].buffer
                                val bytes = ByteArray(buffer.remaining())
                                buffer.get(bytes)
                                out.write(bytes)
                                out.fd.sync()
                            }
                        }
                    }
                } catch (t: Throwable) {
                    runOnUiThread { status.text = "Frame write error: ${t.message}" }
                } finally { image?.close() }
            }, cameraHandler)
            if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) != PackageManager.PERMISSION_GRANTED) return
            manager.openCamera(cameraId, object : CameraDevice.StateCallback() {
                override fun onOpened(camera: CameraDevice) {
                    cameraDevice = camera
                    createPreviewSession()
                }
                override fun onDisconnected(camera: CameraDevice) { camera.close(); cameraDevice = null }
                override fun onError(camera: CameraDevice, error: Int) {
                    camera.close(); cameraDevice = null
                    runOnUiThread { status.text = "Camera error: $error" }
                }
            }, cameraHandler)
        } catch (t: Throwable) {
            status.text = "Camera setup failed: ${t.message}"
        }
    }

    private fun createPreviewSession() {
        val device = cameraDevice ?: return
        val texture = preview.surfaceTexture ?: return
        texture.setDefaultBufferSize(1280, 720)
        val previewSurface = Surface(texture)
        val jpegSurface = reader!!.surface
        try {
            device.createCaptureSession(listOf(previewSurface, jpegSurface), object : CameraCaptureSession.StateCallback() {
                override fun onConfigured(configured: CameraCaptureSession) {
                    session = configured
                    try {
                        val request = device.createCaptureRequest(CameraDevice.TEMPLATE_PREVIEW).apply {
                            addTarget(previewSurface)
                            set(CaptureRequest.CONTROL_MODE, CameraMetadata.CONTROL_MODE_AUTO)
                            set(CaptureRequest.CONTROL_AF_MODE, CaptureRequest.CONTROL_AF_MODE_CONTINUOUS_PICTURE)
                            set(CaptureRequest.CONTROL_AE_MODE, CaptureRequest.CONTROL_AE_MODE_ON)
                            set(CaptureRequest.CONTROL_AWB_MODE, CaptureRequest.CONTROL_AWB_MODE_AUTO)
                        }.build()
                        previewRequest = request
                        configured.setRepeatingRequest(request, null, cameraHandler)
                    } catch (t: Throwable) { runOnUiThread { status.text = "Preview request failed: ${t.message}" } }
                }
                override fun onConfigureFailed(session: CameraCaptureSession) {
                    runOnUiThread { status.text = "Camera session configuration failed." }
                }
            }, cameraHandler)
        } catch (t: Throwable) { status.text = "Session error: ${t.message}" }
    }

    private fun beginBurst() {
        if (captureActive || session == null || cameraDevice == null) return
        captureTarget = when (frameChoices.checkedRadioButtonId) {
            R.id.frames8 -> 8
            R.id.frames16 -> 16
            else -> 12
        }
        burstDir = File(cacheDir, "burst_${System.currentTimeMillis()}").apply { mkdirs() }
        framesWritten.set(0)
        captureActive = true
        shutter.isEnabled = false
        viewLast.isEnabled = false
        progress.progress = 0
        status.text = "Locking focus and exposure…"
        val device = cameraDevice!!
        val camSession = session!!
        try {
            val lockBuilder = device.createCaptureRequest(CameraDevice.TEMPLATE_STILL_CAPTURE).apply {
                addTarget(reader!!.surface)
                set(CaptureRequest.JPEG_QUALITY, 96.toByte())
                set(CaptureRequest.CONTROL_AF_MODE, CaptureRequest.CONTROL_AF_MODE_CONTINUOUS_PICTURE)
                if (lockSwitch.isChecked) {
                    set(CaptureRequest.CONTROL_AE_LOCK, true)
                    set(CaptureRequest.CONTROL_AWB_LOCK, true)
                }
            }
            val lockRequest = lockBuilder.build()
            camSession.capture(lockRequest, object : CameraCaptureSession.CaptureCallback() {
                override fun onCaptureCompleted(s: CameraCaptureSession, request: CaptureRequest, result: TotalCaptureResult) {
                    val burst = (1..captureTarget).map { lockBuilder.build() }
                    try {
                        s.captureBurst(burst, object : CameraCaptureSession.CaptureCallback() {
                            override fun onCaptureSequenceCompleted(s: CameraCaptureSession, sequenceId: Int, frameNumber: Long) {
                                Handler(Looper.getMainLooper()).postDelayed({
                                    captureActive = false
                                    val count = framesWritten.get().coerceAtMost(captureTarget)
                                    shutter.isEnabled = true
                                    if (count < 2) {
                                        status.text = "Only $count frame(s) saved. Burst capture may be unsupported by this camera."
                                    } else {
                                        status.text = "Saved $count frames. Starting sequential alignment and stacking…"
                                        processBurst(count)
                                    }
                                }, 350)
                            }
                            override fun onCaptureFailed(s: CameraCaptureSession, request: CaptureRequest, failure: CaptureFailure) {
                                runOnUiThread { status.text = "A burst frame failed: ${failure.reason}" }
                            }
                        }, cameraHandler)
                    } catch (t: Throwable) {
                        captureActive = false
                        runOnUiThread { shutter.isEnabled = true; status.text = "Burst unsupported: ${t.message}" }
                    }
                }
            }, cameraHandler)
        } catch (t: Throwable) {
            captureActive = false
            shutter.isEnabled = true
            status.text = "Capture failed: ${t.message}"
        }
    }

    private fun processBurst(count: Int) {
        scope.launch {
            try {
                val output = withContext(Dispatchers.Default) {
                    SuperResStacker(this@MainActivity).stack(
                        burstDir.listFiles()?.filter { it.extension == "jpg" }?.sortedBy { it.name } ?: emptyList(),
                        { p -> runOnUiThread { progress.progress = p } }
                    )
                }
                lastPhotoUri = saveToPictures(output)
                viewLast.isEnabled = lastPhotoUri != null
                status.text = "Finished: ${output.name} (${count} input frames)."
            } catch (t: Throwable) {
                status.text = "Stacking failed: ${t.message}"
            } finally {
                progress.progress = 100
                shutter.isEnabled = true
                burstDir.deleteRecursively()
            }
        }
    }

    private fun saveToPictures(file: File): Uri? {
        val values = ContentValues().apply {
            put(MediaStore.Images.Media.DISPLAY_NAME, "ZL_SuperRes_${System.currentTimeMillis()}.jpg")
            put(MediaStore.Images.Media.MIME_TYPE, "image/jpeg")
            put(MediaStore.Images.Media.RELATIVE_PATH, "Pictures/ZL_SuperRes")
            put(MediaStore.Images.Media.IS_PENDING, 1)
        }
        val uri = contentResolver.insert(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, values) ?: return null
        contentResolver.openOutputStream(uri)?.use { out -> file.inputStream().use { it.copyTo(out) } }
        values.clear()
        values.put(MediaStore.Images.Media.IS_PENDING, 0)
        contentResolver.update(uri, values, null, null)
        file.delete()
        return uri
    }

    override fun onDestroy() {
        scope.cancel()
        session?.close()
        cameraDevice?.close()
        reader?.close()
        cameraThread?.quitSafely()
        cameraThread = null
        super.onDestroy()
    }
}
