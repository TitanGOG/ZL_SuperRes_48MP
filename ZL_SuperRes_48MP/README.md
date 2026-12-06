# ZL SuperRes 48MP

Native Kotlin / Camera2 / OpenCV Android project targeting Android 8.0+ and Android 9.

## Build

1. Push this directory to a GitHub repository on the `main` branch.
2. Open **Actions → Build ZL SuperRes 48MP**.
3. Download the `ZL-SuperRes-48MP-debug` artifact after the workflow succeeds.

The workflow installs JDK 17, Android SDK and Gradle, generates the wrapper, runs
`./gradlew assembleDebug`, and uploads the debug APK.

## Important device limitations

- The app queries Camera2 JPEG sizes and chooses 4128×3096 only if the camera exposes it.
  Otherwise it reports and uses the largest advertised JPEG size.
- Camera2 burst support and AE/AWB lock support vary by the Xperia ZL camera HAL.
- This implementation performs ORB/RANSAC alignment and sequential tile accumulation.
  It is a computational multi-frame enlargement/noise-reduction prototype, not a
  guarantee of 48MP-equivalent optical detail.
- The current implementation keeps the final 8-bit output image in memory while
  processing float strips. That output matrix itself is large at 8256×6192; therefore
  the strict 550 MB peak-RAM target is not yet validated on the Xperia ZL.
- Validate on the device before relying on the output. For strict low-memory operation,
  the output canvas should also be disk-backed (for example, tiled TIFF/BigTIFF or
  a custom scanline JPEG encoder), rather than a full-frame OpenCV Mat.
