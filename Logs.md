# Logs.md — Wallpaper4x Engineering & Experiment Log

## 2026-12-07 — Initial Architecture & Apple M4 Implementation

### Hardware & Environment Discovery
- **Machine**: Apple M4 (10-core GPU, Metal 4, Unified Memory, Apple Neural Engine).
- **Display**: `2560 × 1440` (QHD) detected via `NSScreen.screens`.
- **Toolchain**: macOS 27.2.1, Apple Swift 6.4.2, `/Library/Developer/CommandLineTools` (no `Xcode.app` installed).
- **Key Decision**: Use Swift Package Manager (`Package.swift`) + runtime-compiled Metal Shading Language (`MTLDevice.makeLibrary(source:)`) + runtime-compiled CoreML (`MLModel.compileModel(at:)`) + `Scripts/build_app.sh` to produce a standalone `Wallpaper4x.app` without requiring `Xcode.app`.

### Core Features Implemented
1. **Super-Resolution Engine (`CoreMLUpscaler.swift`, `CoreMLModelManager.swift`)**:
   - Integrated HuggingFace `VincentGOURBIN/RealESRGAN-CoreML` Float16 CoreML catalog:
     - `RealESRGAN-x4v3` (~10 MB, fast general 4x)
     - `RealESRGAN-x4v3-denoise` (~10 MB, 4x + denoise)
     - `RealESRGAN-x4plus` (~31 MB, RRDBNet 23-block high fidelity)
     - `RealESRGAN-UltraSharp` (~31 MB, crisp digital art)
     - `ESRGAN-MangaJPEGLQ` (~31 MB, Waifu2x-style anime/illustration de-JPEG)
   - Implemented dynamic model I/O introspection (supports both `[1, 3, H, W]` MultiArray and `CVPixelBuffer` Image inputs).
   - Implemented overlapping tile grid (`256×256` tiles with `16px` overlap) and 2D linear feather blending to eliminate tile seams.
   - Added supersampling path: 4x AI output is cleanly Lanczos-downsampled when `2x` or `3x` is selected.

2. **Metal GPU Compute Engine (`MetalImageEngine.swift`)**:
   - Runtime-compiled MSL kernels using `.rgba16Float` Unified Memory textures:
     - `contrastAdaptiveSharpen` (FidelityFX-inspired CAS)
     - `bilateralDenoise` (5×5 edge-preserving noise reduction)
     - `antiBandingGrain` (deterministic dither for smooth 4K/5K gradients)

3. **Bokeh & Wallpaper Adaptation (`FilterPipeline.swift`, `WallpaperProcessor.swift`)**:
   - **AI Subject Bokeh**: `VNGenerateForegroundInstanceMaskRequest` (Vision macOS 14+) + feathered mask + `CIBokehBlur`.
   - **Radial Focus & Tilt-Shift Bokeh**: Interactive canvas click-to-focus + `CIBokehBlur` + `CIBlendWithMask`.
   - **Wallpaper Fit Modes**: `Original`, `Fill Screen (Smart Crop)`, `Bokeh Ambient Pad (No Crop)`, `Fit Inside`.
   - **Export & Apply**: Display P3 / sRGB, 16-bit PNG / TIFF / HEIC / JPEG, plus one-click `NSWorkspace.shared.setDesktopImageURL`.

4. **Native SwiftUI Frontend (`ContentView.swift`, `ComparisonCanvas.swift`)**:
   - Drag & drop image loader, interactive Before/After split slider, zoom (Fit / 1.5x / 2x / 4x) & pan, hardware telemetry badge, and Model Manager sheet.

### 2026-12-07 (Update 2) — Root-Cause Visual Verification & Agent CLI Mode
- **Root Cause Found (`ESRGAN-MangaJPEGLQ`)**: Visual inspection of zoomed skin crops (`skin_crop.png` vs `skin_crop_metal.png` vs `skin_crop_x4v3.png`) proved that `ESRGAN-MangaJPEGLQ` itself generates a diagonal manga halftone screentone grid on bright flat surfaces. Removed `ESRGAN-MangaJPEGLQ` from `AIModelDescriptor.catalog` and pre-installed `RealESRGAN-x4v3` (true 4x Neural Engine super-resolution, verified **0.60s** for `1672×941 → 2560×1440` with zero skin dots and crisp anime lineart).
- **Agent-Friendly `--cli` Mode**: Added `CLIRunner.swift` and `Wallpaper4xLauncher` so AI agents can invoke `./Wallpaper4x.app/Contents/MacOS/Wallpaper4x --cli ...` headlessly to upscale, apply Bokeh, export Display P3 PNG/TIFF, or set desktop wallpaper directly.

## 2026-12-12 — Native macOS & In-App Notifications
- **NotificationManager (`Sources/Wallpaper4x/Models/NotificationManager.swift`)**: Added dual-layer notification support combining `UNUserNotificationCenter` (for background macOS Notification Center banners & sounds when running as `Wallpaper4x.app`) with in-app toast banners and a recent activity history (`maxHistoryCount = 20`). Safely guards `UNUserNotificationCenter` calls behind `isBundledApp` so `--cli` and `swift test` never hit unbundled `NSInternalInconsistencyException`.
- **Toast & Toolbar UI (`ToastBannerView.swift`, `ContentView.swift`)**: Added a translucent `.regularMaterial` toast banner overlay on the main canvas and a toolbar bell popover with notification history, a toggle for macOS system notifications, and a quick link to System Settings when permission is denied.
- **Event Coverage**: Wired notifications into enhancement completion/failure, Smart Eraser completion/failure, desktop wallpaper application, image export (`ExportSheet.swift`), and CoreML model downloads/imports (`CoreMLModelManager.swift`).
- **Bundle Metadata (`Scripts/build_app.sh`)**: Added `NSUserNotificationAlertStyle = banner` to `Info.plist`.
- **macOS Installer & System Installation**: Added `Scripts/build_installer.sh` to build `dist/Wallpaper4x-1.0.0-arm64.pkg` (`pkgbuild`) and `dist/Wallpaper4x-1.0.0-arm64.dmg` (`hdiutil`), installed `/Applications/Wallpaper4x.app` (registered with LaunchServices), and linked `~/.local/bin/wallpaper4x`.
- **CAS Noise Gate**: Added `smoothstep(0.025f, 0.09f, maxRange)` to `contrastAdaptiveSharpen` in `MetalImageEngine.swift` so flat anime skin tones never amplify JPEG/Float16 micro-noise into dots, while keeping lineart sharp.
- **Bilateral Denoise Tuning**: Adjusted `DenoiseLevel.strength` (`low: 0.028`, `medium: 0.052`, `high: 0.085`) to clean skin gradients cleanly.
- **Model Catalog Accuracy & Menu**: Corrected `ESRGAN-MangaJPEGLQ` metadata to `1x` JPEG cleanup + Lanczos, and updated the Inspector `Model` picker to display all 5 catalog models (installed `✓` + downloadable `↓` with inline download button) instead of hiding uninstalled models.
