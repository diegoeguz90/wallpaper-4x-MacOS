# Agents.md — Wallpaper4x Development & AI Agent Guide

## Overview
**Wallpaper4x** is a native macOS SwiftUI application (macOS 14+, Apple Silicon arm64) designed to upscale images up to **4x** resolution (Waifu2x / Real-ESRGAN style), apply optical **Bokeh** and enhancement filters, and adapt images to maximum-quality desktop wallpapers (Display P3, 16-bit PNG/TIFF, direct `NSWorkspace` wallpaper application).

It is architected to maximize **Apple Silicon Unified Memory**, the **Metal GPU** (10-core Apple M4 / Metal 4), and the **Apple Neural Engine (ANE)** via CoreML.

---

## Repository Structure

```
Wallpaper-4x/
├── Package.swift                              # Swift 6 Package (macOS 14+ target, Swift 5 language mode)
├── Agents.md                                  # This file — conventions & instructions for AI agents
├── Logs.md                                    # Chronological engineering & benchmark log
├── Skills/                                    # Reusable AI agent skills (SKILL.md format)
│   ├── coreml-superres/SKILL.md               # Tiled CoreML super-resolution & ANE optimization
│   ├── metal-image-kernels/SKILL.md           # Runtime MSL compute shaders & CoreImage interop
│   ├── macos-app-bundling/SKILL.md            # Building .app bundles via SwiftPM without Xcode.app
│   └── wallpaper-pipeline/SKILL.md            # Aspect-ratio fitting, Bokeh, Display P3 export
├── Scripts/
│   └── build_app.sh                           # Release build + Wallpaper4x.app bundle generator
├── Sources/Wallpaper4x/
│   ├── Wallpaper4xApp.swift                   # App entry point & NSApplicationDelegate (.regular policy)
│   ├── Models/
│   │   ├── UpscaleModels.swift                # Enums, FilterSettings, DisplayTarget, HardwareCapabilities
│   │   └── CoreMLModelManager.swift           # HuggingFace Real-ESRGAN CoreML downloader & compiler
│   ├── Engine/
│   │   ├── MetalImageEngine.swift             # Runtime-compiled MSL kernels (CAS, Bilateral Denoise, Grain)
│   │   ├── CoreMLUpscaler.swift               # Tiled ANE+GPU inference with feathered overlap blending
│   │   ├── FilterPipeline.swift               # Vision AI Subject Bokeh, Radial/Tilt-Shift Bokeh, Lanczos, Fit
│   │   └── WallpaperProcessor.swift           # End-to-end orchestrator, high-bit-depth export, NSWorkspace
│   └── Views/
│       ├── ContentView.swift                  # Main studio layout, toolbar, inspector sidebar
│       ├── ComparisonCanvas.swift             # Split before/after slider, zoom/pan, drag & drop
│       ├── ModelManagerSheet.swift            # Download/import/activate CoreML .mlpackage models
│       └── ExportSheet.swift                  # PNG/TIFF/HEIC/JPEG export & Set as Wallpaper
└── Tests/Wallpaper4xTests/
    └── EngineTests.swift                      # Metal kernel, orientation, tiling, and pipeline tests
```

---

## Build, Test & Run Commands

### Run Unit Tests
```bash
SDKROOT=/Library/Developer/CommandLineTools/SDKs/MacOSX26.5.sdk swift test
```
*(Uses `import Testing` instead of `XCTest` and `MacOSX26.5.sdk` because CommandLineTools without `Xcode.app` does not bundle `XCTest` or `SwiftUIMacros` from `MacOSX27.2.sdk`.)*

### Build Native `.app` Bundle (Release)
```bash
chmod +x Scripts/build_app.sh
./Scripts/build_app.sh
open Wallpaper4x.app
```

### Agent-Friendly Headless CLI Mode
AI agents can invoke `Wallpaper4x` directly without launching the GUI to upscale images, apply Bokeh, and set the desktop wallpaper:
```bash
./Wallpaper4x.app/Contents/MacOS/Wallpaper4x --cli \
  --input /path/to/image.jpg \
  --output /path/to/enhanced.png \
  --scale 4 \
  --model realesrgan-x4v3 \
  --denoise low \
  --sharpness 0.7 \
  --clarity 0.3 \
  --bokeh ai \
  --fit fill \
  --set-wallpaper
```
*(Run with `--help` for all flags. Uses `realesrgan-x4v3` / `realesrgan-x4plus` / `realesrgan-ultrasharp` on Apple Neural Engine, or `--engine metal` for zero-dependency GPU mode.)*

---

## Hardware & Architecture Rules for AI Agents

1. **Zero `Xcode.app` Assumption**:
   - This environment uses Apple CommandLineTools (`swift build`), not full `Xcode.app`.
   - Never rely on `coremlcompiler` CLI or `.xcassets` / `.xcodeproj` compilation.
   - Compile Metal Shading Language (`.metal`) at runtime using `MTLDevice.makeLibrary(source:options:)`.
   - Compile CoreML `.mlpackage` models at runtime using `MLModel.compileModel(at:)` and cache the resulting `.mlmodelc` in `~/Library/Application Support/Wallpaper4x/Models/`.

2. **Apple Silicon Performance**:
   - Always configure `MLModelConfiguration().computeUnits = .all` so CoreML schedules RRDBNet / Waifu2x layers onto the **Apple Neural Engine (ANE)** + **Metal GPU**.
   - Use `.rgba16Float` Metal textures with `.storageMode = .shared` to leverage Unified Memory without CPU/GPU copies.
   - Always test `CIContext` + `MTLTexture` orientation in `EngineTests.swift` whenever modifying Metal kernels.

3. **Code Quality & Documentation**:
   - Keep `Logs.md` updated with any architectural changes, model additions, or benchmark results.
   - Extract reusable AI workflows into `Skills/<skill-name>/SKILL.md`.
