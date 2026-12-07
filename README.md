# Wallpaper4x — Native macOS AI Super-Resolution & Bokeh Studio

**Wallpaper4x** is a native macOS SwiftUI application engineered for **Apple Silicon** (Metal GPU, Unified Memory, and Apple Neural Engine) to upscale images up to **4x resolution** (Waifu2x / Real-ESRGAN style), apply optical **Bokeh** and enhancement filters, and adapt images into maximum-quality desktop wallpapers.

It is also **agent-friendly**: it ships with a headless `--cli` mode, `Agents.md`, `Logs.md`, and reusable `Skills/` playbooks so AI coding agents can operate, extend, and invoke the pipeline autonomously.

---

## Key Features

- **4x AI Super-Resolution (CoreML + Apple Neural Engine)**
  - Runs Float16 **Real-ESRGAN** models (`RealESRGAN-x4v3`, `RealESRGAN-x4v3-denoise`, `RealESRGAN-x4plus`, `RealESRGAN-UltraSharp`) on `MLComputeUnits.all` (ANE + GPU).
  - Overlapping tile inference (`256×256` tiles with 2D feathered blending) for seamless 4K/5K/6K outputs.
  - Built-in **Model Manager** to download, compile, and cache `.mlpackage` models at runtime without `Xcode.app`.
- **Custom Metal Compute Shaders (Zero-Dependency GPU Mode)**
  - Runtime-compiled Metal Shading Language (`.rgba16Float` Unified Memory textures):
    - **Despeckle (`despeckleFlatRegions`)**: Removes 1px JPEG/compression dots on flat surfaces (e.g., anime skin) without blurring lineart.
    - **Contrast-Adaptive Sharpening (`contrastAdaptiveSharpen`)**: Noise-gated edge sharpening.
    - **5×5 Edge-Preserving Bilateral Denoise (`bilateralDenoise`)** & **Anti-Banding Film Grain (`antiBandingGrain`)**.
- **Optical Bokeh & Tone Suite**
  - **AI Subject Bokeh**: Uses Apple `Vision` (`VNGenerateForegroundInstanceMaskRequest`) to isolate the foreground subject and apply creamy `CIBokehBlur` to the background.
  - **Radial Focus** (click-to-focus) & **Tilt-Shift** Bokeh, plus Detail Clarity, Vibrance, Contrast, Warmth, and Vignette.
- **Wallpaper Adaptation & Direct Apply**
  - Auto-detects connected macOS displays (`NSScreen.screens`) plus 4K/5K/6K/Ultrawide presets.
  - Fit modes: **Fill Screen (Smart Crop)**, **Bokeh Ambient Pad (No Crop)**, **Fit Inside**, and **Original Scaled**.
  - Exports lossless **16-bit PNG / TIFF**, **HEIC**, or **JPEG** in **Display P3** / **sRGB**, or applies directly as desktop wallpaper (`NSWorkspace`).

---

## Build, Test & Install

### Requirements
- macOS 14+ (Apple Silicon `arm64`)
- Xcode CommandLineTools (`swift build` / `swift test` — no full `Xcode.app` required)

### Run Unit Tests
```bash
SDKROOT=/Library/Developer/CommandLineTools/SDKs/MacOSX26.5.sdk \
  swift test -Xswiftc -plugin-path -Xswiftc /Library/Developer/CommandLineTools/usr/lib/swift/host/plugins/testing
```

### Build `.app` Bundle & Installers (`.pkg` / `.dmg`)
```bash
chmod +x Scripts/build_app.sh Scripts/build_installer.sh
./Scripts/build_installer.sh
open Wallpaper4x.app
```

---

## Agent-Friendly Headless CLI Mode

AI agents or shell workflows can invoke `Wallpaper4x` directly without launching the GUI:

```bash
/Applications/Wallpaper4x.app/Contents/MacOS/Wallpaper4x --cli \
  --input /path/to/image.jpg \
  --output /path/to/wallpaper.png \
  --scale 4 \
  --model realesrgan-x4v3 \
  --denoise low \
  --sharpness 0.7 \
  --clarity 0.3 \
  --bokeh ai \
  --fit fill \
  --set-wallpaper
```

---

## AI-Native Repository Structure

- [`Agents.md`](Agents.md) — Architectural rules and build/test conventions for AI agents.
- [`Logs.md`](Logs.md) — Chronological engineering log, benchmarks, and root-cause analyses.
- [`Skills/`](Skills/) — Reusable `SKILL.md` playbooks:
  - [`coreml-superres`](Skills/coreml-superres/SKILL.md)
  - [`metal-image-kernels`](Skills/metal-image-kernels/SKILL.md)
  - [`macos-app-bundling`](Skills/macos-app-bundling/SKILL.md)
  - [`wallpaper-pipeline`](Skills/wallpaper-pipeline/SKILL.md)

---

## License

MIT License — see [`LICENSE`](LICENSE) for details.
