---
name: wallpaper-pipeline
description: Adapt upscaled images to macOS display resolutions with AI Subject Bokeh, Bokeh Ambient Padding, Display P3 color, and NSWorkspace wallpaper application.
---

# Maximum-Quality macOS Wallpaper Pipeline

## When to Use
Use this skill when adapting images of arbitrary aspect ratios into crisp desktop wallpapers for Retina / QHD / 4K / 5K displays.

## Key Pattern
1. **Detect Connected Displays**:
   Query `NSScreen.screens` and multiply `screen.frame.size` by `screen.backingScaleFactor` to get true native pixel dimensions.
2. **Aspect-Ratio Adaptation**:
   - `fillCrop`: Aspect-fill + Lanczos resize + centered crop.
   - `bokehAmbientPad`: Aspect-fill background with `CIBokehBlur` (radius ~36) + subtle dimming (`brightness: -0.14`), then composite the sharp aspect-fit foreground centered on top.
3. **Optical Bokeh**:
   - `aiSubject`: Run `VNGenerateForegroundInstanceMaskRequest` (macOS 14+), feather the mask (`CIGaussianBlur` radius 4), and blend sharp subject over `CIBokehBlur` background.
4. **Wide-Gamut Export & Desktop Apply**:
   Render `CIContext` in `.RGBA16` with `CGColorSpace.displayP3`, export lossless PNG/TIFF via `CGImageDestination`, and apply via `NSWorkspace.shared.setDesktopImageURL(...)`.
