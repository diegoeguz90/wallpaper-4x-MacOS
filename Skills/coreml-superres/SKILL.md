---
name: coreml-superres
description: Integrate, compile, and run tiled CoreML Super-Resolution models (Real-ESRGAN / Waifu2x) on Apple Neural Engine and GPU in Swift.
---

# CoreML Tiled Super-Resolution on Apple Silicon

## When to Use
Use this skill when adding or modifying neural upscaling models (`.mlpackage` or `.mlmodel`) in `Wallpaper4x` or any macOS Swift app targeting Apple Silicon.

## Key Pattern
1. **Runtime Compilation (No `coremlcompiler` CLI needed)**:
   ```swift
   let compiledURL = try await MLModel.compileModel(at: mlpackageURL)
   let config = MLModelConfiguration()
   config.computeUnits = .all // Enables Apple Neural Engine + Metal GPU
   let model = try MLModel(contentsOf: compiledURL, configuration: config)
   ```
   Cache `.mlmodelc` in `Application Support/Wallpaper4x/Models/<id>/` so subsequent launches skip compilation.

2. **Dynamic I/O Introspection**:
   Inspect `model.modelDescription.inputDescriptionsByName` to support both:
   - `MLFeatureType.multiArray` (`[1, 3, H, W]` Float16/Float32 normalized `[0, 1]`, CHW layout).
   - `MLFeatureType.image` (`CVPixelBuffer` BGRA).

3. **Seamless Overlapping Tiling**:
   - Split large images into fixed tiles (e.g. `256×256`) with `16px` overlap (`stride = tileSize - 2 * overlap`).
   - Clamp edge-padded tiles to the source image border instead of zero-padding (prevents dark borders).
   - Accumulate `4x` output tiles into a `Float32` RGB buffer using linear/ramp weights across the `overlap * scale` border (`accumRGB / accumWeight`).
