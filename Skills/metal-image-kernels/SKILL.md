---
name: metal-image-kernels
description: Author and compile Metal Shading Language (MSL) compute kernels at runtime in Swift with CoreImage Unified Memory interop.
---

# Runtime Metal Compute Kernels for macOS Image Processing

## When to Use
Use this skill when adding GPU-accelerated image filters (sharpening, denoising, tone mapping, dithering) without requiring `Xcode.app` or offline `.metallib` compilation.

## Key Pattern
1. **Runtime MSL Library**:
   ```swift
   let library = try device.makeLibrary(source: mslSource, options: nil)
   let fn = library.makeFunction(name: "kernelName")!
   let pipeline = try device.makeComputePipelineState(function: fn)
   ```

2. **Unified Memory 16-bit Float Textures**:
   Allocate `.rgba16Float` textures with `.storageMode = .shared` and `[.shaderRead, .shaderWrite]` usage so Apple Silicon GPU and `CIContext(mtlDevice:)` share memory with zero copies.

3. **Coordinate & Orientation Safety**:
   - Always normalize `CIImage` origin to `(0, 0)` before rendering into `MTLTexture`.
   - Verify top-vs-bottom orientation in `Tests/Wallpaper4xTests/EngineTests.swift` whenever changing `ciContext.render(...)` or `CIImage(mtlTexture:)`.
