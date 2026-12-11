import Testing
import CoreImage
import AppKit
@testable import Wallpaper4x

struct EngineTests {

    private func makeTestCGImage(width: Int = 64, height: Int = 64) -> CGImage {
        let colorSpace = CGColorSpace(name: CGColorSpace.sRGB)!
        var pixels = [UInt8](repeating: 0, count: width * height * 4)
        for y in 0..<height {
            for x in 0..<width {
                let idx = (y * width + x) * 4
                // Top half bright red, bottom half deep blue, with a crisp white diagonal
                if abs(x - y) < 2 {
                    pixels[idx + 0] = 255
                    pixels[idx + 1] = 255
                    pixels[idx + 2] = 255
                } else if y < height / 2 {
                    pixels[idx + 0] = 220
                    pixels[idx + 1] = 40
                    pixels[idx + 2] = 40
                } else {
                    pixels[idx + 0] = 30
                    pixels[idx + 1] = 80
                    pixels[idx + 2] = 220
                }
                pixels[idx + 3] = 255
            }
        }
        let ctx = CGContext(
            data: &pixels,
            width: width,
            height: height,
            bitsPerComponent: 8,
            bytesPerRow: width * 4,
            space: colorSpace,
            bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue | CGBitmapInfo.byteOrder32Big.rawValue
        )!
        return ctx.makeImage()!
    }

    @Test func metalEngineKernelsAndOrientation() throws {
        guard let engine = MetalImageEngine.shared else {
            return
        }
        let cg = makeTestCGImage(width: 64, height: 64)
        let ci = CIImage(cgImage: cg)

        let denoised = try engine.applyBilateralDenoise(to: ci, strength: 0.03)
        let sharpened = try engine.applyContrastAdaptiveSharpen(to: denoised, sharpness: 0.5)
        let grained = try engine.applyAntiBandingGrain(to: sharpened, amount: 0.02)

        let pipeline = FilterPipeline(metalEngine: engine)
        let outCG = pipeline.renderToCGImage(grained, colorSpace: CGColorSpace(name: CGColorSpace.displayP3)!)
        #expect(outCG != nil)
        #expect(outCG?.width == 64)
        #expect(outCG?.height == 64)

        if let rendered = outCG {
            var sample = [UInt8](repeating: 0, count: 4)
            let ctx = CGContext(
                data: &sample,
                width: 1,
                height: 1,
                bitsPerComponent: 8,
                bytesPerRow: 4,
                space: CGColorSpace(name: CGColorSpace.sRGB)!,
                bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue | CGBitmapInfo.byteOrder32Big.rawValue
            )!
            ctx.draw(rendered, in: CGRect(x: -48, y: -56, width: 64, height: 64))
            #expect(sample[0] > sample[2])
        }
    }

    @Test func tileGridCoverage() {
        let plan = CoreMLUpscaler.planTiles(width: 600, height: 420, tileSize: 256, overlap: 16)
        #expect(!plan.tiles.isEmpty)
        let maxX = plan.tiles.map { $0.x + $0.validWidth }.max() ?? 0
        let maxY = plan.tiles.map { $0.y + $0.validHeight }.max() ?? 0
        #expect(maxX == 600)
        #expect(maxY == 420)
    }

    @Test func wallpaper4xAndBokehAmbientPad() async throws {
        let processor = WallpaperProcessor()
        let src = makeTestCGImage(width: 64, height: 64)
        var settings = FilterSettings()
        settings.bokehMode = .radial
        settings.bokehRadius = 12
        settings.denoise = .low
        settings.sharpness = 0.4

        let target = DisplayTarget(id: "test-4k", name: "Test 4K", width: 320, height: 180, isConnectedScreen: false)

        let result = try await processor.process(
            sourceCGImage: src,
            scaleFactor: .x4,
            engineMode: .metalGPU,
            mlModel: nil,
            filters: settings,
            displayTarget: target,
            fitMode: .bokehAmbientPad,
            colorSpaceOption: .displayP3
        )

        #expect(result.width == 320)
        #expect(result.height == 180)
        #expect(result.elapsedSeconds > 0)
    }

    @Test func metalSmartEraserInpainting() throws {
        guard let inpainter = MetalInpainter.shared else {
            return
        }

        let w = 128
        let h = 128
        let colorSpace = CGColorSpace(name: CGColorSpace.sRGB)!
        var pixels = [UInt8](repeating: 0, count: w * h * 4)
        for y in 0..<h {
            for x in 0..<w {
                let idx = (y * w + x) * 4
                let inRedBox = (x >= 50 && x < 78 && y >= 50 && y < 78)
                if inRedBox {
                    pixels[idx + 0] = 240
                    pixels[idx + 1] = 20
                    pixels[idx + 2] = 20
                } else {
                    pixels[idx + 0] = 35
                    pixels[idx + 1] = 110
                    pixels[idx + 2] = 225
                }
                pixels[idx + 3] = 255
            }
        }
        let ctx = CGContext(
            data: &pixels,
            width: w,
            height: h,
            bitsPerComponent: 8,
            bytesPerRow: w * 4,
            space: colorSpace,
            bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue | CGBitmapInfo.byteOrder32Big.rawValue
        )!
        let srcCG = ctx.makeImage()!

        let stroke = EraserStroke(
            points: [CGPoint(x: 0.4, y: 0.5), CGPoint(x: 0.6, y: 0.5)],
            normalizedRadius: 0.14
        )
        let maskCG = MetalInpainter.rasterizeStrokes([stroke], width: w, height: h)
        #expect(maskCG != nil)

        let outCG = try inpainter.inpaint(sourceCGImage: srcCG, maskCGImage: maskCG!)
        #expect(outCG.width == w)
        #expect(outCG.height == h)

        // Verify the center red box was replaced with surrounding blue
        var centerPx = [UInt8](repeating: 0, count: 4)
        let sampleCtx = CGContext(
            data: &centerPx,
            width: 1,
            height: 1,
            bitsPerComponent: 8,
            bytesPerRow: 4,
            space: colorSpace,
            bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue | CGBitmapInfo.byteOrder32Big.rawValue
        )!
        sampleCtx.draw(outCG, in: CGRect(x: -64, y: -64, width: w, height: h))
        #expect(centerPx[2] > centerPx[0] + 80)
    }

    @Test func coreMLInpainterInitialization() {
        let inpainter = CoreMLInpainter()
        _ = inpainter
        #expect(EraserEngineMode.allCases.count == 2)
    }
}
