import Foundation
import CoreML
import CoreImage
import Accelerate
import AppKit

public enum UpscalerError: Error, LocalizedError {
    case noModelLoaded
    case invalidImage
    case unsupportedModelIO(String)

    public var errorDescription: String? {
        switch self {
        case .noModelLoaded:
            return "No CoreML super-resolution model is installed. Open AI Models to download one, or switch to Metal GPU Fast."
        case .invalidImage:
            return "Could not decode input image pixels for upscaling."
        case .unsupportedModelIO(let msg):
            return "Unsupported CoreML model input/output specification: \(msg)"
        }
    }
}

public struct TileGridPlan: Sendable {
    public struct Tile: Sendable {
        public let x: Int
        public let y: Int
        public let validWidth: Int
        public let validHeight: Int
    }

    public let tiles: [Tile]
    public let tileSize: Int
    public let overlap: Int
    public let stride: Int
}

public final class CoreMLUpscaler: @unchecked Sendable {
    public init() {}

    /// Computes a deterministic overlapping tile grid for an image of size (width, height).
    public static func planTiles(width: Int, height: Int, tileSize: Int, overlap: Int) -> TileGridPlan {
        let stride = max(16, tileSize - overlap * 2)
        var tiles: [TileGridPlan.Tile] = []

        var y = 0
        while y < height {
            var x = 0
            while x < width {
                let validW = min(tileSize, width - x)
                let validH = min(tileSize, height - y)
                tiles.append(TileGridPlan.Tile(x: x, y: y, validWidth: validW, validHeight: validH))
                if x + tileSize >= width { break }
                x += stride
            }
            if y + tileSize >= height { break }
            y += stride
        }
        return TileGridPlan(tiles: tiles, tileSize: tileSize, overlap: overlap, stride: stride)
    }

    /// Upscales a CGImage using the provided CoreML model with seamless overlapping tiles.
    public func upscale(
        cgImage: CGImage,
        model: MLModel,
        progress: (@Sendable (Double, String) -> Void)? = nil
    ) throws -> CGImage {
        let desc = model.modelDescription
        guard let (inputName, inputDesc) = desc.inputDescriptionsByName.first,
              let (outputName, outputDesc) = desc.outputDescriptionsByName.first else {
            throw UpscalerError.unsupportedModelIO("Missing input or output feature description.")
        }

        // Determine tile dimensions & model scale factor
        let (tileW, tileH, isImageInput) = try parseInputSpec(inputDesc)
        let (outW, outH, isImageOutput) = try parseOutputSpec(outputDesc, fallbackScale: 4, inW: tileW, inH: tileH)
        let scaleX = max(1, outW / tileW)
        let scaleY = max(1, outH / tileH)

        let srcW = cgImage.width
        let srcH = cgImage.height
        let dstW = srcW * scaleX
        let dstH = srcH * scaleY

        // Read source pixels into RGBA8 buffer (sRGB/P3 normalized byte order)
        let colorSpace = cgImage.colorSpace ?? (CGColorSpace(name: CGColorSpace.sRGB) ?? CGColorSpaceCreateDeviceRGB())
        var srcRGBA = [UInt8](repeating: 0, count: srcW * srcH * 4)
        guard let srcCtx = CGContext(
            data: &srcRGBA,
            width: srcW,
            height: srcH,
            bitsPerComponent: 8,
            bytesPerRow: srcW * 4,
            space: colorSpace,
            bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue | CGBitmapInfo.byteOrder32Big.rawValue
        ) else {
            throw UpscalerError.invalidImage
        }
        srcCtx.draw(cgImage, in: CGRect(x: 0, y: 0, width: srcW, height: srcH))

        let overlap = min(16, tileW / 8)
        let plan = Self.planTiles(width: srcW, height: srcH, tileSize: tileW, overlap: overlap)

        // Float32 accumulation buffers for seamless feathered blending
        var accumRGB = [Float](repeating: 0, count: dstW * dstH * 3)
        var accumWeight = [Float](repeating: 0, count: dstW * dstH)

        let totalTiles = max(1, plan.tiles.count)

        for (idx, tile) in plan.tiles.enumerated() {
            try Task.checkCancellation()
            progress?(Double(idx) / Double(totalTiles), "AI Neural Engine: Tile \(idx + 1)/\(totalTiles)")

            let tileInputRGBA = extractPaddedTile(
                from: srcRGBA,
                srcW: srcW,
                srcH: srcH,
                originX: tile.x,
                originY: tile.y,
                tileW: tileW,
                tileH: tileH
            )

            let provider: MLFeatureProvider
            if isImageInput {
                let pb = try makePixelBuffer(from: tileInputRGBA, width: tileW, height: tileH, colorSpace: colorSpace)
                provider = try MLDictionaryFeatureProvider(dictionary: [inputName: MLFeatureValue(pixelBuffer: pb)])
            } else {
                let arr = try makeCHWMultiArray(from: tileInputRGBA, width: tileW, height: tileH, constraint: inputDesc.multiArrayConstraint)
                provider = try MLDictionaryFeatureProvider(dictionary: [inputName: MLFeatureValue(multiArray: arr)])
            }

            let outputFeatures = try model.prediction(from: provider)
            guard let outVal = outputFeatures.featureValue(for: outputName) else {
                throw UpscalerError.unsupportedModelIO("Output feature '\(outputName)' missing.")
            }

            let outRGBFloat: [Float]
            if isImageOutput, let outPB = outVal.imageBufferValue {
                outRGBFloat = extractRGBFloats(from: outPB, width: outW, height: outH)
            } else if let outArr = outVal.multiArrayValue {
                outRGBFloat = extractRGBFloats(from: outArr, width: outW, height: outH)
            } else {
                throw UpscalerError.unsupportedModelIO("Unsupported output type.")
            }

            blendTileIntoOutput(
                tileRGB: outRGBFloat,
                tileOutW: outW,
                tileOutH: outH,
                validOutW: tile.validWidth * scaleX,
                validOutH: tile.validHeight * scaleY,
                dstOriginX: tile.x * scaleX,
                dstOriginY: tile.y * scaleY,
                dstW: dstW,
                dstH: dstH,
                featherPx: overlap * scaleX,
                hasLeftNeighbor: tile.x > 0,
                hasTopNeighbor: tile.y > 0,
                hasRightNeighbor: tile.x + tile.validWidth < srcW,
                hasBottomNeighbor: tile.y + tile.validHeight < srcH,
                accumRGB: &accumRGB,
                accumWeight: &accumWeight
            )
        }

        progress?(1.0, "Finalizing AI upscaled image...")

        var dstRGBA = [UInt8](repeating: 255, count: dstW * dstH * 4)
        for i in 0..<(dstW * dstH) {
            let w = max(accumWeight[i], 1e-5)
            let rawR = accumRGB[i * 3 + 0] / w
            let rawG = accumRGB[i * 3 + 1] / w
            let rawB = accumRGB[i * 3 + 2] / w
            let r = rawR.isFinite ? min(max(rawR, 0), 1) : 0
            let g = rawG.isFinite ? min(max(rawG, 0), 1) : 0
            let b = rawB.isFinite ? min(max(rawB, 0), 1) : 0
            dstRGBA[i * 4 + 0] = UInt8((r * 255.0).rounded())
            dstRGBA[i * 4 + 1] = UInt8((g * 255.0).rounded())
            dstRGBA[i * 4 + 2] = UInt8((b * 255.0).rounded())
            dstRGBA[i * 4 + 3] = 255
        }

        guard let outCtx = CGContext(
            data: &dstRGBA,
            width: dstW,
            height: dstH,
            bitsPerComponent: 8,
            bytesPerRow: dstW * 4,
            space: colorSpace,
            bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue | CGBitmapInfo.byteOrder32Big.rawValue
        ), let resultCG = outCtx.makeImage() else {
            throw UpscalerError.invalidImage
        }

        return resultCG
    }

    // MARK: - Model Spec Introspection

    private func parseInputSpec(_ desc: MLFeatureDescription) throws -> (Int, Int, Bool) {
        if desc.type == .image, let imgC = desc.imageConstraint {
            let w = imgC.pixelsWide > 0 ? imgC.pixelsWide : 256
            let h = imgC.pixelsHigh > 0 ? imgC.pixelsHigh : 256
            return (w, h, true)
        }
        if desc.type == .multiArray, let arrC = desc.multiArrayConstraint {
            let shape = arrC.shape.map { $0.intValue }
            if shape.count == 4 {
                return (shape[3], shape[2], false)
            }
        }
        throw UpscalerError.unsupportedModelIO("Input must be 4D MultiArray [1,3,H,W] or Image.")
    }

    private func parseOutputSpec(_ desc: MLFeatureDescription, fallbackScale: Int, inW: Int, inH: Int) throws -> (Int, Int, Bool) {
        if desc.type == .image, let imgC = desc.imageConstraint {
            let w = imgC.pixelsWide > 0 ? imgC.pixelsWide : inW * fallbackScale
            let h = imgC.pixelsHigh > 0 ? imgC.pixelsHigh : inH * fallbackScale
            return (w, h, true)
        }
        if desc.type == .multiArray, let arrC = desc.multiArrayConstraint {
            let shape = arrC.shape.map { $0.intValue }
            if shape.count == 4 {
                let h = shape[2] > 0 ? shape[2] : inH * fallbackScale
                let w = shape[3] > 0 ? shape[3] : inW * fallbackScale
                return (w, h, false)
            }
        }
        return (inW * fallbackScale, inH * fallbackScale, false)
    }

    // MARK: - Tile Extraction & Blending

    private func extractPaddedTile(
        from srcRGBA: [UInt8],
        srcW: Int,
        srcH: Int,
        originX: Int,
        originY: Int,
        tileW: Int,
        tileH: Int
    ) -> [UInt8] {
        var tile = [UInt8](repeating: 0, count: tileW * tileH * 4)
        for ty in 0..<tileH {
            let sy = min(originY + ty, srcH - 1)
            for tx in 0..<tileW {
                let sx = min(originX + tx, srcW - 1)
                let srcIdx = (sy * srcW + sx) * 4
                let dstIdx = (ty * tileW + tx) * 4
                tile[dstIdx + 0] = srcRGBA[srcIdx + 0]
                tile[dstIdx + 1] = srcRGBA[srcIdx + 1]
                tile[dstIdx + 2] = srcRGBA[srcIdx + 2]
                tile[dstIdx + 3] = 255
            }
        }
        return tile
    }

    private func blendTileIntoOutput(
        tileRGB: [Float],
        tileOutW: Int,
        tileOutH: Int,
        validOutW: Int,
        validOutH: Int,
        dstOriginX: Int,
        dstOriginY: Int,
        dstW: Int,
        dstH: Int,
        featherPx: Int,
        hasLeftNeighbor: Bool,
        hasTopNeighbor: Bool,
        hasRightNeighbor: Bool,
        hasBottomNeighbor: Bool,
        accumRGB: inout [Float],
        accumWeight: inout [Float]
    ) {
        let f = Float(max(1, featherPx))
        let copyW = min(validOutW, dstW - dstOriginX)
        let copyH = min(validOutH, dstH - dstOriginY)

        for ly in 0..<copyH {
            let wyTop = hasTopNeighbor ? min(1.0, Float(ly + 1) / f) : 1.0
            let wyBot = hasBottomNeighbor ? min(1.0, Float(copyH - ly) / f) : 1.0
            let wy = min(wyTop, wyBot)

            let dy = dstOriginY + ly
            for lx in 0..<copyW {
                let wxLeft = hasLeftNeighbor ? min(1.0, Float(lx + 1) / f) : 1.0
                let wxRight = hasRightNeighbor ? min(1.0, Float(copyW - lx) / f) : 1.0
                let weight = max(0.001, min(wxLeft, wxRight) * wy)

                let tileIdx = (ly * tileOutW + lx) * 3
                let dstPixelIdx = dy * dstW + (dstOriginX + lx)
                let dstRGBIdx = dstPixelIdx * 3

                accumRGB[dstRGBIdx + 0] += tileRGB[tileIdx + 0] * weight
                accumRGB[dstRGBIdx + 1] += tileRGB[tileIdx + 1] * weight
                accumRGB[dstRGBIdx + 2] += tileRGB[tileIdx + 2] * weight
                accumWeight[dstPixelIdx] += weight
            }
        }
    }

    // MARK: - CoreML Buffer Conversions

    private func makeCHWMultiArray(
        from rgba: [UInt8],
        width: Int,
        height: Int,
        constraint: MLMultiArrayConstraint?
    ) throws -> MLMultiArray {
        let dataType = constraint?.dataType ?? .float32
        let shape: [NSNumber] = [1, 3, NSNumber(value: height), NSNumber(value: width)]
        let array = try MLMultiArray(shape: shape, dataType: dataType)
        let planeSize = width * height
        let inv255: Float = 1.0 / 255.0

        if dataType == .float16 {
            let ptr = array.dataPointer.assumingMemoryBound(to: Float16.self)
            for i in 0..<planeSize {
                ptr[i] = Float16(Float(rgba[i * 4 + 0]) * inv255)
                ptr[planeSize + i] = Float16(Float(rgba[i * 4 + 1]) * inv255)
                ptr[planeSize * 2 + i] = Float16(Float(rgba[i * 4 + 2]) * inv255)
            }
        } else {
            let ptr = array.dataPointer.assumingMemoryBound(to: Float.self)
            for i in 0..<planeSize {
                ptr[i] = Float(rgba[i * 4 + 0]) * inv255
                ptr[planeSize + i] = Float(rgba[i * 4 + 1]) * inv255
                ptr[planeSize * 2 + i] = Float(rgba[i * 4 + 2]) * inv255
            }
        }
        return array
    }

    private func extractRGBFloats(from array: MLMultiArray, width: Int, height: Int) -> [Float] {
        let planeSize = width * height
        var out = [Float](repeating: 0, count: planeSize * 3)

        if array.dataType == .float16 {
            let ptr = array.dataPointer.assumingMemoryBound(to: Float16.self)
            for i in 0..<planeSize {
                out[i * 3 + 0] = Float(ptr[i])
                out[i * 3 + 1] = Float(ptr[planeSize + i])
                out[i * 3 + 2] = Float(ptr[planeSize * 2 + i])
            }
        } else {
            let ptr = array.dataPointer.assumingMemoryBound(to: Float.self)
            for i in 0..<planeSize {
                out[i * 3 + 0] = ptr[i]
                out[i * 3 + 1] = ptr[planeSize + i]
                out[i * 3 + 2] = ptr[planeSize * 2 + i]
            }
        }
        return out
    }

    private func makePixelBuffer(from rgba: [UInt8], width: Int, height: Int, colorSpace: CGColorSpace) throws -> CVPixelBuffer {
        var pixelBuffer: CVPixelBuffer?
        let attrs: [CFString: Any] = [
            kCVPixelBufferCGImageCompatibilityKey: true,
            kCVPixelBufferCGBitmapContextCompatibilityKey: true,
            kCVPixelBufferMetalCompatibilityKey: true
        ]
        CVPixelBufferCreate(kCFAllocatorDefault, width, height, kCVPixelFormatType_32BGRA, attrs as CFDictionary, &pixelBuffer)
        guard let pb = pixelBuffer else { throw UpscalerError.invalidImage }

        CVPixelBufferLockBaseAddress(pb, [])
        defer { CVPixelBufferUnlockBaseAddress(pb, []) }
        if let base = CVPixelBufferGetBaseAddress(pb) {
            let bytesPerRow = CVPixelBufferGetBytesPerRow(pb)
            rgba.withUnsafeBytes { rawBuf in
                guard let ptr = rawBuf.baseAddress else { return }
                if let ctx = CGContext(
                    data: base,
                    width: width,
                    height: height,
                    bitsPerComponent: 8,
                    bytesPerRow: bytesPerRow,
                    space: colorSpace,
                    bitmapInfo: CGImageAlphaInfo.premultipliedFirst.rawValue | CGBitmapInfo.byteOrder32Little.rawValue
                ), let srcCG = CGContext(
                    data: UnsafeMutableRawPointer(mutating: ptr),
                    width: width,
                    height: height,
                    bitsPerComponent: 8,
                    bytesPerRow: width * 4,
                    space: colorSpace,
                    bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue | CGBitmapInfo.byteOrder32Big.rawValue
                )?.makeImage() {
                    ctx.draw(srcCG, in: CGRect(x: 0, y: 0, width: width, height: height))
                }
            }
        }
        return pb
    }

    private func extractRGBFloats(from pb: CVPixelBuffer, width: Int, height: Int) -> [Float] {
        var out = [Float](repeating: 0, count: width * height * 3)
        CVPixelBufferLockBaseAddress(pb, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(pb, .readOnly) }
        guard let base = CVPixelBufferGetBaseAddress(pb) else { return out }
        let bpr = CVPixelBufferGetBytesPerRow(pb)
        let ptr = base.assumingMemoryBound(to: UInt8.self)
        let inv255: Float = 1.0 / 255.0
        for y in 0..<height {
            let row = ptr + y * bpr
            for x in 0..<width {
                let idx = (y * width + x) * 3
                out[idx + 0] = Float(row[x * 4 + 2]) * inv255 // R from BGRA
                out[idx + 1] = Float(row[x * 4 + 1]) * inv255 // G
                out[idx + 2] = Float(row[x * 4 + 0]) * inv255 // B
            }
        }
        return out
    }
}
