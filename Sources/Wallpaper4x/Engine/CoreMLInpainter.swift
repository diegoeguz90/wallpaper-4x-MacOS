import Foundation
import CoreML
import CoreImage
import CoreImage.CIFilterBuiltins
import CoreVideo
import AppKit

public enum EraserEngineMode: String, CaseIterable, Identifiable, Sendable {
    case metalGPU = "Metal GPU (Instant)"
    case aiCoreML = "AI Neural Engine (LaMa CoreML)"

    public var id: String { rawValue }
}

/// Hardware-accelerated CoreML Inpainter (LaMa Fast Fourier Convolutions on Apple Neural Engine + GPU).
/// Dynamically inspects model input/output constraints so both `LaMa.mlpackage` (800×800) and custom
/// CoreML inpainting models work seamlessly.
public final class CoreMLInpainter: @unchecked Sendable {
    private let ciContext: CIContext

    public init() {
        self.ciContext = MetalImageEngine.shared?.ciContext ?? CIContext(options: [.highQualityDownsample: true])
    }

    public struct ModelSpec: Sendable {
        public let imageInputName: String
        public let maskInputName: String
        public let outputName: String
        public let inputWidth: Int
        public let inputHeight: Int
    }

    /// Inspects `MLModelDescription` to locate the image input, mask input, output, and spatial dimensions.
    public static func inspectModel(_ model: MLModel) throws -> ModelSpec {
        let desc = model.modelDescription
        let inputs = desc.inputDescriptionsByName
        let outputs = desc.outputDescriptionsByName

        // Identify mask input (prefer name containing "mask", else grayscale image / 1-channel multiarray)
        let maskName = inputs.keys.first(where: { $0.lowercased().contains("mask") })
            ?? inputs.first(where: { $0.value.imageConstraint?.pixelFormatType == kCVPixelFormatType_OneComponent8 })?.key

        let imageName = inputs.keys.first(where: { $0 != maskName && ($0.lowercased().contains("image") || $0.lowercased().contains("img") || $0.lowercased().contains("input")) })
            ?? inputs.keys.first(where: { $0 != maskName })

        guard let imgKey = imageName, let mskKey = maskName else {
            throw UpscalerError.unsupportedModelIO("Expected image and mask inputs in CoreML inpainting model.")
        }

        let outKey = outputs.keys.first(where: { $0.lowercased().contains("output") || $0.lowercased().contains("image") || $0.lowercased().contains("out") })
            ?? outputs.keys.first

        guard let outputKey = outKey else {
            throw UpscalerError.unsupportedModelIO("Missing output feature in CoreML inpainting model.")
        }

        var w = 800
        var h = 800
        if let ic = inputs[imgKey]?.imageConstraint, ic.pixelsWide > 0, ic.pixelsHigh > 0 {
            w = ic.pixelsWide
            h = ic.pixelsHigh
        } else if let mc = inputs[imgKey]?.multiArrayConstraint, mc.shape.count >= 4 {
            h = mc.shape[2].intValue
            w = mc.shape[3].intValue
        }

        return ModelSpec(
            imageInputName: imgKey,
            maskInputName: mskKey,
            outputName: outputKey,
            inputWidth: w,
            inputHeight: h
        )
    }

    /// Runs local CoreML LaMa inpainting on Apple Neural Engine + GPU.
    public func inpaint(
        sourceCGImage: CGImage,
        maskCGImage: CGImage,
        model: MLModel,
        progress: (@Sendable (Double, String) -> Void)? = nil
    ) throws -> CGImage {
        let fullW = sourceCGImage.width
        let fullH = sourceCGImage.height
        guard fullW > 4, fullH > 4 else { return sourceCGImage }

        progress?(0.1, "Inspecting CoreML LaMa model…")
        let spec = try Self.inspectModel(model)

        guard let maskBounds = Self.findMaskBounds(maskCGImage: maskCGImage, targetWidth: fullW, targetHeight: fullH) else {
            return sourceCGImage
        }

        // Crop around the mask with generous context (at least spec.inputWidth when possible)
        let desiredContext = max(spec.inputWidth, max(maskBounds.width, maskBounds.height) * 2)
        let cropSize = min(max(fullW, fullH), desiredContext)
        let cx = maskBounds.x + maskBounds.width / 2
        let cy = maskBounds.y + maskBounds.height / 2

        let halfW = min(fullW, cropSize) / 2
        let halfH = min(fullH, cropSize) / 2
        var cropX = max(0, cx - halfW)
        var cropY = max(0, cy - halfH)
        let cropW = min(fullW, max(maskBounds.width + 64, min(fullW, cropSize)))
        let cropH = min(fullH, max(maskBounds.height + 64, min(fullH, cropSize)))
        cropX = min(cropX, max(0, fullW - cropW))
        cropY = min(cropY, max(0, fullH - cropH))

        // CIImage origin is bottom-left; pixel bounds are top-left
        let ciCropRect = CGRect(
            x: cropX,
            y: fullH - (cropY + cropH),
            width: cropW,
            height: cropH
        )

        let fullSourceCI = CIImage(cgImage: sourceCGImage)
        var fullMaskCI = CIImage(cgImage: maskCGImage)
        if maskCGImage.width != fullW || maskCGImage.height != fullH {
            let sx = CGFloat(fullW) / CGFloat(max(1, maskCGImage.width))
            let sy = CGFloat(fullH) / CGFloat(max(1, maskCGImage.height))
            fullMaskCI = fullMaskCI.transformed(by: CGAffineTransform(scaleX: sx, y: sy))
        }

        // Dilate mask slightly (~2px) to cover watermark anti-aliasing halos
        let dilate = CIFilter.morphologyMaximum()
        dilate.inputImage = fullMaskCI
        dilate.radius = 2.0
        let dilatedMaskCI = (dilate.outputImage ?? fullMaskCI).cropped(to: fullSourceCI.extent)

        let cropSourceCI = fullSourceCI
            .cropped(to: ciCropRect)
            .transformed(by: CGAffineTransform(translationX: -ciCropRect.origin.x, y: -ciCropRect.origin.y))
        let cropMaskCI = dilatedMaskCI
            .cropped(to: ciCropRect)
            .transformed(by: CGAffineTransform(translationX: -ciCropRect.origin.x, y: -ciCropRect.origin.y))

        progress?(0.30, "Preparing \(spec.inputWidth)×\(spec.inputHeight) Neural Engine buffers…")
        let targetSize = CGSize(width: spec.inputWidth, height: spec.inputHeight)
        let resizedSourceCI = resizeCI(cropSourceCI, to: targetSize)
        let resizedMaskCI = resizeCI(cropMaskCI, to: targetSize)

        let inputs = model.modelDescription.inputDescriptionsByName
        var featureDict: [String: MLFeatureValue] = [:]

        // Image input
        if let imgDesc = inputs[spec.imageInputName], imgDesc.type == .image {
            let fmt = imgDesc.imageConstraint?.pixelFormatType ?? kCVPixelFormatType_32BGRA
            let pb = try makePixelBuffer(from: resizedSourceCI, width: spec.inputWidth, height: spec.inputHeight, pixelFormat: fmt)
            featureDict[spec.imageInputName] = MLFeatureValue(pixelBuffer: pb)
        } else {
            let arr = try makeMultiArray(from: resizedSourceCI, width: spec.inputWidth, height: spec.inputHeight, channels: 3)
            featureDict[spec.imageInputName] = MLFeatureValue(multiArray: arr)
        }

        // Mask input
        if let mskDesc = inputs[spec.maskInputName], mskDesc.type == .image {
            let fmt = mskDesc.imageConstraint?.pixelFormatType ?? kCVPixelFormatType_OneComponent8
            let pb = try makePixelBuffer(from: resizedMaskCI, width: spec.inputWidth, height: spec.inputHeight, pixelFormat: fmt)
            featureDict[spec.maskInputName] = MLFeatureValue(pixelBuffer: pb)
        } else {
            let arr = try makeMultiArray(from: resizedMaskCI, width: spec.inputWidth, height: spec.inputHeight, channels: 1)
            featureDict[spec.maskInputName] = MLFeatureValue(multiArray: arr)
        }

        progress?(0.55, "Running LaMa on Apple Neural Engine…")
        let provider = try MLDictionaryFeatureProvider(dictionary: featureDict)
        let prediction = try model.prediction(from: provider)

        guard let outFeature = prediction.featureValue(for: spec.outputName) else {
            throw UpscalerError.unsupportedModelIO("Missing output feature '\(spec.outputName)' in CoreML prediction.")
        }

        let synthesizedModelCI: CIImage
        if let outPB = outFeature.imageBufferValue {
            synthesizedModelCI = CIImage(cvPixelBuffer: outPB)
        } else if let outArr = outFeature.multiArrayValue {
            synthesizedModelCI = try ciImage(from: outArr)
        } else {
            throw UpscalerError.unsupportedModelIO("Output feature '\(spec.outputName)' is neither image nor multiArray.")
        }

        progress?(0.85, "Compositing high-res result…")
        let restoredCropCI = resizeCI(synthesizedModelCI, to: CGSize(width: cropW, height: cropH))

        // Keep unmasked original pixels 100% untouched, only replacing masked region
        let blend = CIFilter.blendWithMask()
        blend.inputImage = restoredCropCI
        blend.backgroundImage = cropSourceCI
        blend.maskImage = cropMaskCI

        guard let blendedCropCI = blend.outputImage?.cropped(to: CGRect(x: 0, y: 0, width: cropW, height: cropH)) else {
            throw UpscalerError.invalidImage
        }

        let positionedCrop = blendedCropCI.transformed(by: CGAffineTransform(translationX: ciCropRect.origin.x, y: ciCropRect.origin.y))
        let compositedFull = positionedCrop.composited(over: fullSourceCI).cropped(to: fullSourceCI.extent)

        let colorSpace = sourceCGImage.colorSpace ?? (CGColorSpace(name: CGColorSpace.displayP3) ?? CGColorSpaceCreateDeviceRGB())
        guard let resultCG = ciContext.createCGImage(compositedFull, from: fullSourceCI.extent, format: .RGBA8, colorSpace: colorSpace) else {
            throw UpscalerError.invalidImage
        }

        progress?(1.0, "Erased with LaMa CoreML")
        return resultCG
    }

    // MARK: - Helpers

    private func resizeCI(_ image: CIImage, to size: CGSize) -> CIImage {
        let extent = image.extent
        let sx = size.width / max(1, extent.width)
        let sy = size.height / max(1, extent.height)
        return image
            .transformed(by: CGAffineTransform(scaleX: sx, y: sy))
            .cropped(to: CGRect(origin: .zero, size: size))
    }

    private func makePixelBuffer(
        from ciImage: CIImage,
        width: Int,
        height: Int,
        pixelFormat: OSType
    ) throws -> CVPixelBuffer {
        var pb: CVPixelBuffer?
        let attrs: [CFString: Any] = [
            kCVPixelBufferCGImageCompatibilityKey: true,
            kCVPixelBufferCGBitmapContextCompatibilityKey: true,
            kCVPixelBufferMetalCompatibilityKey: true,
            kCVPixelBufferIOSurfacePropertiesKey: [:]
        ]
        let status = CVPixelBufferCreate(kCFAllocatorDefault, width, height, pixelFormat, attrs as CFDictionary, &pb)
        guard status == kCVReturnSuccess, let buffer = pb else {
            throw UpscalerError.invalidImage
        }
        let cs: CGColorSpace = (pixelFormat == kCVPixelFormatType_OneComponent8)
            ? CGColorSpaceCreateDeviceGray()
            : (CGColorSpace(name: CGColorSpace.sRGB) ?? CGColorSpaceCreateDeviceRGB())
        ciContext.render(ciImage, to: buffer, bounds: CGRect(x: 0, y: 0, width: width, height: height), colorSpace: cs)
        return buffer
    }

    private func makeMultiArray(from ciImage: CIImage, width: Int, height: Int, channels: Int) throws -> MLMultiArray {
        let cs = channels == 1 ? CGColorSpaceCreateDeviceGray() : (CGColorSpace(name: CGColorSpace.sRGB) ?? CGColorSpaceCreateDeviceRGB())
        guard let cg = ciContext.createCGImage(ciImage, from: CGRect(x: 0, y: 0, width: width, height: height), format: .RGBA8, colorSpace: cs) else {
            throw UpscalerError.invalidImage
        }
        var rgba = [UInt8](repeating: 0, count: width * height * 4)
        let rgbCS = CGColorSpace(name: CGColorSpace.sRGB) ?? CGColorSpaceCreateDeviceRGB()
        guard let ctx = CGContext(
            data: &rgba,
            width: width,
            height: height,
            bitsPerComponent: 8,
            bytesPerRow: width * 4,
            space: rgbCS,
            bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue | CGBitmapInfo.byteOrder32Big.rawValue
        ) else {
            throw UpscalerError.invalidImage
        }
        ctx.draw(cg, in: CGRect(x: 0, y: 0, width: width, height: height))

        let shape: [NSNumber] = [1, NSNumber(value: channels), NSNumber(value: height), NSNumber(value: width)]
        let arr = try MLMultiArray(shape: shape, dataType: .float32)
        let ptr = arr.dataPointer.assumingMemoryBound(to: Float.self)
        let planeSize = width * height
        for y in 0..<height {
            for x in 0..<width {
                let idx = y * width + x
                let pIdx = idx * 4
                if channels == 1 {
                    ptr[idx] = Float(rgba[pIdx]) > 127 ? 1.0 : 0.0
                } else {
                    ptr[idx] = Float(rgba[pIdx + 0]) / 255.0
                    ptr[planeSize + idx] = Float(rgba[pIdx + 1]) / 255.0
                    ptr[planeSize * 2 + idx] = Float(rgba[pIdx + 2]) / 255.0
                }
            }
        }
        return arr
    }

    private func ciImage(from multiArray: MLMultiArray) throws -> CIImage {
        let shape = multiArray.shape.map { $0.intValue }
        let channels = shape.count >= 4 ? shape[1] : shape[0]
        let height = shape.count >= 4 ? shape[2] : shape[1]
        let width = shape.count >= 4 ? shape[3] : shape[2]
        guard channels >= 3, width > 0, height > 0 else {
            throw UpscalerError.unsupportedModelIO("Invalid multiArray output shape \(shape).")
        }

        let planeSize = width * height
        var rgba = [UInt8](repeating: 255, count: planeSize * 4)
        let isFloat16 = multiArray.dataType == .float16
        let fPtr = multiArray.dataPointer.assumingMemoryBound(to: Float.self)
        let hPtr = multiArray.dataPointer.assumingMemoryBound(to: Float16.self)

        @inline(__always)
        func readVal(_ index: Int) -> Float {
            isFloat16 ? Float(hPtr[index]) : fPtr[index]
        }

        // Handle [0, 1] or [0, 255] output range automatically
        let sampleMax = max(readVal(0), max(readVal(planeSize), readVal(planeSize * 2)))
        let scale: Float = sampleMax > 2.0 ? 1.0 : 255.0

        for i in 0..<planeSize {
            rgba[i * 4 + 0] = UInt8(clamping: Int((readVal(i) * scale).rounded()))
            rgba[i * 4 + 1] = UInt8(clamping: Int((readVal(planeSize + i) * scale).rounded()))
            rgba[i * 4 + 2] = UInt8(clamping: Int((readVal(planeSize * 2 + i) * scale).rounded()))
            rgba[i * 4 + 3] = 255
        }

        let cs = CGColorSpace(name: CGColorSpace.sRGB) ?? CGColorSpaceCreateDeviceRGB()
        guard let ctx = CGContext(
            data: &rgba,
            width: width,
            height: height,
            bitsPerComponent: 8,
            bytesPerRow: width * 4,
            space: cs,
            bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue | CGBitmapInfo.byteOrder32Big.rawValue
        ), let cg = ctx.makeImage() else {
            throw UpscalerError.invalidImage
        }
        return CIImage(cgImage: cg)
    }

    private struct PixelBounds {
        let x: Int
        let y: Int
        let width: Int
        let height: Int
    }

    private static func findMaskBounds(maskCGImage: CGImage, targetWidth: Int, targetHeight: Int) -> PixelBounds? {
        let w = maskCGImage.width
        let h = maskCGImage.height
        guard w > 0, h > 0 else { return nil }
        var pixels = [UInt8](repeating: 0, count: w * h)
        let grayCS = CGColorSpaceCreateDeviceGray()
        guard let ctx = CGContext(
            data: &pixels,
            width: w,
            height: h,
            bitsPerComponent: 8,
            bytesPerRow: w,
            space: grayCS,
            bitmapInfo: CGImageAlphaInfo.none.rawValue
        ) else { return nil }
        ctx.draw(maskCGImage, in: CGRect(x: 0, y: 0, width: w, height: h))

        var minX = w, minY = h, maxX = -1, maxY = -1
        for y in 0..<h {
            let row = y * w
            for x in 0..<w where pixels[row + x] > 128 {
                if x < minX { minX = x }
                if x > maxX { maxX = x }
                if y < minY { minY = y }
                if y > maxY { maxY = y }
            }
        }
        guard maxX >= minX, maxY >= minY else { return nil }
        let sx = Double(targetWidth) / Double(w)
        let sy = Double(targetHeight) / Double(h)
        let rx = Int(floor(Double(minX) * sx))
        let ry = Int(floor(Double(minY) * sy))
        let rMaxX = Int(ceil(Double(maxX + 1) * sx))
        let rMaxY = Int(ceil(Double(maxY + 1) * sy))
        return PixelBounds(x: rx, y: ry, width: max(1, rMaxX - rx), height: max(1, rMaxY - ry))
    }
}
