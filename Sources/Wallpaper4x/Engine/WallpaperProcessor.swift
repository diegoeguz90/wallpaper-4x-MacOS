import Foundation
import CoreImage
import CoreML
import AppKit
import ImageIO
import UniformTypeIdentifiers

public struct ProcessingResult: Sendable {
    public let cgImage: CGImage
    public let width: Int
    public let height: Int
    public let elapsedSeconds: Double
    public let engineUsed: String
}

public final class WallpaperProcessor: @unchecked Sendable {
    private let coreMLUpscaler = CoreMLUpscaler()
    private let filterPipeline = FilterPipeline()

    public init() {}

    public func process(
        sourceCGImage: CGImage,
        scaleFactor: UpscaleFactor,
        engineMode: UpscaleEngineMode,
        mlModel: MLModel?,
        filters: FilterSettings,
        displayTarget: DisplayTarget,
        fitMode: WallpaperFitMode,
        colorSpaceOption: ColorSpaceOption,
        progress: (@Sendable (Double, String) -> Void)? = nil
    ) async throws -> ProcessingResult {
        let start = CFAbsoluteTimeGetCurrent()
        let srcW = sourceCGImage.width
        let srcH = sourceCGImage.height
        let targetScaledSize = CGSize(width: srcW * scaleFactor.rawValue, height: srcH * scaleFactor.rawValue)

        var upscaledCI: CIImage
        var engineLabel = engineMode.shortName

        // Clean 1px JPEG/skin dots before upscaling so 4x doesn't magnify compression noise
        let cleanedSource = filters.denoise != .none
            ? filterPipeline.preCleanSource(sourceCGImage, denoise: filters.denoise)
            : sourceCGImage

        if scaleFactor == .x1 {
            upscaledCI = CIImage(cgImage: cleanedSource)
            engineLabel = "Native 1x + Metal Filters"
        } else if engineMode == .aiCoreML {
            guard let model = mlModel else {
                throw UpscalerError.noModelLoaded
            }
            let aiCG = try coreMLUpscaler.upscale(cgImage: cleanedSource, model: model, progress: progress)
            let aiCI = CIImage(cgImage: aiCG)
            // If user chose 2x or 3x, supersample cleanly from 4x AI output down to exact target scale
            if aiCG.width != Int(targetScaledSize.width) || aiCG.height != Int(targetScaledSize.height) {
                progress?(0.92, "Supersampling AI output to \(scaleFactor.label)...")
                upscaledCI = filterPipeline.resizeLanczos(aiCI, to: targetScaledSize)
            } else {
                upscaledCI = aiCI
            }
        } else {
            progress?(0.3, "Upscaling \(scaleFactor.label) on Apple Silicon GPU...")
            let baseCI = CIImage(cgImage: cleanedSource)
            upscaledCI = filterPipeline.resizeLanczos(baseCI, to: targetScaledSize)
        }

        try Task.checkCancellation()
        progress?(0.95, "Applying Metal & Bokeh filters...")
        let filteredCI = filterPipeline.applyFilters(to: upscaledCI, settings: filters)

        try Task.checkCancellation()
        progress?(0.98, "Fitting for \(displayTarget.resolutionLabel)...")
        let fittedCI = filterPipeline.fitForWallpaper(filteredCI, target: displayTarget, fitMode: fitMode)

        guard let finalCG = filterPipeline.renderToCGImage(fittedCI, colorSpace: colorSpaceOption.cgColorSpace) else {
            throw UpscalerError.invalidImage
        }

        let elapsed = CFAbsoluteTimeGetCurrent() - start
        progress?(1.0, String(format: "Done in %.2fs", elapsed))

        return ProcessingResult(
            cgImage: finalCG,
            width: finalCG.width,
            height: finalCG.height,
            elapsedSeconds: elapsed,
            engineUsed: engineLabel
        )
    }

    /// Fast GPU preview of filters, Bokeh, and wallpaper framing on a downscaled copy of the source.
    public func renderLivePreview(
        sourceCGImage: CGImage,
        filters: FilterSettings,
        displayTarget: DisplayTarget,
        fitMode: WallpaperFitMode,
        colorSpaceOption: ColorSpaceOption,
        maxDimension: CGFloat = 1100
    ) -> CGImage? {
        let srcW = CGFloat(sourceCGImage.width)
        let srcH = CGFloat(sourceCGImage.height)
        guard srcW > 0, srcH > 0 else { return nil }

        var baseCI = CIImage(cgImage: sourceCGImage)
        let longEdge = max(srcW, srcH)
        if longEdge > maxDimension {
            let scale = maxDimension / longEdge
            baseCI = filterPipeline.resizeLanczos(
                baseCI,
                to: CGSize(width: (srcW * scale).rounded(), height: (srcH * scale).rounded())
            )
        }

        let filteredCI = filterPipeline.applyFilters(to: baseCI, settings: filters)
        let previewTarget = scaledPreviewTarget(for: displayTarget, maxDimension: maxDimension)
        let fittedCI = filterPipeline.fitForWallpaper(filteredCI, target: previewTarget, fitMode: fitMode)
        return filterPipeline.renderToCGImage(fittedCI, colorSpace: colorSpaceOption.cgColorSpace)
    }

    /// Adapts the raw input image to the same display aspect ratio and framing as the processed output
    /// (without upscaling or enhancement filters) so Before/After comparisons align 1:1.
    public func renderAdaptedOriginal(
        sourceCGImage: CGImage,
        displayTarget: DisplayTarget,
        fitMode: WallpaperFitMode,
        colorSpaceOption: ColorSpaceOption,
        maxDimension: CGFloat = 1100
    ) -> CGImage? {
        if fitMode == .originalScaled {
            return sourceCGImage
        }
        let srcW = CGFloat(sourceCGImage.width)
        let srcH = CGFloat(sourceCGImage.height)
        guard srcW > 0, srcH > 0 else { return nil }

        var baseCI = CIImage(cgImage: sourceCGImage)
        let longEdge = max(srcW, srcH)
        if longEdge > maxDimension {
            let scale = maxDimension / longEdge
            baseCI = filterPipeline.resizeLanczos(
                baseCI,
                to: CGSize(width: (srcW * scale).rounded(), height: (srcH * scale).rounded())
            )
        }

        let previewTarget = scaledPreviewTarget(for: displayTarget, maxDimension: maxDimension)
        let fittedCI = filterPipeline.fitForWallpaper(baseCI, target: previewTarget, fitMode: fitMode)
        return filterPipeline.renderToCGImage(fittedCI, colorSpace: colorSpaceOption.cgColorSpace)
    }

    private func scaledPreviewTarget(for displayTarget: DisplayTarget, maxDimension: CGFloat) -> DisplayTarget {
        let maxDisplayEdge = CGFloat(max(displayTarget.width, displayTarget.height))
        let scale = maxDisplayEdge > 0 ? min(1.0, maxDimension / maxDisplayEdge) : 1.0
        return DisplayTarget(
            id: displayTarget.id,
            name: displayTarget.name,
            width: max(320, Int((CGFloat(displayTarget.width) * scale).rounded())),
            height: max(200, Int((CGFloat(displayTarget.height) * scale).rounded())),
            isConnectedScreen: displayTarget.isConnectedScreen
        )
    }

    // MARK: - High-Quality Export & Wallpaper Application

    public static func exportImage(
        _ cgImage: CGImage,
        to url: URL,
        format: ExportFormat
    ) throws {
        let utType: UTType
        var properties: [CFString: Any] = [:]

        switch format {
        case .png:
            utType = .png
        case .tiff:
            utType = .tiff
            properties[kCGImageDestinationLossyCompressionQuality] = 1.0
        case .heic:
            utType = .heic
            properties[kCGImageDestinationLossyCompressionQuality] = 0.96
        case .jpeg:
            utType = .jpeg
            properties[kCGImageDestinationLossyCompressionQuality] = 0.98
        }

        guard let destination = CGImageDestinationCreateWithURL(url as CFURL, utType.identifier as CFString, 1, nil) else {
            throw NSError(domain: "Wallpaper4x", code: -1, userInfo: [
                NSLocalizedDescriptionKey: "Could not create image destination at \(url.path)"
            ])
        }
        CGImageDestinationAddImage(destination, cgImage, properties as CFDictionary)
        if !CGImageDestinationFinalize(destination) {
            throw NSError(domain: "Wallpaper4x", code: -2, userInfo: [
                NSLocalizedDescriptionKey: "Failed to write \(format.rawValue) image."
            ])
        }
    }

    @MainActor
    public static func setAsDesktopWallpaper(_ cgImage: CGImage, targetScreenName: String? = nil) throws -> URL {
        let appSupport = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask).first!
        let wallDir = appSupport.appendingPathComponent("Wallpaper4x/Wallpapers", isDirectory: true)
        try FileManager.default.createDirectory(at: wallDir, withIntermediateDirectories: true)

        let timestamp = Int(Date().timeIntervalSince1970)
        let fileURL = wallDir.appendingPathComponent("wallpaper_\(timestamp).png")
        try exportImage(cgImage, to: fileURL, format: .png)

        let workspace = NSWorkspace.shared
        let screens = NSScreen.screens
        let matchingScreens = targetScreenName == nil
            ? screens
            : screens.filter { targetScreenName!.contains($0.localizedName) }

        let targetScreens = matchingScreens.isEmpty ? screens : matchingScreens
        for screen in targetScreens {
            try workspace.setDesktopImageURL(fileURL, for: screen, options: [
                .imageScaling: NSImageScaling.scaleProportionallyUpOrDown.rawValue,
                .allowClipping: true
            ])
        }
        return fileURL
    }
}
