import Foundation
import CoreImage
import CoreImage.CIFilterBuiltins
import Vision
import AppKit

public final class FilterPipeline: @unchecked Sendable {
    private let metalEngine: MetalImageEngine?
    private let ciContext: CIContext

    public init(metalEngine: MetalImageEngine? = MetalImageEngine.shared) {
        self.metalEngine = metalEngine
        if let engine = metalEngine {
            self.ciContext = engine.ciContext
        } else {
            self.ciContext = CIContext(options: [.highQualityDownsample: true])
        }
    }

    // MARK: - Lanczos High-Precision Resize

    public func resizeLanczos(_ image: CIImage, to targetSize: CGSize) -> CIImage {
        let extent = image.extent
        guard extent.width > 0, extent.height > 0, targetSize.width > 0, targetSize.height > 0 else {
            return image
        }
        let scaleX = targetSize.width / extent.width
        let scaleY = targetSize.height / extent.height
        if abs(scaleX - 1.0) < 0.001 && abs(scaleY - 1.0) < 0.001 {
            return image
        }

        let normalized = image.transformed(by: CGAffineTransform(translationX: -extent.origin.x, y: -extent.origin.y))
        let filter = CIFilter.lanczosScaleTransform()
        filter.inputImage = normalized
        filter.scale = Float(scaleY)
        filter.aspectRatio = Float(scaleX / scaleY)

        let out = filter.outputImage ?? normalized.transformed(by: CGAffineTransform(scaleX: scaleX, y: scaleY))
        return out.cropped(to: CGRect(origin: .zero, size: targetSize))
    }

    // MARK: - Pre-Upscale 1x De-JPEG & Despeckle

    /// Cleans 1px JPEG compression dots and noise on the 1x source before 4x magnification.
    public func preCleanSource(_ cgImage: CGImage, denoise: DenoiseLevel) -> CGImage {
        guard denoise != .none, let engine = metalEngine else { return cgImage }
        var current = CIImage(cgImage: cgImage)
        let threshold: Float = denoise == .high ? 0.065 : (denoise == .medium ? 0.045 : 0.03)
        if let despeckled = try? engine.applyDespeckle(to: current, threshold: threshold) {
            current = despeckled
        }
        if let denoised = try? engine.applyBilateralDenoise(to: current, strength: denoise.strength * 0.85) {
            current = denoised
        }
        let cs = cgImage.colorSpace ?? (CGColorSpace(name: CGColorSpace.sRGB) ?? CGColorSpaceCreateDeviceRGB())
        return ciContext.createCGImage(current, from: current.extent.integral, format: .RGBA8, colorSpace: cs) ?? cgImage
    }

    // MARK: - Full Filter & Bokeh Stack

    public func applyFilters(to inputImage: CIImage, settings: FilterSettings) -> CIImage {
        var current = inputImage
        let extent = current.extent

        // 1. Post-upscale Despeckle + Edge-preserving Metal Bilateral Denoise
        if settings.denoise != .none, let engine = metalEngine {
            let threshold: Float = settings.denoise == .high ? 0.055 : (settings.denoise == .medium ? 0.038 : 0.025)
            if let despeckled = try? engine.applyDespeckle(to: current, threshold: threshold) {
                current = despeckled
            }
            if let denoised = try? engine.applyBilateralDenoise(to: current, strength: settings.denoise.strength * 0.65) {
                current = denoised
            }
        }

        // 2. Bokeh Depth-of-Field
        switch settings.bokehMode {
        case .off:
            break
        case .aiSubject:
            current = applyAISubjectBokeh(to: current, settings: settings)
        case .radial:
            current = applyRadialBokeh(to: current, settings: settings)
        case .tiltShift:
            current = applyTiltShiftBokeh(to: current, settings: settings)
        }

        // 3. Detail Clarity (Unsharp Mask) + Metal Contrast-Adaptive Sharpening (CAS)
        if settings.clarity > 0.01 {
            let unsharp = CIFilter.unsharpMask()
            unsharp.inputImage = current
            unsharp.radius = 1.6
            unsharp.intensity = settings.clarity * 0.9
            current = unsharp.outputImage?.cropped(to: extent) ?? current
        }

        if settings.sharpness > 0.005, let engine = metalEngine {
            if let sharpened = try? engine.applyContrastAdaptiveSharpen(to: current, sharpness: settings.sharpness) {
                current = sharpened
            }
        } else if settings.sharpness > 0.005 {
            let sharpen = CIFilter.sharpenLuminance()
            sharpen.inputImage = current
            sharpen.sharpness = settings.sharpness * 0.8
            current = sharpen.outputImage?.cropped(to: extent) ?? current
        }

        // 4. Vibrance & Contrast
        if abs(settings.vibrance) > 0.01 {
            let vib = CIFilter.vibrance()
            vib.inputImage = current
            vib.amount = settings.vibrance
            current = vib.outputImage?.cropped(to: extent) ?? current
        }

        if abs(settings.contrast - 1.0) > 0.01 {
            let cc = CIFilter.colorControls()
            cc.inputImage = current
            cc.contrast = settings.contrast
            current = cc.outputImage?.cropped(to: extent) ?? current
        }

        // 5. Warmth (Temperature & Tint)
        if abs(settings.warmth) > 0.01 {
            let temp = CIFilter.temperatureAndTint()
            temp.inputImage = current
            temp.neutral = CIVector(x: 6500, y: 0)
            temp.targetNeutral = CIVector(x: 6500 + CGFloat(settings.warmth * 1600), y: 0)
            current = temp.outputImage?.cropped(to: extent) ?? current
        }

        // 6. Vignette
        if settings.vignette > 0.01 {
            let vig = CIFilter.vignette()
            vig.inputImage = current
            vig.intensity = settings.vignette * 1.4
            vig.radius = 1.5
            current = vig.outputImage?.cropped(to: extent) ?? current
        }

        // 7. Anti-Banding Grain (Metal)
        if settings.antiBandingGrain > 0.001, let engine = metalEngine {
            if let grained = try? engine.applyAntiBandingGrain(to: current, amount: settings.antiBandingGrain * 0.15) {
                current = grained
            }
        }

        return current.cropped(to: extent)
    }

    // MARK: - Bokeh Implementations

    private func makeBokehBlurred(_ image: CIImage, settings: FilterSettings) -> CIImage {
        let extent = image.extent
        let clamped = image.clampedToExtent()
        // Scale bokeh radius proportionally so 4K/5K/6K upscales match preview blur strength.
        let resolutionScale = max(1.0, Float(max(extent.width, extent.height)) / 1400.0)
        let bokeh = CIFilter.bokehBlur()
        bokeh.inputImage = clamped
        bokeh.radius = min(settings.bokehRadius * resolutionScale, 120.0)
        bokeh.ringAmount = settings.bokehRingAmount
        bokeh.ringSize = 0.15
        bokeh.softness = settings.bokehSoftness
        return (bokeh.outputImage ?? clamped).cropped(to: extent)
    }

    private func applyAISubjectBokeh(to image: CIImage, settings: FilterSettings) -> CIImage {
        let extent = image.extent
        if #available(macOS 14.0, *) {
            let request = VNGenerateForegroundInstanceMaskRequest()
            let handler = VNImageRequestHandler(ciImage: image, options: [:])
            do {
                try handler.perform([request])
                if let result = request.results?.first, !result.allInstances.isEmpty {
                    let maskBuffer = try result.generateScaledMaskForImage(forInstances: result.allInstances, from: handler)
                    var maskImage = CIImage(cvPixelBuffer: maskBuffer)
                    // Ensure mask matches exact extent
                    let sx = extent.width / max(1, maskImage.extent.width)
                    let sy = extent.height / max(1, maskImage.extent.height)
                    maskImage = maskImage
                        .transformed(by: CGAffineTransform(scaleX: sx, y: sy))
                        .transformed(by: CGAffineTransform(translationX: extent.origin.x, y: extent.origin.y))
                        .cropped(to: extent)

                    // Feather mask edges slightly for natural optical transition
                    let feather = CIFilter.gaussianBlur()
                    feather.inputImage = maskImage.clampedToExtent()
                    feather.radius = 4.0
                    let featheredMask = (feather.outputImage ?? maskImage).cropped(to: extent)

                    let blurredBG = makeBokehBlurred(image, settings: settings)
                    let blend = CIFilter.blendWithMask()
                    blend.inputImage = image
                    blend.backgroundImage = blurredBG
                    blend.maskImage = featheredMask
                    return blend.outputImage?.cropped(to: extent) ?? image
                }
            } catch {
                // Fall back to radial bokeh if Vision segmentation fails on abstract art
            }
        }
        return applyRadialBokeh(to: image, settings: settings)
    }

    private func applyRadialBokeh(to image: CIImage, settings: FilterSettings) -> CIImage {
        let extent = image.extent
        let cx = extent.origin.x + extent.width * CGFloat(settings.focusPointX)
        let cy = extent.origin.y + extent.height * CGFloat(1.0 - settings.focusPointY)
        let minDim = min(extent.width, extent.height)
        let innerR = minDim * CGFloat(settings.focusRadius) * 0.65
        let outerR = minDim * CGFloat(settings.focusRadius) * 1.55

        let radial = CIFilter.radialGradient()
        radial.center = CGPoint(x: cx, y: cy)
        radial.radius0 = Float(innerR)
        radial.radius1 = Float(max(innerR + 10, outerR))
        radial.color0 = CIColor.white // Sharp center
        radial.color1 = CIColor.black // Bokeh periphery

        guard let mask = radial.outputImage?.cropped(to: extent) else { return image }
        let blurred = makeBokehBlurred(image, settings: settings)

        let blend = CIFilter.blendWithMask()
        blend.inputImage = image
        blend.backgroundImage = blurred
        blend.maskImage = mask
        return blend.outputImage?.cropped(to: extent) ?? image
    }

    private func applyTiltShiftBokeh(to image: CIImage, settings: FilterSettings) -> CIImage {
        let extent = image.extent
        let centerY = extent.origin.y + extent.height * CGFloat(1.0 - settings.focusPointY)
        let bandHalf = extent.height * CGFloat(settings.focusRadius) * 0.6

        let topGrad = CIFilter.linearGradient()
        topGrad.point0 = CGPoint(x: 0, y: centerY + bandHalf * 0.5)
        topGrad.point1 = CGPoint(x: 0, y: centerY + bandHalf * 1.8)
        topGrad.color0 = CIColor.white
        topGrad.color1 = CIColor.black

        let botGrad = CIFilter.linearGradient()
        botGrad.point0 = CGPoint(x: 0, y: centerY - bandHalf * 0.5)
        botGrad.point1 = CGPoint(x: 0, y: centerY - bandHalf * 1.8)
        botGrad.color0 = CIColor.white
        botGrad.color1 = CIColor.black

        guard let topImg = topGrad.outputImage?.cropped(to: extent),
              let botImg = botGrad.outputImage?.cropped(to: extent) else { return image }

        let mult = CIFilter.multiplyCompositing()
        mult.inputImage = topImg
        mult.backgroundImage = botImg
        guard let mask = mult.outputImage?.cropped(to: extent) else { return image }

        let blurred = makeBokehBlurred(image, settings: settings)
        let blend = CIFilter.blendWithMask()
        blend.inputImage = image
        blend.backgroundImage = blurred
        blend.maskImage = mask
        return blend.outputImage?.cropped(to: extent) ?? image
    }

    // MARK: - Wallpaper Aspect-Ratio Fitting

    public func fitForWallpaper(
        _ image: CIImage,
        target: DisplayTarget,
        fitMode: WallpaperFitMode
    ) -> CIImage {
        let targetW = CGFloat(target.width)
        let targetH = CGFloat(target.height)
        let targetRect = CGRect(x: 0, y: 0, width: targetW, height: targetH)

        let extent = image.extent
        guard extent.width > 0, extent.height > 0 else { return image }

        if fitMode == .originalScaled {
            return image.transformed(by: CGAffineTransform(translationX: -extent.origin.x, y: -extent.origin.y))
        }

        let normalized = image.transformed(by: CGAffineTransform(translationX: -extent.origin.x, y: -extent.origin.y))
        let srcAspect = extent.width / extent.height
        let dstAspect = targetW / targetH

        switch fitMode {
        case .originalScaled:
            return normalized

        case .fillCrop:
            let scale = srcAspect > dstAspect ? (targetH / extent.height) : (targetW / extent.width)
            let scaledW = extent.width * scale
            let scaledH = extent.height * scale
            let resized = resizeLanczos(normalized, to: CGSize(width: scaledW, height: scaledH))
            let offsetX = (scaledW - targetW) * 0.5
            let offsetY = (scaledH - targetH) * 0.5
            return resized
                .cropped(to: CGRect(x: offsetX, y: offsetY, width: targetW, height: targetH))
                .transformed(by: CGAffineTransform(translationX: -offsetX, y: -offsetY))

        case .fitContain:
            let scale = min(targetW / extent.width, targetH / extent.height)
            let scaledW = (extent.width * scale).rounded()
            let scaledH = (extent.height * scale).rounded()
            let fg = resizeLanczos(normalized, to: CGSize(width: scaledW, height: scaledH))
                .transformed(by: CGAffineTransform(translationX: (targetW - scaledW) * 0.5, y: (targetH - scaledH) * 0.5))
            let bg = CIImage(color: CIColor(red: 0.04, green: 0.04, blue: 0.05, alpha: 1.0)).cropped(to: targetRect)
            return fg.composited(over: bg).cropped(to: targetRect)

        case .bokehAmbientPad:
            // Background: Aspect-fill + heavy bokeh + subtle darkening
            let bgScale = srcAspect > dstAspect ? (targetH / extent.height) : (targetW / extent.width)
            let bgScaledW = extent.width * bgScale
            let bgScaledH = extent.height * bgScale
            let bgResized = resizeLanczos(normalized, to: CGSize(width: bgScaledW, height: bgScaledH))
            let bgOffsetX = (bgScaledW - targetW) * 0.5
            let bgOffsetY = (bgScaledH - targetH) * 0.5
            let bgCropped = bgResized
                .cropped(to: CGRect(x: bgOffsetX, y: bgOffsetY, width: targetW, height: targetH))
                .transformed(by: CGAffineTransform(translationX: -bgOffsetX, y: -bgOffsetY))

            let ambientBokeh = CIFilter.bokehBlur()
            ambientBokeh.inputImage = bgCropped.clampedToExtent()
            ambientBokeh.radius = 36
            ambientBokeh.ringAmount = 0.25
            ambientBokeh.softness = 2.0
            var bgFinal = (ambientBokeh.outputImage ?? bgCropped).cropped(to: targetRect)

            let dim = CIFilter.colorControls()
            dim.inputImage = bgFinal
            dim.brightness = -0.14
            dim.saturation = 1.15
            bgFinal = (dim.outputImage ?? bgFinal).cropped(to: targetRect)

            // Foreground: Aspect-fit centered cleanly
            let fgScale = min(targetW / extent.width, targetH / extent.height)
            let fgW = (extent.width * fgScale).rounded()
            let fgH = (extent.height * fgScale).rounded()
            let fg = resizeLanczos(normalized, to: CGSize(width: fgW, height: fgH))
                .transformed(by: CGAffineTransform(translationX: (targetW - fgW) * 0.5, y: (targetH - fgH) * 0.5))

            return fg.composited(over: bgFinal).cropped(to: targetRect)
        }
    }

    // MARK: - Render to CGImage

    public func renderToCGImage(_ ciImage: CIImage, colorSpace: CGColorSpace) -> CGImage? {
        let extent = ciImage.extent.integral
        guard extent.width > 0, extent.height > 0 else { return nil }
        return ciContext.createCGImage(ciImage, from: extent, format: .RGBA16, colorSpace: colorSpace)
    }
}
