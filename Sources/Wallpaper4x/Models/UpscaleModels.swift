import Foundation
import AppKit
import Metal

// MARK: - Upscale Configuration

public enum UpscaleFactor: Int, CaseIterable, Identifiable, Sendable {
    case x1 = 1
    case x2 = 2
    case x3 = 3
    case x4 = 4

    public var id: Int { rawValue }
    public var label: String { "\(rawValue)x" }
}

public enum UpscaleEngineMode: String, CaseIterable, Identifiable, Sendable {
    case aiCoreML = "AI Neural Engine (CoreML)"
    case metalGPU = "Metal GPU Fast (CAS + Lanczos)"

    public var id: String { rawValue }

    public var shortName: String {
        switch self {
        case .aiCoreML: return "AI CoreML (ANE + GPU)"
        case .metalGPU: return "Metal GPU (Zero-Dep)"
        }
    }
}

public enum DenoiseLevel: Int, CaseIterable, Identifiable, Sendable {
    case none = 0
    case low = 1
    case medium = 2
    case high = 3

    public var id: Int { rawValue }
    public var label: String {
        switch self {
        case .none: return "Off"
        case .low: return "Low"
        case .medium: return "Medium"
        case .high: return "High"
        }
    }

    public var strength: Float {
        switch self {
        case .none: return 0.0
        case .low: return 0.028
        case .medium: return 0.052
        case .high: return 0.085
        }
    }
}

// MARK: - Bokeh & Filter Settings

public enum BokehMode: String, CaseIterable, Identifiable, Sendable {
    case off = "Off"
    case aiSubject = "AI Subject Bokeh"
    case radial = "Radial Focus"
    case tiltShift = "Tilt-Shift"

    public var id: String { rawValue }
}

public struct FilterSettings: Equatable, Sendable {
    public var denoise: DenoiseLevel = .low
    public var sharpness: Float = 0.55          // 0.0 ... 1.5 (Metal CAS)
    public var clarity: Float = 0.20            // 0.0 ... 1.0 (Edge Unsharp Clarity)
    public var vibrance: Float = 0.10           // -0.5 ... 0.8
    public var contrast: Float = 1.02           // 0.8 ... 1.3
    public var warmth: Float = 0.0              // -1.0 ... 1.0
    public var vignette: Float = 0.0            // 0.0 ... 1.0
    public var antiBandingGrain: Float = 0.0    // 0.0 ... 0.15

    // Bokeh parameters
    public var bokehMode: BokehMode = .off
    public var bokehRadius: Float = 18.0        // 2 ... 45
    public var bokehRingAmount: Float = 0.18    // 0 ... 1.0
    public var bokehSoftness: Float = 1.0       // 0 ... 5.0
    public var focusPointX: Float = 0.5         // Normalized 0...1
    public var focusPointY: Float = 0.5         // Normalized 0...1
    public var focusRadius: Float = 0.28        // Normalized 0.05...0.75

    public init() {}
}

// MARK: - Wallpaper Target & Fitting

public enum WallpaperFitMode: String, CaseIterable, Identifiable, Sendable {
    case originalScaled = "Original Aspect (Raw Scale)"
    case fillCrop = "Fill Screen (Smart Crop)"
    case bokehAmbientPad = "Bokeh Ambient Pad (No Crop)"
    case fitContain = "Fit Inside (Letterbox)"

    public var id: String { rawValue }
}

public struct DisplayTarget: Identifiable, Hashable, Sendable {
    public let id: String
    public let name: String
    public let width: Int
    public let height: Int
    public let isConnectedScreen: Bool

    public var resolutionLabel: String { "\(width) × \(height)" }

    @MainActor
    public static func detectTargets() -> [DisplayTarget] {
        var targets: [DisplayTarget] = []

        for (index, screen) in NSScreen.screens.enumerated() {
            let scale = screen.backingScaleFactor
            let pixelW = Int((screen.frame.width * scale).rounded())
            let pixelH = Int((screen.frame.height * scale).rounded())
            let screenName = screen.localizedName
            targets.append(
                DisplayTarget(
                    id: "screen-\(index)-\(pixelW)x\(pixelH)",
                    name: "\(screenName) (This Mac)",
                    width: pixelW,
                    height: pixelH,
                    isConnectedScreen: true
                )
            )
        }

        let presets: [DisplayTarget] = [
            DisplayTarget(id: "preset-4k", name: "4K UHD (16:9)", width: 3840, height: 2160, isConnectedScreen: false),
            DisplayTarget(id: "preset-5k", name: "5K Studio Display (16:9)", width: 5120, height: 2880, isConnectedScreen: false),
            DisplayTarget(id: "preset-uw", name: "Ultrawide QHD (21:9)", width: 3440, height: 1440, isConnectedScreen: false),
            DisplayTarget(id: "preset-6k", name: "6K Pro Display XDR", width: 6016, height: 3384, isConnectedScreen: false)
        ]

        for preset in presets where !targets.contains(where: { $0.width == preset.width && $0.height == preset.height }) {
            targets.append(preset)
        }

        return targets
    }
}

public enum ExportFormat: String, CaseIterable, Identifiable, Sendable {
    case png = "PNG (Lossless)"
    case tiff = "TIFF (Lossless 16-bit)"
    case heic = "HEIC (High Quality)"
    case jpeg = "JPEG (Max Quality 98%)"

    public var id: String { rawValue }

    public var fileExtension: String {
        switch self {
        case .png: return "png"
        case .tiff: return "tiff"
        case .heic: return "heic"
        case .jpeg: return "jpg"
        }
    }
}

public enum ColorSpaceOption: String, CaseIterable, Identifiable, Sendable {
    case displayP3 = "Display P3 (Wide Gamut)"
    case sRGB = "sRGB (Standard)"

    public var id: String { rawValue }

    public var cgColorSpace: CGColorSpace {
        switch self {
        case .displayP3:
            return CGColorSpace(name: CGColorSpace.displayP3) ?? CGColorSpaceCreateDeviceRGB()
        case .sRGB:
            return CGColorSpace(name: CGColorSpace.sRGB) ?? CGColorSpaceCreateDeviceRGB()
        }
    }
}

// MARK: - Hardware Telemetry

public struct HardwareCapabilities: Sendable {
    public let gpuName: String
    public let hasUnifiedMemory: Bool
    public let recommendedMaxWorkingSetMB: Int
    public let neuralEngineAvailable: Bool

    public static func current() -> HardwareCapabilities {
        if let device = MTLCreateSystemDefaultDevice() {
            let memMB = Int(device.recommendedMaxWorkingSetSize / (1024 * 1024))
            return HardwareCapabilities(
                gpuName: device.name,
                hasUnifiedMemory: device.hasUnifiedMemory,
                recommendedMaxWorkingSetMB: memMB,
                neuralEngineAvailable: true
            )
        }
        return HardwareCapabilities(
            gpuName: "CPU Fallback",
            hasUnifiedMemory: false,
            recommendedMaxWorkingSetMB: 2048,
            neuralEngineAvailable: false
        )
    }
}
