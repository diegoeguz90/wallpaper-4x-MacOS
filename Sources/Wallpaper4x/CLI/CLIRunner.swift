import Foundation
import CoreImage
import CoreML
import AppKit

public enum CLIRunner {
    public static func run(arguments: [String]) async -> Int32 {
        if arguments.contains("--help") || arguments.contains("-h") {
            printUsage()
            return 0
        }

        guard let inputPath = value(for: "--input", in: arguments) ?? value(for: "-i", in: arguments) else {
            fputs("Error: --input <path> is required in --cli mode.\n", stderr)
            printUsage()
            return 1
        }

        let inputURL = URL(fileURLWithPath: inputPath)
        guard let nsImg = NSImage(contentsOf: inputURL),
              let srcCG = nsImg.cgImage(forProposedRect: nil, context: nil, hints: nil) else {
            fputs("Error: Could not load image at \(inputPath)\n", stderr)
            return 1
        }

        let outputPath = value(for: "--output", in: arguments) ?? value(for: "-o", in: arguments)
        let scaleVal = Int(value(for: "--scale", in: arguments) ?? "4") ?? 4
        let scaleFactor = UpscaleFactor(rawValue: scaleVal) ?? .x4

        let engineArg = (value(for: "--engine", in: arguments) ?? "auto").lowercased()
        let modelArg = value(for: "--model", in: arguments)

        var filters = FilterSettings()
        if let d = value(for: "--denoise", in: arguments)?.lowercased() {
            switch d {
            case "off", "none": filters.denoise = .none
            case "low": filters.denoise = .low
            case "medium", "med": filters.denoise = .medium
            case "high": filters.denoise = .high
            default: break
            }
        }
        if let s = value(for: "--sharpness", in: arguments), let f = Float(s) {
            filters.sharpness = f
        }
        if let c = value(for: "--clarity", in: arguments), let f = Float(c) {
            filters.clarity = f
        }
        if let b = value(for: "--bokeh", in: arguments)?.lowercased() {
            switch b {
            case "off": filters.bokehMode = .off
            case "ai", "aisubject": filters.bokehMode = .aiSubject
            case "radial": filters.bokehMode = .radial
            case "tilt", "tiltshift": filters.bokehMode = .tiltShift
            default: break
            }
        }
        if let br = value(for: "--bokeh-radius", in: arguments), let f = Float(br) {
            filters.bokehRadius = f
        }

        let fitArg = (value(for: "--fit", in: arguments) ?? "original").lowercased()
        let fitMode: WallpaperFitMode
        switch fitArg {
        case "fill", "crop": fitMode = .fillCrop
        case "ambient", "bokehpad", "pad": fitMode = .bokehAmbientPad
        case "contain", "fit": fitMode = .fitContain
        default: fitMode = .originalScaled
        }

        let target: DisplayTarget
        if let wStr = value(for: "--width", in: arguments),
           let hStr = value(for: "--height", in: arguments),
           let w = Int(wStr), let h = Int(hStr) {
            target = DisplayTarget(id: "cli-custom", name: "CLI Custom", width: w, height: h, isConnectedScreen: false)
        } else {
            target = await MainActor.run {
                DisplayTarget.detectTargets().first ?? DisplayTarget(id: "4k", name: "4K", width: 3840, height: 2160, isConnectedScreen: false)
            }
        }

        let formatArg = (value(for: "--format", in: arguments) ?? "png").lowercased()
        let exportFormat: ExportFormat
        switch formatArg {
        case "tiff": exportFormat = .tiff
        case "heic": exportFormat = .heic
        case "jpg", "jpeg": exportFormat = .jpeg
        default: exportFormat = .png
        }

        // Resolve engine & CoreML model
        let (engineMode, mlModel): (UpscaleEngineMode, MLModel?) = await MainActor.run {
            let mgr = CoreMLModelManager.shared
            if let m = modelArg {
                mgr.activeModelID = m
            }
            if engineArg == "metal" {
                return (.metalGPU, nil)
            }
            if mgr.installedModelIDs.contains(mgr.activeModelID) {
                return (.aiCoreML, try? loadSyncFallback(mgr: mgr))
            }
            if engineArg == "ai" {
                return (.aiCoreML, nil)
            }
            return (.metalGPU, nil)
        }

        // Load async if needed
        var resolvedModel = mlModel
        var resolvedEngine = engineMode
        if engineArg != "metal" {
            let loaded = try? await CoreMLModelManager.shared.loadActiveMLModel()
            if let loaded {
                resolvedModel = loaded
                resolvedEngine = .aiCoreML
            } else if engineArg == "ai" {
                fputs("Error: Requested AI engine, but no CoreML model is installed.\n", stderr)
                return 2
            }
        }

        let processor = WallpaperProcessor()
        do {
            let result = try await processor.process(
                sourceCGImage: srcCG,
                scaleFactor: scaleFactor,
                engineMode: resolvedEngine,
                mlModel: resolvedModel,
                filters: filters,
                displayTarget: target,
                fitMode: fitMode,
                colorSpaceOption: .displayP3
            )

            if let outPath = outputPath {
                let outURL = URL(fileURLWithPath: outPath)
                try WallpaperProcessor.exportImage(result.cgImage, to: outURL, format: exportFormat)
                print("OK output=\(outURL.path) size=\(result.width)x\(result.height) engine=\"\(result.engineUsed)\" time=\(String(format: "%.2fs", result.elapsedSeconds))")
            }

            if arguments.contains("--set-wallpaper") {
                let wallURL = try await MainActor.run {
                    try WallpaperProcessor.setAsDesktopWallpaper(result.cgImage)
                }
                print("OK wallpaper=\(wallURL.path)")
            }

            if outputPath == nil && !arguments.contains("--set-wallpaper") {
                fputs("Warning: Neither --output nor --set-wallpaper specified; image processed in memory.\n", stderr)
            }
            return 0
        } catch {
            fputs("Error: \(error.localizedDescription)\n", stderr)
            return 1
        }
    }

    @MainActor
    private static func loadSyncFallback(mgr: CoreMLModelManager) throws -> MLModel? {
        if let compiled = mgr.compiledModelURL(for: mgr.activeModelID) {
            let cfg = MLModelConfiguration()
            cfg.computeUnits = .all
            return try MLModel(contentsOf: compiled, configuration: cfg)
        }
        return nil
    }

    private static func value(for flag: String, in args: [String]) -> String? {
        guard let idx = args.firstIndex(of: flag), idx + 1 < args.count else { return nil }
        return args[idx + 1]
    }

    private static func printUsage() {
        print("""
        Wallpaper4x CLI (Agent-Friendly Apple Silicon Upscaler)
        Usage:
          Wallpaper4x --cli --input <file> [--output <file>] [options]

        Options:
          --scale <1|2|3|4>                 Upscale multiplier (default: 4)
          --engine <auto|ai|metal>          Upscale engine (default: auto)
          --model <id>                      CoreML model ID (e.g. realesrgan-x4v3, esrgan-manga-jpeglq)
          --denoise <off|low|medium|high>   Metal despeckle + bilateral denoise (default: low)
          --sharpness <0.0-1.5>             Metal CAS sharpness (default: 0.55)
          --clarity <0.0-1.0>               Detail clarity unsharp mask (default: 0.20)
          --bokeh <off|ai|radial|tilt>      Bokeh mode (default: off)
          --bokeh-radius <2-45>             Bokeh blur radius (default: 18)
          --fit <original|fill|ambient|contain>  Wallpaper fit mode (default: original)
          --width <px> --height <px>        Custom target resolution
          --format <png|tiff|heic|jpg>      Export format (default: png)
          --set-wallpaper                   Apply result directly as macOS desktop wallpaper
        """)
    }
}
