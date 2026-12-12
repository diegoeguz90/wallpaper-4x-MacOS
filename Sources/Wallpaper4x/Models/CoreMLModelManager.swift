import Foundation
import CoreML

public struct AIModelDescriptor: Identifiable, Hashable, Sendable {
    public let id: String
    public let displayName: String
    public let subtitle: String
    public let filename: String
    public let downloadURL: URL
    public let scaleFactor: Int
    public let approxSizeMB: Int
    public let bestFor: String

    public static let catalog: [AIModelDescriptor] = [
        AIModelDescriptor(
            id: "realesrgan-x4v3",
            displayName: "RealESRGAN x4v3",
            subtitle: "Fast general-purpose 4x super-resolution",
            filename: "RealESRGAN-x4v3.mlpackage.zip",
            downloadURL: URL(string: "https://huggingface.co/VincentGOURBIN/RealESRGAN-CoreML/resolve/main/RealESRGAN-x4v3.mlpackage.zip")!,
            scaleFactor: 4,
            approxSizeMB: 10,
            bestFor: "Photos, landscapes, fast 4K/5K upscaling"
        ),
        AIModelDescriptor(
            id: "realesrgan-x4v3-denoise",
            displayName: "RealESRGAN x4v3 Denoise",
            subtitle: "4x super-resolution with noise reduction",
            filename: "RealESRGAN-x4v3-denoise.mlpackage.zip",
            downloadURL: URL(string: "https://huggingface.co/VincentGOURBIN/RealESRGAN-CoreML/resolve/main/RealESRGAN-x4v3-denoise.mlpackage.zip")!,
            scaleFactor: 4,
            approxSizeMB: 10,
            bestFor: "Compressed JPEGs, noisy wallpapers"
        ),
        AIModelDescriptor(
            id: "realesrgan-x4plus",
            displayName: "RealESRGAN x4plus",
            subtitle: "RRDBNet 23-block high-fidelity 4x upscaler",
            filename: "RealESRGAN-x4plus.mlpackage.zip",
            downloadURL: URL(string: "https://huggingface.co/VincentGOURBIN/RealESRGAN-CoreML/resolve/main/RealESRGAN-x4plus.mlpackage.zip")!,
            scaleFactor: 4,
            approxSizeMB: 31,
            bestFor: "Maximum detail & texture fidelity"
        ),
        AIModelDescriptor(
            id: "realesrgan-ultrasharp",
            displayName: "RealESRGAN UltraSharp",
            subtitle: "Crisp architectural & digital art 4x",
            filename: "RealESRGAN-UltraSharp.mlpackage.zip",
            downloadURL: URL(string: "https://huggingface.co/VincentGOURBIN/RealESRGAN-CoreML/resolve/main/RealESRGAN-UltraSharp.mlpackage.zip")!,
            scaleFactor: 4,
            approxSizeMB: 31,
            bestFor: "3D renders, digital art, anime, sharp wallpapers"
        )
    ]
}

@MainActor
public final class CoreMLModelManager: ObservableObject {
    public static let shared = CoreMLModelManager()

    @Published public var installedModelIDs: Set<String> = []
    @Published public var customModelURL: URL?
    @Published public var activeModelID: String = "realesrgan-x4v3"
    @Published public var isLamaInstalled: Bool = false
    @Published public var customInpaintModelURL: URL?
    @Published public var downloadProgress: [String: Double] = [:]
    @Published public var statusMessage: String = ""

    public static let lamaModelID = "lama-inpaint"

    public let modelsDirectory: URL

    private init() {
        let appSupport = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask).first!
        self.modelsDirectory = appSupport.appendingPathComponent("Wallpaper4x/Models", isDirectory: true)
        try? FileManager.default.createDirectory(at: modelsDirectory, withIntermediateDirectories: true)
        refreshInstalledModels()
    }

    public func refreshInstalledModels() {
        var found: Set<String> = []
        for item in AIModelDescriptor.catalog {
            if compiledModelURL(for: item.id) != nil || mlpackageURL(for: item.id) != nil {
                found.insert(item.id)
            }
        }
        installedModelIDs = found
        if !found.contains(activeModelID), let first = found.first {
            activeModelID = first
        }
        isLamaInstalled = (compiledModelURL(for: Self.lamaModelID) != nil || mlpackageURL(for: Self.lamaModelID) != nil || customInpaintModelURL != nil)
    }

    public func mlpackageURL(for modelID: String) -> URL? {
        let dir = modelsDirectory.appendingPathComponent(modelID, isDirectory: true)
        guard let contents = try? FileManager.default.contentsOfDirectory(at: dir, includingPropertiesForKeys: nil) else {
            return nil
        }
        return contents.first(where: { $0.pathExtension == "mlpackage" || $0.pathExtension == "mlmodel" })
    }

    public func compiledModelURL(for modelID: String) -> URL? {
        let dir = modelsDirectory.appendingPathComponent(modelID, isDirectory: true)
        guard let contents = try? FileManager.default.contentsOfDirectory(at: dir, includingPropertiesForKeys: nil) else {
            return nil
        }
        return contents.first(where: { $0.pathExtension == "mlmodelc" })
    }

    public func loadActiveMLModel() async throws -> MLModel? {
        if activeModelID == "custom", let customURL = customModelURL {
            return try await compileAndLoad(at: customURL, cacheDir: modelsDirectory.appendingPathComponent("custom", isDirectory: true))
        }

        if let compiled = compiledModelURL(for: activeModelID) {
            return try await Task.detached(priority: .userInitiated) {
                let config = MLModelConfiguration()
                config.computeUnits = .all // Apple Neural Engine + GPU + CPU
                return try MLModel(contentsOf: compiled, configuration: config)
            }.value
        }

        if let pkg = mlpackageURL(for: activeModelID) {
            let dir = modelsDirectory.appendingPathComponent(activeModelID, isDirectory: true)
            return try await compileAndLoad(at: pkg, cacheDir: dir)
        }

        return nil
    }

    private func compileAndLoad(at sourceURL: URL, cacheDir: URL) async throws -> MLModel {
        try await Task.detached(priority: .userInitiated) {
            try FileManager.default.createDirectory(at: cacheDir, withIntermediateDirectories: true)
            let compiledDest = cacheDir.appendingPathComponent(sourceURL.deletingPathExtension().lastPathComponent + ".mlmodelc")
            if !FileManager.default.fileExists(atPath: compiledDest.path) {
                let tempCompiled = try await MLModel.compileModel(at: sourceURL)
                try? FileManager.default.removeItem(at: compiledDest)
                try FileManager.default.moveItem(at: tempCompiled, to: compiledDest)
            }
            let config = MLModelConfiguration()
            config.computeUnits = .all
            return try MLModel(contentsOf: compiledDest, configuration: config)
        }.value
    }

    public func downloadModel(_ descriptor: AIModelDescriptor) async throws {
        downloadProgress[descriptor.id] = 0.05
        statusMessage = "Downloading \(descriptor.displayName)..."

        let (tempZipURL, response) = try await URLSession.shared.download(from: descriptor.downloadURL)
        if let http = response as? HTTPURLResponse, !(200...299).contains(http.statusCode) {
            downloadProgress[descriptor.id] = nil
            throw NSError(domain: "Wallpaper4x", code: http.statusCode, userInfo: [
                NSLocalizedDescriptionKey: "Download failed with HTTP \(http.statusCode)"
            ])
        }

        downloadProgress[descriptor.id] = 0.65
        statusMessage = "Extracting & compiling for Apple Neural Engine..."

        let targetDir = modelsDirectory.appendingPathComponent(descriptor.id, isDirectory: true)
        try? FileManager.default.removeItem(at: targetDir)
        try FileManager.default.createDirectory(at: targetDir, withIntermediateDirectories: true)

        // Use macOS built-in ditto to unzip .mlpackage cleanly
        let process = Process()
        process.executableURL = URL(fileURLWithPath: "/usr/bin/ditto")
        process.arguments = ["-xk", tempZipURL.path, targetDir.path]
        try process.run()
        process.waitUntilExit()
        try? FileManager.default.removeItem(at: tempZipURL)

        guard process.terminationStatus == 0 else {
            downloadProgress[descriptor.id] = nil
            throw NSError(domain: "Wallpaper4x", code: Int(process.terminationStatus), userInfo: [
                NSLocalizedDescriptionKey: "Failed to unzip model archive."
            ])
        }

        downloadProgress[descriptor.id] = 0.85

        // Pre-compile for ANE so first inference is instant
        if let pkg = mlpackageURL(for: descriptor.id) {
            _ = try await compileAndLoad(at: pkg, cacheDir: targetDir)
        }

        downloadProgress[descriptor.id] = nil
        refreshInstalledModels()
        activeModelID = descriptor.id
        statusMessage = "\(descriptor.displayName) ready on Neural Engine."
        NotificationManager.shared.notify(
            title: "AI Model Ready",
            message: "\(descriptor.displayName) compiled for Apple Neural Engine.",
            kind: .success
        )
    }

    public func importCustomModel(url: URL) async throws {
        let dir = modelsDirectory.appendingPathComponent("custom", isDirectory: true)
        try? FileManager.default.removeItem(at: dir)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let dest = dir.appendingPathComponent(url.lastPathComponent)
        try FileManager.default.copyItem(at: url, to: dest)
        customModelURL = dest
        activeModelID = "custom"
        _ = try await compileAndLoad(at: dest, cacheDir: dir)
        statusMessage = "Custom CoreML model ready."
        NotificationManager.shared.notify(
            title: "Custom Model Ready",
            message: "\(url.lastPathComponent) compiled for Apple Neural Engine.",
            kind: .success
        )
    }

    public func deleteModel(_ modelID: String) {
        let dir = modelsDirectory.appendingPathComponent(modelID, isDirectory: true)
        try? FileManager.default.removeItem(at: dir)
        refreshInstalledModels()
    }

    // MARK: - LaMa CoreML Inpainting Model

    public func loadLamaInpaintModel() async throws -> MLModel? {
        if let customURL = customInpaintModelURL {
            return try await compileAndLoad(at: customURL, cacheDir: modelsDirectory.appendingPathComponent("custom-inpaint", isDirectory: true))
        }
        if let compiled = compiledModelURL(for: Self.lamaModelID) {
            return try await Task.detached(priority: .userInitiated) {
                let config = MLModelConfiguration()
                config.computeUnits = .all
                return try MLModel(contentsOf: compiled, configuration: config)
            }.value
        }
        if let pkg = mlpackageURL(for: Self.lamaModelID) {
            let dir = modelsDirectory.appendingPathComponent(Self.lamaModelID, isDirectory: true)
            return try await compileAndLoad(at: pkg, cacheDir: dir)
        }
        return nil
    }

    public func downloadLamaInpaintModel() async throws {
        let modelID = Self.lamaModelID
        downloadProgress[modelID] = 0.05
        statusMessage = "Downloading LaMa CoreML (187 MB)…"

        let base = "https://huggingface.co/mlboydaisuke/LaMa-CoreML/resolve/main/LaMa.mlpackage"
        let files: [(remote: String, local: String, progressAfter: Double)] = [
            ("\(base)/Manifest.json", "Manifest.json", 0.10),
            ("\(base)/Data/com.apple.CoreML/model.mlmodel", "Data/com.apple.CoreML/model.mlmodel", 0.20),
            ("\(base)/Data/com.apple.CoreML/weights/weight.bin", "Data/com.apple.CoreML/weights/weight.bin", 0.85)
        ]

        let targetDir = modelsDirectory.appendingPathComponent(modelID, isDirectory: true)
        let pkgDir = targetDir.appendingPathComponent("LaMa.mlpackage", isDirectory: true)
        try? FileManager.default.removeItem(at: targetDir)

        do {
            for item in files {
                guard let url = URL(string: item.remote) else { continue }
                let (tmpURL, response) = try await URLSession.shared.download(from: url)
                if let http = response as? HTTPURLResponse, !(200...299).contains(http.statusCode) {
                    throw NSError(domain: "Wallpaper4x", code: http.statusCode, userInfo: [
                        NSLocalizedDescriptionKey: "Failed to download LaMa file (\(item.local)): HTTP \(http.statusCode)"
                    ])
                }
                let destURL = pkgDir.appendingPathComponent(item.local)
                try FileManager.default.createDirectory(at: destURL.deletingLastPathComponent(), withIntermediateDirectories: true)
                try FileManager.default.moveItem(at: tmpURL, to: destURL)
                downloadProgress[modelID] = item.progressAfter
            }

            statusMessage = "Compiling LaMa for Apple Neural Engine…"
            _ = try await compileAndLoad(at: pkgDir, cacheDir: targetDir)
            downloadProgress[modelID] = nil
            refreshInstalledModels()
            statusMessage = "LaMa Inpainting ready on Neural Engine."
            NotificationManager.shared.notify(
                title: "LaMa Inpainting Ready",
                message: "LaMa CoreML model compiled for Apple Neural Engine.",
                kind: .success
            )
        } catch {
            downloadProgress[modelID] = nil
            try? FileManager.default.removeItem(at: targetDir)
            NotificationManager.shared.notify(
                title: "Model Download Failed",
                message: error.localizedDescription,
                kind: .error
            )
            throw error
        }
    }

    public func importCustomInpaintModel(url: URL) async throws {
        let dir = modelsDirectory.appendingPathComponent("custom-inpaint", isDirectory: true)
        try? FileManager.default.removeItem(at: dir)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let dest = dir.appendingPathComponent(url.lastPathComponent)
        try FileManager.default.copyItem(at: url, to: dest)
        customInpaintModelURL = dest
        _ = try await compileAndLoad(at: dest, cacheDir: dir)
        refreshInstalledModels()
        statusMessage = "Custom CoreML Inpainting model ready."
        NotificationManager.shared.notify(
            title: "Custom Inpaint Model Ready",
            message: "\(url.lastPathComponent) compiled for Apple Neural Engine.",
            kind: .success
        )
    }

    public func deleteLamaInpaintModel() {
        customInpaintModelURL = nil
        deleteModel(Self.lamaModelID)
        deleteModel("custom-inpaint")
    }
}
