import SwiftUI
import AppKit
import CoreImage
import CoreML
import UniformTypeIdentifiers

public struct ContentView: View {
    @StateObject private var modelManager = CoreMLModelManager.shared

    @State private var sourceURL: URL?
    @State private var originalNSImage: NSImage?
    @State private var sourceCGImage: CGImage?
    @State private var processedNSImage: NSImage?
    @State private var processedCGImage: CGImage?

    @State private var scaleFactor: UpscaleFactor = .x4
    @State private var engineMode: UpscaleEngineMode = .metalGPU
    @State private var filters = FilterSettings()
    @State private var displayTargets: [DisplayTarget] = DisplayTarget.detectTargets()
    @State private var selectedTarget: DisplayTarget = DisplayTarget.detectTargets().first
        ?? DisplayTarget(id: "default", name: "4K UHD", width: 3840, height: 2160, isConnectedScreen: false)
    @State private var fitMode: WallpaperFitMode = .fillCrop
    @State private var colorSpaceOption: ColorSpaceOption = .displayP3

    @State private var isProcessing = false
    @State private var progress: Double = 0.0
    @State private var statusText: String = "Ready"
    @State private var lastStatsText: String?
    @State private var errorMessage: String?

    @State private var showModelSheet = false
    @State private var showExportSheet = false
    @State private var currentTask: Task<Void, Never>?

    private let hardware = HardwareCapabilities.current()
    private let processor = WallpaperProcessor()

    public init() {}

    public var body: some View {
        HStack(spacing: 0) {
            // Main Interactive Canvas
            ComparisonCanvas(
                originalImage: originalNSImage,
                processedImage: processedNSImage,
                isProcessing: isProcessing,
                progress: progress,
                statusText: statusText,
                bokehMode: filters.bokehMode,
                focusPointX: $filters.focusPointX,
                focusPointY: $filters.focusPointY,
                onDropURL: loadImage(from:),
                onOpenPicker: openImagePicker
            )
            .frame(minWidth: 580, maxWidth: .infinity, maxHeight: .infinity)

            Divider()

            // Right Studio Inspector
            inspectorSidebar
                .frame(width: 330)
                .background(Color(nsColor: .controlBackgroundColor))
        }
        .toolbar {
            ToolbarItemGroup(placement: .navigation) {
                Button(action: openImagePicker) {
                    Label("Open", systemImage: "photo.on.rectangle")
                }
                .help("Open an image (⌘O)")
                .keyboardShortcut("o", modifiers: .command)

                Button(action: { showModelSheet = true }) {
                    Label("AI Models", systemImage: "cpu")
                }
                .help("Manage Real-ESRGAN / Waifu2x CoreML models")
            }

            ToolbarItem(placement: .principal) {
                HStack(spacing: 8) {
                    Image(systemName: "bolt.fill")
                        .foregroundColor(.yellow)
                        .font(.caption)
                    Text("\(hardware.gpuName) • Unified Memory")
                        .font(.caption.weight(.medium))
                    if let stats = lastStatsText {
                        Text("• \(stats)")
                            .font(.caption.monospacedDigit())
                            .foregroundStyle(.secondary)
                    }
                }
                .padding(.horizontal, 10)
                .padding(.vertical, 4)
                .background(Color.primary.opacity(0.06), in: Capsule())
            }

            ToolbarItemGroup(placement: .primaryAction) {
                if isProcessing {
                    Button("Cancel") {
                        currentTask?.cancel()
                    }
                } else {
                    Button(action: runPipeline) {
                        Label("Enhance", systemImage: "wand.and.stars")
                    }
                    .buttonStyle(.borderedProminent)
                    .disabled(sourceCGImage == nil)
                    .keyboardShortcut("r", modifiers: .command)
                }

                Button(action: applyAsWallpaper) {
                    Label("Set Wallpaper", systemImage: "desktopcomputer")
                }
                .disabled(processedCGImage == nil || isProcessing)

                Button(action: { showExportSheet = true }) {
                    Label("Export", systemImage: "square.and.arrow.up")
                }
                .disabled(processedCGImage == nil || isProcessing)
            }
        }
        .onAppear {
            if !modelManager.installedModelIDs.isEmpty {
                engineMode = .aiCoreML
            }
        }
        .sheet(isPresented: $showModelSheet) {
            ModelManagerSheet(manager: modelManager)
        }
        .sheet(isPresented: $showExportSheet) {
            if let cg = processedCGImage {
                ExportSheet(
                    processedCGImage: cg,
                    displayTarget: selectedTarget,
                    colorSpaceOption: $colorSpaceOption
                )
            }
        }
        .alert("Processing Notice", isPresented: Binding(
            get: { errorMessage != nil },
            set: { if !$0 { errorMessage = nil } }
        )) {
            Button("OK", role: .cancel) {}
            if errorMessage?.contains("CoreML") == true {
                Button("Open AI Models") { showModelSheet = true }
            }
        } message: {
            Text(errorMessage ?? "")
        }
    }

    // MARK: - Inspector Sidebar

    private var inspectorSidebar: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 18) {
                // 1. Upscale Engine
                GroupBox {
                    VStack(alignment: .leading, spacing: 10) {
                        Picker("Engine", selection: $engineMode) {
                            ForEach(UpscaleEngineMode.allCases) { mode in
                                Text(mode.shortName).tag(mode)
                            }
                        }
                        .pickerStyle(.menu)

                        if engineMode == .aiCoreML {
                            Picker("Model", selection: $modelManager.activeModelID) {
                                ForEach(AIModelDescriptor.catalog) { m in
                                    let installed = modelManager.installedModelIDs.contains(m.id)
                                    Text(installed ? "✓ \(m.displayName) (\(m.scaleFactor)x)" : "↓ \(m.displayName) (\(m.scaleFactor)x, \(m.approxSizeMB)MB)")
                                        .tag(m.id)
                                }
                                if modelManager.customModelURL != nil {
                                    Text("✓ Custom Model").tag("custom")
                                }
                            }
                            .pickerStyle(.menu)

                            if let selectedDesc = AIModelDescriptor.catalog.first(where: { $0.id == modelManager.activeModelID }),
                               !modelManager.installedModelIDs.contains(selectedDesc.id) {
                                if let p = modelManager.downloadProgress[selectedDesc.id] {
                                    ProgressView(value: p)
                                } else {
                                    Button("Download \(selectedDesc.displayName) (\(selectedDesc.approxSizeMB) MB)") {
                                        Task {
                                            do {
                                                try await modelManager.downloadModel(selectedDesc)
                                            } catch {
                                                errorMessage = error.localizedDescription
                                            }
                                        }
                                    }
                                    .buttonStyle(.borderedProminent)
                                    .controlSize(.small)
                                }
                            }

                            HStack {
                                Spacer()
                                Button("Manage / Download Models…") { showModelSheet = true }
                                    .controlSize(.small)
                                    .buttonStyle(.borderless)
                            }
                        }

                        VStack(alignment: .leading, spacing: 4) {
                            Text("Resolution Scale")
                                .font(.caption)
                                .foregroundStyle(.secondary)
                            Picker("Scale", selection: $scaleFactor) {
                                ForEach(UpscaleFactor.allCases) { factor in
                                    Text(factor.label).tag(factor)
                                }
                            }
                            .pickerStyle(.segmented)
                        }

                        if let src = sourceCGImage {
                            Text("Source: \(src.width)×\(src.height) → Raw \(src.width * scaleFactor.rawValue)×\(src.height * scaleFactor.rawValue)")
                                .font(.caption2.monospacedDigit())
                                .foregroundStyle(.secondary)
                        }
                    }
                    .padding(4)
                } label: {
                    Label("Super-Resolution", systemImage: "arrow.up.left.and.arrow.down.right")
                        .font(.headline)
                }

                // 2. Bokeh & Depth
                GroupBox {
                    VStack(alignment: .leading, spacing: 10) {
                        Picker("Bokeh Mode", selection: $filters.bokehMode) {
                            ForEach(BokehMode.allCases) { mode in
                                Text(mode.rawValue).tag(mode)
                            }
                        }
                        .pickerStyle(.menu)

                        if filters.bokehMode != .off {
                            sliderRow("Bokeh Radius", value: $filters.bokehRadius, range: 2...45, format: "%.0f px")
                            sliderRow("Ring Highlight", value: $filters.bokehRingAmount, range: 0...1.0, format: "%.2f")
                            sliderRow("Softness", value: $filters.bokehSoftness, range: 0.2...4.0, format: "%.1f")

                            if filters.bokehMode == .radial || filters.bokehMode == .tiltShift {
                                sliderRow("Focus Zone", value: $filters.focusRadius, range: 0.08...0.75, format: "%.2f")
                            }
                        }
                    }
                    .padding(4)
                } label: {
                    Label("Bokeh & Depth", systemImage: "camera.aperture")
                        .font(.headline)
                }

                // 3. Waifu2x Denoise & Tone
                GroupBox {
                    VStack(alignment: .leading, spacing: 10) {
                        Picker("Denoise (Metal)", selection: $filters.denoise) {
                            ForEach(DenoiseLevel.allCases) { lvl in
                                Text(lvl.label).tag(lvl)
                            }
                        }
                        .pickerStyle(.segmented)

                        sliderRow("CAS Sharpness", value: $filters.sharpness, range: 0...1.5, format: "%.2f")
                        sliderRow("Detail Clarity", value: $filters.clarity, range: 0...1.0, format: "%.2f")
                        sliderRow("Vibrance", value: $filters.vibrance, range: -0.5...0.8, format: "%.2f")
                        sliderRow("Contrast", value: $filters.contrast, range: 0.85...1.25, format: "%.2f")
                        sliderRow("Warmth", value: $filters.warmth, range: -1.0...1.0, format: "%.2f")
                        sliderRow("Vignette", value: $filters.vignette, range: 0...1.0, format: "%.2f")
                        sliderRow("Anti-Banding Grain", value: $filters.antiBandingGrain, range: 0...0.2, format: "%.2f")

                        HStack {
                            Spacer()
                            Button("Reset Filters") {
                                filters = FilterSettings()
                            }
                            .controlSize(.small)
                            .buttonStyle(.borderless)
                        }
                    }
                    .padding(4)
                } label: {
                    Label("Denoise & Tone", systemImage: "slider.horizontal.3")
                        .font(.headline)
                }

                // 4. Wallpaper Adaptation
                GroupBox {
                    VStack(alignment: .leading, spacing: 10) {
                        Picker("Display", selection: $selectedTarget) {
                            ForEach(displayTargets) { target in
                                Text("\(target.name) (\(target.resolutionLabel))").tag(target)
                            }
                        }
                        .pickerStyle(.menu)

                        Picker("Fit Mode", selection: $fitMode) {
                            ForEach(WallpaperFitMode.allCases) { mode in
                                Text(mode.rawValue).tag(mode)
                            }
                        }
                        .pickerStyle(.menu)

                        Picker("Color Space", selection: $colorSpaceOption) {
                            ForEach(ColorSpaceOption.allCases) { cs in
                                Text(cs.rawValue).tag(cs)
                            }
                        }
                        .pickerStyle(.menu)
                    }
                    .padding(4)
                } label: {
                    Label("Wallpaper Target", systemImage: "display")
                        .font(.headline)
                }

                // Bottom Action CTA
                Button(action: runPipeline) {
                    HStack {
                        Spacer()
                        Label(isProcessing ? "Processing…" : "Enhance Wallpaper", systemImage: "sparkles")
                            .font(.headline)
                        Spacer()
                    }
                    .padding(.vertical, 6)
                }
                .buttonStyle(.borderedProminent)
                .controlSize(.large)
                .disabled(sourceCGImage == nil || isProcessing)
            }
            .padding(14)
        }
    }

    private func sliderRow(
        _ title: String,
        value: Binding<Float>,
        range: ClosedRange<Float>,
        format: String
    ) -> some View {
        VStack(alignment: .leading, spacing: 2) {
            HStack {
                Text(title)
                    .font(.caption)
                Spacer()
                Text(String(format: format, value.wrappedValue))
                    .font(.caption.monospacedDigit())
                    .foregroundStyle(.secondary)
            }
            Slider(value: value, in: range)
                .controlSize(.small)
        }
    }

    // MARK: - Actions

    private func openImagePicker() {
        let panel = NSOpenPanel()
        panel.allowedContentTypes = [.image, .png, .jpeg, .heic, .tiff, .webP]
        panel.allowsMultipleSelection = false
        if panel.runModal() == .OK, let url = panel.url {
            loadImage(from: url)
        }
    }

    private func loadImage(from url: URL) {
        guard let nsImg = NSImage(contentsOf: url),
              let cgImg = nsImg.cgImage(forProposedRect: nil, context: nil, hints: nil) else {
            errorMessage = "Could not load image at \(url.lastPathComponent)."
            return
        }
        sourceURL = url
        originalNSImage = nsImg
        sourceCGImage = cgImg
        processedNSImage = nil
        processedCGImage = nil
        lastStatsText = nil
        runPipeline()
    }

    private func runPipeline() {
        guard let srcCG = sourceCGImage else { return }
        currentTask?.cancel()
        isProcessing = true
        progress = 0.05
        statusText = "Starting pipeline on \(hardware.gpuName)..."

        let capturedScale = scaleFactor
        let capturedEngine = engineMode
        let capturedFilters = filters
        let capturedTarget = selectedTarget
        let capturedFit = fitMode
        let capturedCS = colorSpaceOption

        let capturedManager = modelManager
        let capturedProcessor = processor

        currentTask = Task.detached(priority: .userInitiated) {
            do {
                let mlModel: MLModel?
                if capturedEngine == .aiCoreML {
                    await MainActor.run {
                        self.statusText = "Preparing AI Neural Engine model..."
                    }
                    mlModel = try await capturedManager.loadActiveMLModel()
                } else {
                    mlModel = nil
                }

                let result = try await capturedProcessor.process(
                    sourceCGImage: srcCG,
                    scaleFactor: capturedScale,
                    engineMode: capturedEngine,
                    mlModel: mlModel,
                    filters: capturedFilters,
                    displayTarget: capturedTarget,
                    fitMode: capturedFit,
                    colorSpaceOption: capturedCS
                ) { p, msg in
                    Task { @MainActor in
                        self.progress = p
                        self.statusText = msg
                    }
                }

                let nsOut = NSImage(cgImage: result.cgImage, size: NSSize(width: result.width, height: result.height))
                await MainActor.run {
                    self.processedCGImage = result.cgImage
                    self.processedNSImage = nsOut
                    self.lastStatsText = String(format: "%dx%d in %.2fs", result.width, result.height, result.elapsedSeconds)
                    self.isProcessing = false
                }
            } catch is CancellationError {
                await MainActor.run {
                    self.isProcessing = false
                    self.statusText = "Cancelled"
                }
            } catch {
                await MainActor.run {
                    self.isProcessing = false
                    self.errorMessage = error.localizedDescription
                }
            }
        }
    }

    private func applyAsWallpaper() {
        guard let cg = processedCGImage else { return }
        do {
            let url = try WallpaperProcessor.setAsDesktopWallpaper(
                cg,
                targetScreenName: selectedTarget.isConnectedScreen ? selectedTarget.name : nil
            )
            lastStatsText = "Wallpaper applied (\(url.lastPathComponent))"
        } catch {
            errorMessage = error.localizedDescription
        }
    }
}
