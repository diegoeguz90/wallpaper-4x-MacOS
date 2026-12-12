import SwiftUI
import AppKit
import CoreImage
import CoreML
import UniformTypeIdentifiers

public struct ContentView: View {
    @StateObject private var modelManager = CoreMLModelManager.shared
    @StateObject private var notificationManager = NotificationManager.shared

    @State private var sourceURL: URL?
    @State private var rawOriginalCGImage: CGImage?
    @State private var originalNSImage: NSImage?
    @State private var adaptedOriginalNSImage: NSImage?
    @State private var sourceCGImage: CGImage?
    @State private var processedNSImage: NSImage?
    @State private var processedCGImage: CGImage?

    @State private var isEraserActive = false
    @State private var eraserEngineMode: EraserEngineMode = .metalGPU
    @State private var isVisionSelectMode = false
    @State private var eraserBrushRadius: Float = 0.03
    @State private var eraserStrokes: [EraserStroke] = []
    @State private var autoMaskCGImage: CGImage?
    @State private var autoMaskPreviewNSImage: NSImage?
    @State private var eraserUndoStack: [CGImage] = []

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
    @State private var showNotificationsPopover = false
    @State private var isShowingLivePreview = false
    @State private var currentTask: Task<Void, Never>?
    @State private var previewTask: Task<Void, Never>?
    @State private var adaptOriginalTask: Task<Void, Never>?

    private let hardware = HardwareCapabilities.current()
    private let processor = WallpaperProcessor()

    public init() {}

    public var body: some View {
        HStack(spacing: 0) {
            // Main Interactive Canvas
            ComparisonCanvas(
                originalImage: originalNSImage,
                adaptedOriginalImage: adaptedOriginalNSImage,
                processedImage: processedNSImage,
                isLivePreview: isShowingLivePreview,
                isProcessing: isProcessing,
                progress: progress,
                statusText: statusText,
                bokehMode: filters.bokehMode,
                focusPointX: $filters.focusPointX,
                focusPointY: $filters.focusPointY,
                isEraserActive: isEraserActive,
                eraserBrushRadius: eraserBrushRadius,
                eraserStrokes: $eraserStrokes,
                autoMaskPreview: autoMaskPreviewNSImage,
                isVisionSelectMode: isVisionSelectMode,
                onVisionSelectTap: { pt in selectSubjectWithVision(at: pt) },
                onDropURL: loadImage(from:),
                onOpenPicker: openImagePicker
            )
            .frame(minWidth: 580, maxWidth: .infinity, maxHeight: .infinity)
            .overlay(alignment: .top) {
                if let toast = notificationManager.currentToast {
                    ToastBannerView(item: toast) {
                        notificationManager.dismissToast()
                    }
                    .padding(.top, 14)
                    .padding(.horizontal, 16)
                }
            }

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

                Button(action: { showNotificationsPopover.toggle() }) {
                    Label(
                        "Notifications",
                        systemImage: notificationManager.isSystemNotificationsEnabled
                            ? (notificationManager.recentNotifications.isEmpty ? "bell" : "bell.badge")
                            : "bell.slash"
                    )
                }
                .help("Notification settings & recent activity")
                .popover(isPresented: $showNotificationsPopover, arrowEdge: .top) {
                    notificationsPopover
                }
            }
        }
        .onAppear {
            if !modelManager.installedModelIDs.isEmpty {
                engineMode = .aiCoreML
            }
            if modelManager.isLamaInstalled {
                eraserEngineMode = .aiCoreML
            }
        }
        .onChange(of: filters) { _, _ in
            scheduleLivePreview()
        }
        .onChange(of: fitMode) { _, _ in
            updateAdaptedOriginal()
            scheduleLivePreview()
        }
        .onChange(of: selectedTarget) { _, _ in
            updateAdaptedOriginal()
            scheduleLivePreview()
        }
        .onChange(of: colorSpaceOption) { _, _ in
            updateAdaptedOriginal()
            scheduleLivePreview()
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

                // 2. Smart Eraser (Metal GPU Inpainting + Vision)
                GroupBox {
                    VStack(alignment: .leading, spacing: 10) {
                        Toggle("Eraser Mode", isOn: $isEraserActive)
                            .toggleStyle(.switch)
                            .disabled(sourceCGImage == nil || isProcessing)

                        if isEraserActive {
                            Picker("Engine", selection: $eraserEngineMode) {
                                ForEach(EraserEngineMode.allCases) { mode in
                                    Text(mode.rawValue).tag(mode)
                                }
                            }
                            .pickerStyle(.menu)

                            if eraserEngineMode == .aiCoreML && !modelManager.isLamaInstalled {
                                if let p = modelManager.downloadProgress[CoreMLModelManager.lamaModelID] {
                                    VStack(alignment: .leading, spacing: 4) {
                                        ProgressView(value: p)
                                        Text(modelManager.statusMessage)
                                            .font(.caption2)
                                            .foregroundStyle(.secondary)
                                    }
                                } else {
                                    Button("Download LaMa CoreML (187 MB)") {
                                        Task {
                                            do {
                                                try await modelManager.downloadLamaInpaintModel()
                                            } catch {
                                                errorMessage = error.localizedDescription
                                            }
                                        }
                                    }
                                    .buttonStyle(.borderedProminent)
                                    .controlSize(.small)
                                }
                            }

                            Picker("Selection", selection: $isVisionSelectMode) {
                                Text("Brush").tag(false)
                                Text("1-Click Object (Vision)").tag(true)
                            }
                            .pickerStyle(.segmented)

                            if !isVisionSelectMode {
                                sliderRow("Brush Size", value: $eraserBrushRadius, range: 0.006...0.08, format: "%.3f")
                            } else {
                                Text("Click an object on the image to auto-select it.")
                                    .font(.caption2)
                                    .foregroundStyle(.secondary)
                            }

                            HStack(spacing: 8) {
                                Button(action: applySmartEraser) {
                                    Label("Erase & Fill", systemImage: "eraser.fill")
                                }
                                .buttonStyle(.borderedProminent)
                                .controlSize(.small)
                                .disabled((eraserStrokes.isEmpty && autoMaskCGImage == nil) || isProcessing)

                                Button("Clear") {
                                    eraserStrokes = []
                                    autoMaskCGImage = nil
                                    autoMaskPreviewNSImage = nil
                                }
                                .controlSize(.small)
                                .disabled(eraserStrokes.isEmpty && autoMaskCGImage == nil)
                            }
                        }

                        if !eraserUndoStack.isEmpty {
                            HStack(spacing: 8) {
                                Button("Undo Erase") {
                                    undoLastErase()
                                }
                                .controlSize(.small)

                                Button("Reset Original") {
                                    resetToRawOriginal()
                                }
                                .controlSize(.small)
                                .buttonStyle(.borderless)
                            }
                        }
                    }
                    .padding(4)
                } label: {
                    Label("Smart Eraser (Metal)", systemImage: "eraser")
                        .font(.headline)
                }

                // 3. Bokeh & Depth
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
        rawOriginalCGImage = cgImg
        originalNSImage = nsImg
        sourceCGImage = cgImg
        processedNSImage = nil
        processedCGImage = nil
        lastStatsText = nil
        eraserUndoStack = []
        eraserStrokes = []
        autoMaskCGImage = nil
        autoMaskPreviewNSImage = nil
        isEraserActive = false
        updateAdaptedOriginal()
        runPipeline()
    }

    // MARK: - Smart Eraser Actions

    private func selectSubjectWithVision(at normalizedPoint: CGPoint) {
        guard let srcCG = sourceCGImage, !isProcessing else { return }
        isProcessing = true
        progress = 0.2
        statusText = "Detecting object with Apple Vision…"

        Task.detached(priority: .userInitiated) {
            let maskCG = MetalInpainter.detectSubjectMask(in: srcCG, at: normalizedPoint)
            await MainActor.run {
                self.isProcessing = false
                if let maskCG {
                    self.autoMaskCGImage = maskCG
                    self.autoMaskPreviewNSImage = NSImage(
                        cgImage: maskCG,
                        size: NSSize(width: maskCG.width, height: maskCG.height)
                    )
                    self.statusText = "Object selected"
                } else {
                    self.errorMessage = "No distinct foreground object detected at that point. Try painting with the Brush."
                }
            }
        }
    }

    private func applySmartEraser() {
        guard let srcCG = sourceCGImage else { return }
        let strokes = eraserStrokes
        let visionMask = autoMaskCGImage
        guard !strokes.isEmpty || visionMask != nil else { return }

        let chosenEngine = eraserEngineMode
        let capturedManager = modelManager

        isProcessing = true
        progress = 0.05
        statusText = chosenEngine == .aiCoreML
            ? "Preparing LaMa CoreML on Neural Engine…"
            : "Removing selection on Metal GPU…"

        Task.detached(priority: .userInitiated) {
            do {
                let combinedMask = MetalInpainter.combineMask(
                    strokes: strokes,
                    visionMask: visionMask,
                    width: srcCG.width,
                    height: srcCG.height
                )
                guard let maskCG = combinedMask else {
                    throw MetalEngineError.textureCreationFailed
                }

                let start = CFAbsoluteTimeGetCurrent()
                let inpaintedCG: CGImage

                if chosenEngine == .aiCoreML {
                    guard let lamaModel = try await capturedManager.loadLamaInpaintModel() else {
                        throw NSError(domain: "Wallpaper4x", code: -10, userInfo: [
                            NSLocalizedDescriptionKey: "LaMa CoreML model is not installed yet. Click 'Download LaMa CoreML (187 MB)' in the Smart Eraser panel."
                        ])
                    }
                    let coreMLInpainter = CoreMLInpainter()
                    inpaintedCG = try coreMLInpainter.inpaint(
                        sourceCGImage: srcCG,
                        maskCGImage: maskCG,
                        model: lamaModel
                    ) { p, msg in
                        Task { @MainActor in
                            self.progress = p
                            self.statusText = msg
                        }
                    }
                } else {
                    guard let inpainter = MetalInpainter.shared else {
                        throw MetalEngineError.metalUnavailable
                    }
                    inpaintedCG = try inpainter.inpaint(
                        sourceCGImage: srcCG,
                        maskCGImage: maskCG
                    ) { p, msg in
                        Task { @MainActor in
                            self.progress = p
                            self.statusText = msg
                        }
                    }
                }

                let elapsed = CFAbsoluteTimeGetCurrent() - start
                let nsOut = NSImage(cgImage: inpaintedCG, size: NSSize(width: inpaintedCG.width, height: inpaintedCG.height))

                await MainActor.run {
                    self.eraserUndoStack.append(srcCG)
                    self.sourceCGImage = inpaintedCG
                    self.originalNSImage = nsOut
                    self.processedCGImage = nil
                    self.processedNSImage = nil
                    self.updateAdaptedOriginal()
                    self.eraserStrokes = []
                    self.autoMaskCGImage = nil
                    self.autoMaskPreviewNSImage = nil
                    self.lastStatsText = String(format: "Erased (%@) in %.2fs", chosenEngine == .aiCoreML ? "LaMa ANE" : "Metal", elapsed)
                    self.isProcessing = false
                    self.notificationManager.notify(
                        title: "Smart Eraser Complete",
                        message: String(format: "Removed selection using %@ in %.2fs", chosenEngine == .aiCoreML ? "LaMa ANE" : "Metal GPU", elapsed),
                        kind: .success
                    )
                }
            } catch {
                await MainActor.run {
                    self.isProcessing = false
                    self.errorMessage = error.localizedDescription
                    self.notificationManager.notify(
                        title: "Smart Eraser Failed",
                        message: error.localizedDescription,
                        kind: .error
                    )
                }
            }
        }
    }

    private func undoLastErase() {
        guard let prev = eraserUndoStack.popLast() else { return }
        sourceCGImage = prev
        originalNSImage = NSImage(cgImage: prev, size: NSSize(width: prev.width, height: prev.height))
        processedCGImage = nil
        processedNSImage = nil
        eraserStrokes = []
        autoMaskCGImage = nil
        autoMaskPreviewNSImage = nil
        updateAdaptedOriginal()
    }

    private func resetToRawOriginal() {
        guard let raw = rawOriginalCGImage else { return }
        eraserUndoStack = []
        sourceCGImage = raw
        originalNSImage = NSImage(cgImage: raw, size: NSSize(width: raw.width, height: raw.height))
        processedCGImage = nil
        processedNSImage = nil
        eraserStrokes = []
        autoMaskCGImage = nil
        autoMaskPreviewNSImage = nil
        updateAdaptedOriginal()
    }

    private func updateAdaptedOriginal() {
        guard let srcCG = sourceCGImage else {
            adaptedOriginalNSImage = nil
            return
        }
        adaptOriginalTask?.cancel()

        if fitMode == .originalScaled {
            adaptedOriginalNSImage = originalNSImage
            return
        }

        let capturedTarget = selectedTarget
        let capturedFit = fitMode
        let capturedCS = colorSpaceOption
        let capturedProcessor = processor

        adaptOriginalTask = Task.detached(priority: .userInitiated) {
            guard let adaptedCG = capturedProcessor.renderAdaptedOriginal(
                sourceCGImage: srcCG,
                displayTarget: capturedTarget,
                fitMode: capturedFit,
                colorSpaceOption: capturedCS
            ) else { return }

            guard !Task.isCancelled else { return }
            let adaptedNS = NSImage(
                cgImage: adaptedCG,
                size: NSSize(width: adaptedCG.width, height: adaptedCG.height)
            )
            await MainActor.run {
                self.adaptedOriginalNSImage = adaptedNS
            }
        }
    }

    private func scheduleLivePreview() {
        guard let srcCG = sourceCGImage, !isProcessing, !isEraserActive else { return }
        previewTask?.cancel()

        let capturedFilters = filters
        let capturedTarget = selectedTarget
        let capturedFit = fitMode
        let capturedCS = colorSpaceOption
        let capturedProcessor = processor

        previewTask = Task.detached(priority: .userInitiated) {
            try? await Task.sleep(nanoseconds: 90_000_000) // 90ms debounce
            guard !Task.isCancelled else { return }

            guard let previewCG = capturedProcessor.renderLivePreview(
                sourceCGImage: srcCG,
                filters: capturedFilters,
                displayTarget: capturedTarget,
                fitMode: capturedFit,
                colorSpaceOption: capturedCS
            ) else { return }

            guard !Task.isCancelled else { return }
            let previewNS = NSImage(
                cgImage: previewCG,
                size: NSSize(width: previewCG.width, height: previewCG.height)
            )
            await MainActor.run {
                guard !self.isProcessing else { return }
                self.processedNSImage = previewNS
                self.processedCGImage = nil
                self.isShowingLivePreview = true
            }
        }
    }

    private func runPipeline() {
        guard let srcCG = sourceCGImage else { return }
        previewTask?.cancel()
        currentTask?.cancel()
        isShowingLivePreview = false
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
                    self.isShowingLivePreview = false
                    self.lastStatsText = String(format: "%dx%d in %.2fs", result.width, result.height, result.elapsedSeconds)
                    self.isProcessing = false
                    self.notificationManager.notify(
                        title: "Enhancement Complete",
                        message: String(format: "%d×%d ready in %.2fs", result.width, result.height, result.elapsedSeconds),
                        kind: .success
                    )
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
                    self.notificationManager.notify(
                        title: "Enhancement Failed",
                        message: error.localizedDescription,
                        kind: .error
                    )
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
            notificationManager.notify(
                title: "Desktop Wallpaper Updated",
                message: "Applied to \(selectedTarget.isConnectedScreen ? selectedTarget.name : "Main Display")",
                kind: .success
            )
        } catch {
            errorMessage = error.localizedDescription
            notificationManager.notify(
                title: "Wallpaper Failed",
                message: error.localizedDescription,
                kind: .error
            )
        }
    }

    private var notificationsPopover: some View {
        VStack(alignment: .leading, spacing: 12) {
            HStack {
                Label("Notifications", systemImage: "bell.badge")
                    .font(.headline)
                Spacer()
                Button("Test") {
                    notificationManager.sendTestNotification()
                }
                .buttonStyle(.bordered)
                .controlSize(.mini)
                if !notificationManager.recentNotifications.isEmpty {
                    Button("Clear") {
                        notificationManager.clearHistory()
                    }
                    .buttonStyle(.borderless)
                    .font(.caption)
                }
            }

            Toggle("macOS System Notifications", isOn: $notificationManager.isSystemNotificationsEnabled)
                .toggleStyle(.switch)
                .font(.subheadline)

            if notificationManager.isBundledApp && notificationManager.authorizationStatus == .denied {
                HStack(spacing: 6) {
                    Text("Notifications are disabled in System Settings.")
                        .font(.caption)
                        .foregroundStyle(.orange)
                    Spacer()
                    Button("Open Settings") {
                        notificationManager.openSystemNotificationSettings()
                    }
                    .buttonStyle(.bordered)
                    .controlSize(.mini)
                }
            }

            Divider()

            if notificationManager.recentNotifications.isEmpty {
                Text("No recent notifications.")
                    .font(.caption)
                    .foregroundStyle(.secondary)
                    .frame(maxWidth: .infinity, alignment: .center)
                    .padding(.vertical, 16)
            } else {
                ScrollView {
                    VStack(alignment: .leading, spacing: 8) {
                        ForEach(notificationManager.recentNotifications) { item in
                            HStack(alignment: .top, spacing: 8) {
                                Image(systemName: item.kind.systemImage)
                                    .foregroundStyle(item.kind.accentColor)
                                    .font(.caption)
                                    .padding(.top, 2)
                                VStack(alignment: .leading, spacing: 2) {
                                    Text(item.title)
                                        .font(.caption.weight(.semibold))
                                    Text(item.message)
                                        .font(.caption2)
                                        .foregroundStyle(.secondary)
                                        .lineLimit(2)
                                }
                                Spacer()
                                Text(item.timestamp, style: .time)
                                    .font(.caption2.monospacedDigit())
                                    .foregroundStyle(.tertiary)
                            }
                            .padding(.vertical, 2)
                        }
                    }
                }
                .frame(maxHeight: 220)
            }
        }
        .padding(14)
        .frame(width: 320)
    }
}
