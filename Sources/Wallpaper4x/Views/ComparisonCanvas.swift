import SwiftUI
import UniformTypeIdentifiers

public struct ComparisonCanvas: View {
    let originalImage: NSImage?
    let adaptedOriginalImage: NSImage?
    let processedImage: NSImage?
    let isLivePreview: Bool
    let isProcessing: Bool
    let progress: Double
    let statusText: String
    let bokehMode: BokehMode
    @Binding var focusPointX: Float
    @Binding var focusPointY: Float
    let isEraserActive: Bool
    let eraserBrushRadius: Float
    @Binding var eraserStrokes: [EraserStroke]
    let autoMaskPreview: NSImage?
    let isVisionSelectMode: Bool
    let onVisionSelectTap: ((CGPoint) -> Void)?
    let onDropURL: (URL) -> Void
    let onOpenPicker: () -> Void

    @State private var splitRatio: CGFloat = 0.5
    @State private var zoomScale: CGFloat = 1.0
    @State private var panOffset: CGSize = .zero
    @State private var lastPanOffset: CGSize = .zero
    @State private var isDropTargeted = false
    @State private var activeStrokePoints: [CGPoint] = []

    public var body: some View {
        ZStack {
            Color(nsColor: .windowBackgroundColor)

            if let original = originalImage {
                GeometryReader { geo in
                    let canvasSize = geo.size
                    let beforeImage = adaptedOriginalImage ?? original
                    let displayImage = isEraserActive ? original : (processedImage ?? beforeImage)
                    let fitRect = imageFitRect(for: original.size, in: canvasSize)

                    ZStack {
                        // Checkerboard / dark studio backdrop
                        Color(white: 0.08)

                        // After (Processed) Layer — or Working Source when Eraser is active
                        Image(nsImage: displayImage)
                            .resizable()
                            .aspectRatio(contentMode: .fit)
                            .frame(width: canvasSize.width, height: canvasSize.height)
                            .scaleEffect(zoomScale)
                            .offset(panOffset)

                        // Before (Original) Layer clipped to splitRatio
                        if !isEraserActive, processedImage != nil {
                            Image(nsImage: beforeImage)
                                .resizable()
                                .aspectRatio(contentMode: .fit)
                                .frame(width: canvasSize.width, height: canvasSize.height)
                                .scaleEffect(zoomScale)
                                .offset(panOffset)
                                .mask(
                                    HStack(spacing: 0) {
                                        Rectangle()
                                            .frame(width: max(0, canvasSize.width * splitRatio))
                                        Spacer(minLength: 0)
                                    }
                                )

                            // Split Divider Line + Handle
                            let dividerX = canvasSize.width * splitRatio
                            ZStack {
                                Rectangle()
                                    .fill(Color.white.opacity(0.9))
                                    .frame(width: 2, height: canvasSize.height)
                                    .shadow(color: .black.opacity(0.5), radius: 3)

                                Circle()
                                    .fill(Color.accentColor)
                                    .frame(width: 28, height: 28)
                                    .overlay(
                                        Image(systemName: "arrow.left.and.right")
                                            .font(.system(size: 11, weight: .bold))
                                            .foregroundColor(.white)
                                    )
                                    .shadow(color: .black.opacity(0.45), radius: 4)
                            }
                            .position(x: dividerX, y: canvasSize.height / 2)
                            .gesture(
                                DragGesture(minimumDistance: 0)
                                    .onChanged { value in
                                        splitRatio = min(max(value.location.x / max(1, canvasSize.width), 0.02), 0.98)
                                    }
                            )
                        }

                        // Smart Eraser Mask Overlay (Auto-Mask + Brush Strokes)
                        if isEraserActive {
                            ZStack {
                                if let autoMask = autoMaskPreview {
                                    Image(nsImage: autoMask)
                                        .resizable()
                                        .frame(width: fitRect.width, height: fitRect.height)
                                        .colorMultiply(.red)
                                        .opacity(0.45)
                                }

                                Canvas { ctx, size in
                                    let minDim = min(size.width, size.height)
                                    for stroke in eraserStrokes {
                                        drawStroke(stroke.points, radius: CGFloat(stroke.normalizedRadius) * minDim, in: &ctx, size: size)
                                    }
                                    if !activeStrokePoints.isEmpty {
                                        drawStroke(activeStrokePoints, radius: CGFloat(eraserBrushRadius) * minDim, in: &ctx, size: size)
                                    }
                                }
                                .frame(width: fitRect.width, height: fitRect.height)
                            }
                            .scaleEffect(zoomScale)
                            .offset(panOffset)
                            .allowsHitTesting(false)
                        }

                        // Radial / Tilt-Shift Focus Target Overlay
                        if !isEraserActive, bokehMode == .radial || bokehMode == .tiltShift {
                            Circle()
                                .strokeBorder(Color.yellow.opacity(0.9), style: StrokeStyle(lineWidth: 2, dash: [4, 3]))
                                .background(Circle().fill(Color.yellow.opacity(0.15)))
                                .frame(width: 28, height: 28)
                                .position(
                                    x: canvasSize.width * CGFloat(focusPointX),
                                    y: canvasSize.height * CGFloat(focusPointY)
                                )
                                .allowsHitTesting(false)
                        }
                    }
                    .contentShape(Rectangle())
                    .gesture(
                        DragGesture(minimumDistance: isEraserActive ? 0 : 4)
                            .onChanged { value in
                                if isEraserActive && !isVisionSelectMode {
                                    if let pt = normalizedImagePoint(from: value.location, fitRect: fitRect, canvasSize: canvasSize) {
                                        activeStrokePoints.append(pt)
                                    }
                                } else if zoomScale > 1.01 {
                                    panOffset = CGSize(
                                        width: lastPanOffset.width + value.translation.width,
                                        height: lastPanOffset.height + value.translation.height
                                    )
                                }
                            }
                            .onEnded { _ in
                                if isEraserActive && !isVisionSelectMode {
                                    if !activeStrokePoints.isEmpty {
                                        eraserStrokes.append(EraserStroke(points: activeStrokePoints, normalizedRadius: eraserBrushRadius))
                                        activeStrokePoints = []
                                    }
                                } else {
                                    lastPanOffset = panOffset
                                }
                            }
                    )
                    .onTapGesture { location in
                        if isEraserActive && isVisionSelectMode {
                            if let pt = normalizedImagePoint(from: location, fitRect: fitRect, canvasSize: canvasSize) {
                                onVisionSelectTap?(pt)
                            }
                        } else if !isEraserActive, bokehMode == .radial || bokehMode == .tiltShift {
                            focusPointX = Float(min(max(location.x / max(1, canvasSize.width), 0.05), 0.95))
                            focusPointY = Float(min(max(location.y / max(1, canvasSize.height), 0.05), 0.95))
                        }
                    }
                    .overlay(alignment: .topLeading) {
                        if processedImage != nil {
                            badge("ORIGINAL \(Int(original.size.width))×\(Int(original.size.height))")
                                .padding(12)
                        }
                    }
                    .overlay(alignment: .topTrailing) {
                        if let proc = processedImage {
                            badge(
                                isLivePreview ? "LIVE PREVIEW" : "ENHANCED \(Int(proc.size.width))×\(Int(proc.size.height))",
                                accent: !isLivePreview
                            )
                            .padding(12)
                        }
                    }
                    .overlay(alignment: .bottom) {
                        zoomBar
                            .padding(.bottom, 12)
                    }
                }
            } else {
                emptyDropZone
            }

            if isProcessing {
                processingOverlay
            }
        }
        .onDrop(of: [.fileURL], isTargeted: $isDropTargeted) { providers in
            guard let provider = providers.first else { return false }
            _ = provider.loadObject(ofClass: URL.self) { url, _ in
                if let url {
                    DispatchQueue.main.async {
                        onDropURL(url)
                    }
                }
            }
            return true
        }
        .overlay {
            if isDropTargeted {
                RoundedRectangle(cornerRadius: 14)
                    .strokeBorder(Color.accentColor, style: StrokeStyle(lineWidth: 3, dash: [8, 6]))
                    .background(Color.accentColor.opacity(0.08))
                    .padding(8)
            }
        }
    }

    private var emptyDropZone: some View {
        VStack(spacing: 16) {
            Image(systemName: "photo.badge.plus")
                .font(.system(size: 52, weight: .light))
                .foregroundStyle(.secondary)

            Text("Drop an image to upscale up to 4x")
                .font(.title2.weight(.semibold))

            Text("PNG, JPEG, HEIC, WebP, TIFF • Powered by Apple M4 Neural Engine & Metal")
                .font(.subheadline)
                .foregroundStyle(.secondary)

            Button(action: onOpenPicker) {
                Label("Choose Image…", systemImage: "folder")
                    .padding(.horizontal, 14)
                    .padding(.vertical, 6)
            }
            .buttonStyle(.borderedProminent)
            .controlSize(.large)
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
    }

    private var zoomBar: some View {
        HStack(spacing: 10) {
            Button("Fit") {
                withAnimation(.easeOut(duration: 0.15)) {
                    zoomScale = 1.0
                    panOffset = .zero
                    lastPanOffset = .zero
                }
            }
            .buttonStyle(.borderless)

            Divider().frame(height: 14)

            ForEach([1.5, 2.0, 4.0], id: \.self) { factor in
                Button("\(String(format: "%.1f", factor))x") {
                    withAnimation(.easeOut(duration: 0.15)) {
                        zoomScale = CGFloat(factor)
                    }
                }
                .buttonStyle(.borderless)
                .foregroundColor(abs(zoomScale - CGFloat(factor)) < 0.05 ? .accentColor : .primary)
            }

            if isEraserActive {
                Divider().frame(height: 14)
                Text(isVisionSelectMode ? "Click object to auto-select" : "Paint over area to erase")
                    .font(.caption)
                    .foregroundStyle(.red)
            } else if bokehMode == .radial || bokehMode == .tiltShift {
                Divider().frame(height: 14)
                Text("Click image to move Bokeh focus")
                    .font(.caption)
                    .foregroundStyle(.yellow)
            }
        }
        .font(.caption.weight(.medium))
        .padding(.horizontal, 14)
        .padding(.vertical, 7)
        .background(.ultraThinMaterial, in: Capsule())
        .shadow(color: .black.opacity(0.25), radius: 6)
    }

    private var processingOverlay: some View {
        VStack(spacing: 12) {
            ProgressView(value: progress)
                .progressViewStyle(.linear)
                .frame(width: 240)
            Text(statusText)
                .font(.callout.weight(.medium))
            Text("\(Int(progress * 100))%")
                .font(.caption.monospacedDigit())
                .foregroundStyle(.secondary)
        }
        .padding(22)
        .background(.ultraThickMaterial, in: RoundedRectangle(cornerRadius: 14))
        .shadow(color: .black.opacity(0.35), radius: 14)
    }

    private func badge(_ text: String, accent: Bool = false) -> some View {
        Text(text)
            .font(.caption.weight(.semibold).monospacedDigit())
            .padding(.horizontal, 10)
            .padding(.vertical, 5)
            .background(accent ? Color.accentColor.opacity(0.85) : Color.black.opacity(0.65), in: Capsule())
            .foregroundColor(.white)
    }

    private func imageFitRect(for imageSize: CGSize, in canvasSize: CGSize) -> CGRect {
        guard imageSize.width > 0, imageSize.height > 0, canvasSize.width > 0, canvasSize.height > 0 else {
            return CGRect(origin: .zero, size: canvasSize)
        }
        let imgAspect = imageSize.width / imageSize.height
        let canvasAspect = canvasSize.width / canvasSize.height
        let fitW: CGFloat
        let fitH: CGFloat
        if imgAspect > canvasAspect {
            fitW = canvasSize.width
            fitH = canvasSize.width / imgAspect
        } else {
            fitH = canvasSize.height
            fitW = canvasSize.height * imgAspect
        }
        return CGRect(
            x: (canvasSize.width - fitW) / 2,
            y: (canvasSize.height - fitH) / 2,
            width: fitW,
            height: fitH
        )
    }

    private func normalizedImagePoint(from location: CGPoint, fitRect: CGRect, canvasSize: CGSize) -> CGPoint? {
        guard fitRect.width > 0, fitRect.height > 0 else { return nil }
        let ux = (location.x - panOffset.width - canvasSize.width / 2) / zoomScale + canvasSize.width / 2
        let uy = (location.y - panOffset.height - canvasSize.height / 2) / zoomScale + canvasSize.height / 2
        let nx = (ux - fitRect.origin.x) / fitRect.width
        let ny = (uy - fitRect.origin.y) / fitRect.height
        guard nx >= -0.02, nx <= 1.02, ny >= -0.02, ny <= 1.02 else { return nil }
        return CGPoint(x: min(max(nx, 0), 1), y: min(max(ny, 0), 1))
    }

    private func drawStroke(_ points: [CGPoint], radius: CGFloat, in ctx: inout GraphicsContext, size: CGSize) {
        guard !points.isEmpty else { return }
        let diameter = max(3.0, radius * 2.0)
        let color = Color.red.opacity(0.45)

        if points.count == 1 {
            let p = CGPoint(x: points[0].x * size.width, y: points[0].y * size.height)
            let rect = CGRect(x: p.x - diameter / 2, y: p.y - diameter / 2, width: diameter, height: diameter)
            ctx.fill(Path(ellipseIn: rect), with: .color(color))
        } else {
            var path = Path()
            for (i, pt) in points.enumerated() {
                let p = CGPoint(x: pt.x * size.width, y: pt.y * size.height)
                if i == 0 {
                    path.move(to: p)
                } else {
                    path.addLine(to: p)
                }
            }
            ctx.stroke(
                path,
                with: .color(color),
                style: StrokeStyle(lineWidth: diameter, lineCap: .round, lineJoin: .round)
            )
        }
    }
}
