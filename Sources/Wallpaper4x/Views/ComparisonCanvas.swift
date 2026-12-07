import SwiftUI
import UniformTypeIdentifiers

public struct ComparisonCanvas: View {
    let originalImage: NSImage?
    let processedImage: NSImage?
    let isProcessing: Bool
    let progress: Double
    let statusText: String
    let bokehMode: BokehMode
    @Binding var focusPointX: Float
    @Binding var focusPointY: Float
    let onDropURL: (URL) -> Void
    let onOpenPicker: () -> Void

    @State private var splitRatio: CGFloat = 0.5
    @State private var zoomScale: CGFloat = 1.0
    @State private var panOffset: CGSize = .zero
    @State private var lastPanOffset: CGSize = .zero
    @State private var isDropTargeted = false

    public var body: some View {
        ZStack {
            Color(nsColor: .windowBackgroundColor)

            if let original = originalImage {
                GeometryReader { geo in
                    let canvasSize = geo.size
                    let displayImage = processedImage ?? original

                    ZStack {
                        // Checkerboard / dark studio backdrop
                        Color(white: 0.08)

                        // After (Processed) Layer
                        Image(nsImage: displayImage)
                            .resizable()
                            .aspectRatio(contentMode: .fit)
                            .frame(width: canvasSize.width, height: canvasSize.height)
                            .scaleEffect(zoomScale)
                            .offset(panOffset)

                        // Before (Original) Layer clipped to splitRatio
                        if processedImage != nil {
                            Image(nsImage: original)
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

                        // Radial / Tilt-Shift Focus Target Overlay
                        if bokehMode == .radial || bokehMode == .tiltShift {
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
                        DragGesture()
                            .onChanged { value in
                                if zoomScale > 1.01 {
                                    panOffset = CGSize(
                                        width: lastPanOffset.width + value.translation.width,
                                        height: lastPanOffset.height + value.translation.height
                                    )
                                }
                            }
                            .onEnded { _ in
                                lastPanOffset = panOffset
                            }
                    )
                    .onTapGesture { location in
                        if bokehMode == .radial || bokehMode == .tiltShift {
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
                            badge("ENHANCED \(Int(proc.size.width))×\(Int(proc.size.height))", accent: true)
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

            if bokehMode == .radial || bokehMode == .tiltShift {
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
}
