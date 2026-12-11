import SwiftUI
import AppKit
import UniformTypeIdentifiers

public struct ModelManagerSheet: View {
    @ObservedObject var manager: CoreMLModelManager
    @Environment(\.dismiss) private var dismiss
    @State private var errorText: String?

    public var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            HStack {
                VStack(alignment: .leading, spacing: 4) {
                    Text("AI Super-Resolution Models (CoreML)")
                        .font(.title3.weight(.semibold))
                    Text("Compiled natively for Apple Neural Engine & Metal GPU (Float16)")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
                Spacer()
                Button("Import Local .mlpackage…") {
                    importLocalModel()
                }
                Button("Done") { dismiss() }
                    .keyboardShortcut(.defaultAction)
            }

            if let err = errorText {
                Text(err)
                    .font(.caption)
                    .foregroundColor(.red)
            }

            List {
                Section("Super-Resolution (4x Upscaling)") {
                    ForEach(AIModelDescriptor.catalog) { item in
                        let isInstalled = manager.installedModelIDs.contains(item.id)
                        let isActive = manager.activeModelID == item.id
                        let progress = manager.downloadProgress[item.id]

                        HStack(spacing: 12) {
                            VStack(alignment: .leading, spacing: 3) {
                                HStack(spacing: 6) {
                                    Text(item.displayName)
                                        .font(.headline)
                                    if isActive && isInstalled {
                                        Text("ACTIVE")
                                            .font(.caption2.weight(.bold))
                                            .padding(.horizontal, 6)
                                            .padding(.vertical, 2)
                                            .background(Color.accentColor.opacity(0.2), in: Capsule())
                                            .foregroundColor(.accentColor)
                                    }
                                }
                                Text(item.subtitle)
                                    .font(.caption)
                                    .foregroundStyle(.secondary)
                                Text("Best for: \(item.bestFor) • ~\(item.approxSizeMB) MB")
                                    .font(.caption2)
                                    .foregroundStyle(.tertiary)
                            }

                            Spacer()

                            if let p = progress {
                                ProgressView(value: p)
                                    .frame(width: 90)
                            } else if isInstalled {
                                HStack(spacing: 8) {
                                    if !isActive {
                                        Button("Use") {
                                            manager.activeModelID = item.id
                                        }
                                        .buttonStyle(.borderedProminent)
                                        .controlSize(.small)
                                    }
                                    Button(role: .destructive) {
                                        manager.deleteModel(item.id)
                                    } label: {
                                        Image(systemName: "trash")
                                    }
                                    .buttonStyle(.borderless)
                                }
                            } else {
                                Button("Download") {
                                    errorText = nil
                                    Task {
                                        do {
                                            try await manager.downloadModel(item)
                                        } catch {
                                            errorText = error.localizedDescription
                                        }
                                    }
                                }
                                .buttonStyle(.bordered)
                                .controlSize(.small)
                            }
                        }
                        .padding(.vertical, 4)
                    }
                }

                Section("Smart Eraser Inpainting (Object & Watermark Removal)") {
                    let lamaProgress = manager.downloadProgress[CoreMLModelManager.lamaModelID]
                    HStack(spacing: 12) {
                        VStack(alignment: .leading, spacing: 3) {
                            HStack(spacing: 6) {
                                Text("LaMa Inpainting (CoreML)")
                                    .font(.headline)
                                if manager.isLamaInstalled {
                                    Text("READY")
                                        .font(.caption2.weight(.bold))
                                        .padding(.horizontal, 6)
                                        .padding(.vertical, 2)
                                        .background(Color.green.opacity(0.2), in: Capsule())
                                        .foregroundColor(.green)
                                }
                            }
                            Text("Fast Fourier Convolution generative fill for watermarks & large objects (800×800)")
                                .font(.caption)
                                .foregroundStyle(.secondary)
                            Text("Runs 100% locally on Apple Neural Engine & GPU • ~187 MB")
                                .font(.caption2)
                                .foregroundStyle(.tertiary)
                        }

                        Spacer()

                        if let p = lamaProgress {
                            ProgressView(value: p)
                                .frame(width: 90)
                        } else if manager.isLamaInstalled {
                            Button(role: .destructive) {
                                manager.deleteLamaInpaintModel()
                            } label: {
                                Image(systemName: "trash")
                            }
                            .buttonStyle(.borderless)
                        } else {
                            Button("Download") {
                                errorText = nil
                                Task {
                                    do {
                                        try await manager.downloadLamaInpaintModel()
                                    } catch {
                                        errorText = error.localizedDescription
                                    }
                                }
                            }
                            .buttonStyle(.borderedProminent)
                            .controlSize(.small)
                        }
                    }
                    .padding(.vertical, 4)
                }
            }
            .listStyle(.inset)
            .frame(minHeight: 310)

            if !manager.statusMessage.isEmpty {
                Text(manager.statusMessage)
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }
        }
        .padding(20)
        .frame(width: 620, height: 470)
    }

    private func importLocalModel() {
        let panel = NSOpenPanel()
        panel.canChooseFiles = true
        panel.canChooseDirectories = true
        panel.allowsMultipleSelection = false
        panel.prompt = "Import CoreML Model"
        if panel.runModal() == .OK, let url = panel.url {
            Task {
                do {
                    try await manager.importCustomModel(url: url)
                } catch {
                    errorText = error.localizedDescription
                }
            }
        }
    }
}
