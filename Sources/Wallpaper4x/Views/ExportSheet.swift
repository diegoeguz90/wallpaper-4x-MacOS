import SwiftUI
import AppKit
import UniformTypeIdentifiers

public struct ExportSheet: View {
    let processedCGImage: CGImage
    let displayTarget: DisplayTarget
    @Binding var colorSpaceOption: ColorSpaceOption
    @Environment(\.dismiss) private var dismiss

    @State private var selectedFormat: ExportFormat = .png
    @State private var statusMessage: String?

    public var body: some View {
        VStack(alignment: .leading, spacing: 16) {
            Text("Export Maximum-Quality Wallpaper")
                .font(.title3.weight(.semibold))

            HStack {
                Text("Output Resolution:")
                    .foregroundStyle(.secondary)
                Spacer()
                Text("\(processedCGImage.width) × \(processedCGImage.height) px")
                    .font(.body.monospacedDigit().weight(.medium))
            }

            Picker("Format", selection: $selectedFormat) {
                ForEach(ExportFormat.allCases) { fmt in
                    Text(fmt.rawValue).tag(fmt)
                }
            }

            Picker("Color Profile", selection: $colorSpaceOption) {
                ForEach(ColorSpaceOption.allCases) { cs in
                    Text(cs.rawValue).tag(cs)
                }
            }

            if let msg = statusMessage {
                Text(msg)
                    .font(.caption)
                    .foregroundColor(.green)
            }

            Divider()

            HStack {
                Button("Set as Desktop Wallpaper") {
                    do {
                        let url = try WallpaperProcessor.setAsDesktopWallpaper(
                            processedCGImage,
                            targetScreenName: displayTarget.isConnectedScreen ? displayTarget.name : nil
                        )
                        statusMessage = "Applied wallpaper: \(url.lastPathComponent)"
                        NotificationManager.shared.notify(
                            title: "Desktop Wallpaper Updated",
                            message: "Applied to \(displayTarget.isConnectedScreen ? displayTarget.name : "Main Display")",
                            kind: .success
                        )
                    } catch {
                        statusMessage = "Error: \(error.localizedDescription)"
                        NotificationManager.shared.notify(
                            title: "Wallpaper Failed",
                            message: error.localizedDescription,
                            kind: .error
                        )
                    }
                }
                .buttonStyle(.bordered)

                Spacer()

                Button("Cancel") { dismiss() }
                Button("Save File…") { saveFile() }
                    .buttonStyle(.borderedProminent)
                    .keyboardShortcut(.defaultAction)
            }
        }
        .padding(20)
        .frame(width: 460)
    }

    private func saveFile() {
        let panel = NSSavePanel()
        panel.allowedContentTypes = [UTType(filenameExtension: selectedFormat.fileExtension) ?? .png]
        panel.nameFieldStringValue = "Wallpaper4x_\(processedCGImage.width)x\(processedCGImage.height).\(selectedFormat.fileExtension)"
        if panel.runModal() == .OK, let url = panel.url {
            do {
                try WallpaperProcessor.exportImage(processedCGImage, to: url, format: selectedFormat)
                NotificationManager.shared.notify(
                    title: "Wallpaper Exported",
                    message: "Saved \(url.lastPathComponent) (\(selectedFormat.rawValue))",
                    kind: .success
                )
                dismiss()
            } catch {
                statusMessage = "Export failed: \(error.localizedDescription)"
                NotificationManager.shared.notify(
                    title: "Export Failed",
                    message: error.localizedDescription,
                    kind: .error
                )
            }
        }
    }
}
