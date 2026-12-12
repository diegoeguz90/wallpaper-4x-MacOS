import SwiftUI
import AppKit

@main
struct Wallpaper4xLauncher {
    static func main() {
        let args = CommandLine.arguments
        if args.contains("--cli") || args.contains("--help") || args.contains("-h") {
            Task.detached {
                let code = await CLIRunner.run(arguments: args)
                exit(code)
            }
            dispatchMain()
        } else {
            Wallpaper4xApp.main()
        }
    }
}

struct Wallpaper4xApp: App {
    @NSApplicationDelegateAdaptor(AppDelegate.self) var appDelegate

    var body: some Scene {
        WindowGroup {
            ContentView()
                .frame(minWidth: 1024, minHeight: 680)
        }
        .windowStyle(.titleBar)
        .windowToolbarStyle(.unified)
    }
}

final class AppDelegate: NSObject, NSApplicationDelegate {
    func applicationDidFinishLaunching(_ notification: Notification) {
        NSApp.setActivationPolicy(.regular)
        NSApp.activate(ignoringOtherApps: true)
        NotificationManager.shared.configure()
    }

    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool {
        true
    }
}
