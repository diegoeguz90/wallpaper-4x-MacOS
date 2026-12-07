---
name: macos-app-bundling
description: Package a Swift Package Manager macOS SwiftUI executable into a standalone .app bundle without Xcode.app.
---

# macOS `.app` Bundling via SwiftPM

## When to Use
Use this skill when building or distributing a native macOS GUI application on a machine that only has Apple CommandLineTools (`swift build`) without `Xcode.app`.

## Key Pattern
1. Ensure `NSApplicationDelegate` sets `NSApp.setActivationPolicy(.regular)` and `NSApp.activate(ignoringOtherApps: true)` so the window appears in the foreground and has a Dock icon even when launched from Terminal.
2. Build in release mode: `swift build -c release`.
3. Create `AppName.app/Contents/MacOS/` and `AppName.app/Contents/Resources/`.
4. Copy `.build/release/AppName` into `Contents/MacOS/` and write `Contents/Info.plist` with `NSHighResolutionCapable = true` and `NSSupportsAutomaticGraphicsSwitching = false` (forces high-performance GPU).
5. Launch with `open Wallpaper4x.app`.
