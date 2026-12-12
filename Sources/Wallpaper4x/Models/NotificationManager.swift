import Foundation
import AppKit
import SwiftUI
import UserNotifications

public enum AppNotificationKind: Sendable, Equatable {
    case success
    case info
    case warning
    case error

    var systemImage: String {
        switch self {
        case .success: return "checkmark.circle.fill"
        case .info: return "info.circle.fill"
        case .warning: return "exclamationmark.triangle.fill"
        case .error: return "xmark.octagon.fill"
        }
    }

    var accentColor: Color {
        switch self {
        case .success: return .green
        case .info: return .accentColor
        case .warning: return .orange
        case .error: return .red
        }
    }
}

public struct AppNotificationItem: Identifiable, Equatable, Sendable {
    public let id: UUID
    public let title: String
    public let message: String
    public let kind: AppNotificationKind
    public let timestamp: Date

    public init(
        id: UUID = UUID(),
        title: String,
        message: String,
        kind: AppNotificationKind = .info,
        timestamp: Date = Date()
    ) {
        self.id = id
        self.title = title
        self.message = message
        self.kind = kind
        self.timestamp = timestamp
    }
}

/// Manages both macOS Notification Center (`UNUserNotificationCenter`) alerts and
/// in-app toast banners. Safely no-ops system notifications when running outside
/// a `.app` bundle (such as CLI mode or `swift test`).
@MainActor
public final class NotificationManager: NSObject, ObservableObject, UNUserNotificationCenterDelegate {
    public static let shared = NotificationManager()

    @Published public private(set) var currentToast: AppNotificationItem?
    @Published public private(set) var recentNotifications: [AppNotificationItem] = []
    @Published public private(set) var authorizationStatus: UNAuthorizationStatus = .notDetermined
    @Published public var isSystemNotificationsEnabled: Bool {
        didSet {
            UserDefaults.standard.set(isSystemNotificationsEnabled, forKey: Self.enabledDefaultsKey)
        }
    }

    private static let enabledDefaultsKey = "Wallpaper4x.SystemNotificationsEnabled"
    private static let maxHistoryCount = 20

    private var dismissTask: Task<Void, Never>?
    private var hasConfiguredCenter = false

    public var isBundledApp: Bool {
        Bundle.main.bundleIdentifier != nil && Bundle.main.bundleURL.pathExtension == "app"
    }

    override private init() {
        if UserDefaults.standard.object(forKey: Self.enabledDefaultsKey) != nil {
            self.isSystemNotificationsEnabled = UserDefaults.standard.bool(forKey: Self.enabledDefaultsKey)
        } else {
            self.isSystemNotificationsEnabled = true
        }
        super.init()
    }

    /// Configures `UNUserNotificationCenter` delegate and requests permission if needed.
    /// Safe to call in any environment; does nothing when not running as a `.app` bundle.
    public func configure() {
        guard isBundledApp, !hasConfiguredCenter else { return }
        hasConfiguredCenter = true

        let center = UNUserNotificationCenter.current()
        center.delegate = self

        Task { [weak self] in
            await self?.refreshAuthorizationStatus()
            await self?.requestAuthorizationIfNeeded()
        }
    }

    public func refreshAuthorizationStatus() async {
        guard isBundledApp else { return }
        let settings = await UNUserNotificationCenter.current().notificationSettings()
        authorizationStatus = settings.authorizationStatus
    }

    public func requestAuthorizationIfNeeded() async {
        guard isBundledApp else { return }
        let center = UNUserNotificationCenter.current()
        let settings = await center.notificationSettings()
        authorizationStatus = settings.authorizationStatus

        if settings.authorizationStatus == .notDetermined {
            do {
                let granted = try await center.requestAuthorization(options: [.alert, .sound, .badge])
                await refreshAuthorizationStatus()
                if !granted {
                    isSystemNotificationsEnabled = false
                }
            } catch {
                // Keep in-app toasts active even if system prompt fails.
            }
        }
    }

    public func openSystemNotificationSettings() {
        if let url = URL(string: "x-apple.systempreferences:com.apple.Notifications-Settings.extension") {
            NSWorkspace.shared.open(url)
        }
    }

    /// Posts an in-app toast notification and optionally dispatches a macOS Notification Center alert.
    public func notify(
        title: String,
        message: String,
        kind: AppNotificationKind = .info,
        sendSystemNotification: Bool = true,
        playSound: Bool = true,
        autoDismissAfter: TimeInterval = 4.0
    ) {
        let item = AppNotificationItem(title: title, message: message, kind: kind)
        presentToast(item, autoDismissAfter: autoDismissAfter)

        recentNotifications.insert(item, at: 0)
        if recentNotifications.count > Self.maxHistoryCount {
            recentNotifications.removeLast(recentNotifications.count - Self.maxHistoryCount)
        }

        if sendSystemNotification {
            postSystemNotification(item, playSound: playSound)
        }
    }

    public func dismissToast() {
        dismissTask?.cancel()
        dismissTask = nil
        withAnimation(.easeOut(duration: 0.2)) {
            currentToast = nil
        }
    }

    public func clearHistory() {
        recentNotifications.removeAll()
    }

    public func sendTestNotification() {
        Task {
            await requestAuthorizationIfNeeded()
            notify(
                title: "Wallpaper4x Notifications Active",
                message: "You will be notified when enhancements, exports, and downloads finish.",
                kind: .success,
                sendSystemNotification: true,
                playSound: true
            )
        }
    }

    private func presentToast(_ item: AppNotificationItem, autoDismissAfter: TimeInterval) {
        dismissTask?.cancel()
        withAnimation(.spring(response: 0.32, dampingFraction: 0.85)) {
            currentToast = item
        }

        guard autoDismissAfter > 0 else { return }
        dismissTask = Task { [weak self] in
            let nanos = UInt64(autoDismissAfter * 1_000_000_000)
            try? await Task.sleep(nanoseconds: nanos)
            guard !Task.isCancelled else { return }
            self?.dismissToast()
        }
    }

    private func postSystemNotification(_ item: AppNotificationItem, playSound: Bool) {
        guard isBundledApp, isSystemNotificationsEnabled else { return }

        let content = UNMutableNotificationContent()
        content.title = item.title
        content.body = item.message
        if playSound {
            content.sound = .default
        }

        let request = UNNotificationRequest(
            identifier: item.id.uuidString,
            content: content,
            trigger: nil
        )

        UNUserNotificationCenter.current().add(request) { _ in }
    }

    // MARK: - UNUserNotificationCenterDelegate

    public nonisolated func userNotificationCenter(
        _ center: UNUserNotificationCenter,
        willPresent notification: UNNotification,
        withCompletionHandler completionHandler: @escaping (UNNotificationPresentationOptions) -> Void
    ) {
        Task { @MainActor in
            if self.isSystemNotificationsEnabled {
                completionHandler([.banner, .list, .sound])
            } else {
                completionHandler([])
            }
        }
    }

    public nonisolated func userNotificationCenter(
        _ center: UNUserNotificationCenter,
        didReceive response: UNNotificationResponse,
        withCompletionHandler completionHandler: @escaping () -> Void
    ) {
        Task { @MainActor in
            NSApp.activate(ignoringOtherApps: true)
            completionHandler()
        }
    }
}
