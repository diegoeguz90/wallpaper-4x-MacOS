// swift-tools-version: 6.0
import PackageDescription

let package = Package(
    name: "Wallpaper4x",
    platforms: [
        .macOS(.v14)
    ],
    products: [
        .executable(
            name: "Wallpaper4x",
            targets: ["Wallpaper4x"]
        )
    ],
    targets: [
        .executableTarget(
            name: "Wallpaper4x",
            path: "Sources/Wallpaper4x",
            swiftSettings: [
                .swiftLanguageMode(.v5)
            ]
        ),
        .testTarget(
            name: "Wallpaper4xTests",
            dependencies: ["Wallpaper4x"],
            path: "Tests/Wallpaper4xTests",
            swiftSettings: [
                .swiftLanguageMode(.v5)
            ]
        )
    ]
)
