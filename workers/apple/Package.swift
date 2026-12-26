// swift-tools-version: 5.9
import PackageDescription

let package = Package(
    name: "TrackdubAppleWorker",
    platforms: [
        .macOS(.v14),
    ],
    products: [
        .executable(
            name: "trackdub-apple-worker",
            targets: ["TrackdubAppleWorker"]
        ),
    ],
    targets: [
        .executableTarget(
            name: "TrackdubAppleWorker",
            path: "Sources/TrackdubAppleWorker",
            linkerSettings: [
                .linkedFramework("Foundation"),
                .linkedFramework("AVFoundation"),
                .linkedFramework("Speech"),
            ]
        ),
    ]
)
