// swift-tools-version: 6.2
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
    dependencies: [
        .package(
            url: "https://github.com/FluidInference/FluidAudio.git",
            revision: "7e73ea3099706a21cf06e478c4440d1e9cdd0830",
            traits: ["Diarizer"]
        ),
    ],
    targets: [
        .executableTarget(
            name: "TrackdubAppleWorker",
            dependencies: [
                .product(name: "FluidAudio", package: "FluidAudio"),
            ],
            path: "Sources/TrackdubAppleWorker",
            linkerSettings: [
                .linkedFramework("Foundation"),
                .linkedFramework("AVFoundation"),
                .linkedFramework("CoreML"),
                .linkedFramework("CryptoKit"),
                .linkedFramework("Speech"),
            ]
        ),
    ]
)
