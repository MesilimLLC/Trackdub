// swift-tools-version: 6.3
import PackageDescription

let package = Package(
    name: "TrackdubAppleWorker",
    platforms: [
        .macOS(.v15),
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
            revision: "7e73ea3099706a21cf06e478c4440d1e9cdd0830"
        ),
        .package(
            url: "https://github.com/argmaxinc/argmax-oss-swift.git",
            revision: "65e902c3126d23ee1c0bfe1bbecea5216b108a68"
        ),
        .package(
            url: "https://github.com/neywa-labs/mlx-audio-swift.git",
            revision: "ea001a1087a813abd1d73d7267fb9f807bddb319"
        ),
        .package(
            url: "https://github.com/ml-explore/mlx-swift-lm.git",
            exact: "3.33.0"
        ),
        .package(
            url: "https://github.com/huggingface/swift-transformers.git",
            exact: "1.4.0"
        ),
        .package(
            url: "https://github.com/ml-explore/mlx-swift.git",
            exact: "0.33.0"
        ),
    ],
    targets: [
        .executableTarget(
            name: "TrackdubAppleWorker",
            dependencies: [
                .product(name: "FluidAudio", package: "FluidAudio"),
                .product(name: "WhisperKit", package: "argmax-oss-swift"),
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXLLM", package: "mlx-swift-lm"),
                .product(name: "MLXLMCommon", package: "mlx-swift-lm"),
                .product(name: "Tokenizers", package: "swift-transformers"),
                .product(name: "MLXAudioTTS", package: "mlx-audio-swift"),
                .product(name: "MLXAudioCore", package: "mlx-audio-swift"),
            ],
            path: "Sources/TrackdubAppleWorker",
            linkerSettings: [
                .linkedFramework("Foundation"),
                .linkedFramework("AVFoundation"),
                .linkedFramework("CoreML"),
                .linkedFramework("CryptoKit"),
                .linkedFramework("Metal"),
                .linkedFramework("Speech"),
            ]
        ),
    ]
)
