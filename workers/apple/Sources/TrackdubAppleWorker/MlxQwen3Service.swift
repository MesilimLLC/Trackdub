import Foundation
@preconcurrency import AVFoundation
#if canImport(Metal)
import Metal
#endif
#if canImport(MLX) && canImport(MLXLLM) && canImport(MLXLMCommon) && canImport(Tokenizers) && canImport(MLXAudioCore) && canImport(MLXAudioTTS)
import MLX
import MLXLLM
import MLXLMCommon
import Tokenizers
import MLXAudioCore
import MLXAudioTTS

private struct LocalMlxTokenizerLoader: TokenizerLoader {
    func load(from directory: URL) async throws -> any MLXLMCommon.Tokenizer {
        LocalMlxTokenizer(base: try await AutoTokenizer.from(modelFolder: directory))
    }
}

private struct LocalMlxTokenizer: MLXLMCommon.Tokenizer {
    let base: any Tokenizers.Tokenizer
    var bosToken: String? { base.bosToken }
    var eosToken: String? { base.eosToken }
    var unknownToken: String? { base.unknownToken }

    func encode(text: String, addSpecialTokens: Bool) -> [Int] {
        base.encode(text: text, addSpecialTokens: addSpecialTokens)
    }

    func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String {
        base.decode(tokens: tokenIds, skipSpecialTokens: skipSpecialTokens)
    }

    func convertIdToToken(_ id: Int) -> String? {
        base.convertIdToToken(id)
    }

    func convertTokenToId(_ token: String) -> Int? {
        base.convertTokenToId(token)
    }

    func applyChatTemplate(
        messages: [[String: any Sendable]],
        tools: [[String: any Sendable]]?,
        additionalContext: [String: any Sendable]?
    ) throws -> [Int] {
        try base.applyChatTemplate(messages: messages, tools: tools, additionalContext: additionalContext)
    }
}
#endif

struct PinnedMlxFileSpec: Sendable {
    let relativePath: String
    let sizeBytes: UInt64
    let sha256: String
}

enum MlxPinnedCatalog {
    static let qwen3TranslationFiles: [PinnedMlxFileSpec] = [
        PinnedMlxFileSpec(relativePath: "added_tokens.json", sizeBytes: 707, sha256: "c0284b582e14987fbd3d5a2cb2bd139084371ed9acbae488829a1c900833c680"),
        PinnedMlxFileSpec(relativePath: "chat_template.jinja", sizeBytes: 4040, sha256: "40c21f34cf67d8c760ef72f8ad3ae5afad514299d4b06e91dd9a8d705af7b541"),
        PinnedMlxFileSpec(relativePath: "config.json", sizeBytes: 938, sha256: "574349e5a343236546fda55e4744a76e181f534182d7dc60ff1bad7e7a502849"),
        PinnedMlxFileSpec(relativePath: "generation_config.json", sizeBytes: 238, sha256: "835fffe355c9438e7a25be099b3fccaa98350b83451f9fd2d99512e74f1ade48"),
        PinnedMlxFileSpec(relativePath: "merges.txt", sizeBytes: 1671853, sha256: "8831e4f1a044471340f7c0a83d7bd71306a5b867e95fd870f74d0c5308a904d5"),
        PinnedMlxFileSpec(relativePath: "model.safetensors", sizeBytes: 2263022417, sha256: "2a73c6c248601ab904e035548abd8e6abb65ea27dcb5f342fb0a8910eb44173f"),
        PinnedMlxFileSpec(relativePath: "model.safetensors.index.json", sizeBytes: 63964, sha256: "388d811b8b7c2608dd04cce1bcb04a8bf715d19b42790894e6d3427ff429a777"),
        PinnedMlxFileSpec(relativePath: "special_tokens_map.json", sizeBytes: 613, sha256: "76862e765266b85aa9459767e33cbaf13970f327a0e88d1c65846c2ddd3a1ecd"),
        PinnedMlxFileSpec(relativePath: "tokenizer.json", sizeBytes: 11422654, sha256: "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4"),
        PinnedMlxFileSpec(relativePath: "tokenizer_config.json", sizeBytes: 5440, sha256: "4397cc477eb6d79715ccd2000accd6b3531928f30029665832fa1b255f24d2b9"),
        PinnedMlxFileSpec(relativePath: "vocab.json", sizeBytes: 2776833, sha256: "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910"),
    ]

    static let qwen3Tts06BFiles: [PinnedMlxFileSpec] = [
        PinnedMlxFileSpec(relativePath: "config.json", sizeBytes: 6058, sha256: "2eea3665564268139c3beb8d497fd3c2e4524e9eed5452836cdf1de96ed3cdbd"),
        PinnedMlxFileSpec(relativePath: "generation_config.json", sizeBytes: 245, sha256: "f1b90b4513f3b34c62851049e2492d7b4c5940daf1276f89c82b8ef04127f3aa"),
        PinnedMlxFileSpec(relativePath: "merges.txt", sizeBytes: 1671839, sha256: "599bab54075088774b1733fde865d5bd747cbcc7a547c5bc12610e874e26f5e3"),
        PinnedMlxFileSpec(relativePath: "model.safetensors", sizeBytes: 1286743170, sha256: "3bcb2c4a127e6243e81a30b7126c7865f686d3559de4f938e5d3b150c6a9560d"),
        PinnedMlxFileSpec(relativePath: "model.safetensors.index.json", sizeBytes: 71447, sha256: "0c92041960fa189cf35ae538c8d9ca07c468edddd0c9bb52274c5d4d287a860b"),
        PinnedMlxFileSpec(relativePath: "preprocessor_config.json", sizeBytes: 127, sha256: "efdde1022ea9d76928bf7a9cd53139138f5ba2e466e837f08f6105ab1af1c119"),
        PinnedMlxFileSpec(relativePath: "speech_tokenizer/config.json", sizeBytes: 2336, sha256: "ee65bb901c876664ab8707c487157aa1a6ee57c65969b28fb5ec9dc211e68167"),
        PinnedMlxFileSpec(relativePath: "speech_tokenizer/configuration.json", sizeBytes: 76, sha256: "6bc26d64eb5024b4d1dab5a52371958b429256d6c9d59787f1f5294a54e0cebd"),
        PinnedMlxFileSpec(relativePath: "speech_tokenizer/model.safetensors", sizeBytes: 682293092, sha256: "836b7b357f5ea43e889936a3709af68dfe3751881acefe4ecf0dbd30ba571258"),
        PinnedMlxFileSpec(relativePath: "speech_tokenizer/preprocessor_config.json", sizeBytes: 234, sha256: "fcb3805e597e786d4067706e602f6688524640f8d3396790e2e09b5942fcbdfb"),
        PinnedMlxFileSpec(relativePath: "tokenizer_config.json", sizeBytes: 7344, sha256: "dc3c31c3bdaedd5016382bb3cbe07323026775ad51f5a4fb564505992ae4a670"),
        PinnedMlxFileSpec(relativePath: "vocab.json", sizeBytes: 2776833, sha256: "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910"),
    ]
}

enum MlxRuntimeEnvironment {
    static func resolveMetallibURL() -> URL? {
        if let envPath = ProcessInfo.processInfo.environment["MLX_METALLIB"], !envPath.isEmpty,
           FileManager.default.fileExists(atPath: envPath) {
            return URL(fileURLWithPath: envPath)
        }
        let exeUrl = URL(fileURLWithPath: CommandLine.arguments[0]).resolvingSymlinksInPath()
        let exeDir = exeUrl.deletingLastPathComponent()
        let candidates = [
            exeDir.appendingPathComponent("mlx.metallib"),
            exeDir.appendingPathComponent("default.metallib"),
            exeDir.appendingPathComponent("mlx-swift_Cmlx.bundle/Contents/Resources/default.metallib"),
            exeDir.appendingPathComponent("Resources/default.metallib"),
        ]
        for candidate in candidates where FileManager.default.fileExists(atPath: candidate.path) {
            return candidate
        }
        return nil
    }

    static func configureMetalRuntime() -> (available: Bool, deviceName: String?, metallibPath: String?, reason: String?) {
        #if canImport(Metal) && canImport(MLX)
        guard let gpu = MTLCreateSystemDefaultDevice() else {
            return (false, nil, nil, "No Metal GPU device available on this macOS host.")
        }
        guard let metallibUrl = resolveMetallibURL() else {
            return (false, gpu.name, nil, "MLX Metal shader library (mlx.metallib) not found next to trackdub-apple-worker or in MLX_METALLIB.")
        }
        GPU.metallib = metallibUrl
        return (true, gpu.name, metallibUrl.path, nil)
        #else
        return (false, nil, nil, "Metal / MLX frameworks are unavailable in this build.")
        #endif
    }

    static func inspectPinnedFiles(in dir: URL, specs: [PinnedMlxFileSpec], verifySha256: Bool) -> (status: String, bundle: FluidAudioModelBundlePayload, totalBytes: UInt64) {
        var presentCount = 0
        var validCount = 0
        var totalBytes: UInt64 = 0
        var payloads: [FluidAudioBundleFilePayload] = []
        let fm = FileManager.default

        for spec in specs {
            let url = dir.appendingPathComponent(spec.relativePath)
            guard let attrs = try? fm.attributesOfItem(atPath: url.path),
                  let fileSize = attrs[.size] as? NSNumber else {
                continue
            }
            presentCount += 1
            let sz = fileSize.uint64Value
            totalBytes += sz
            let sha = verifySha256 ? SystemTelemetry.sha256Hex(ofFileAt: url) : nil
            let sizeMatch = sz == spec.sizeBytes
            let hashMatch = !verifySha256 || (sha?.lowercased() == spec.sha256.lowercased())
            if sizeMatch && hashMatch {
                validCount += 1
            }
            payloads.append(FluidAudioBundleFilePayload(path: spec.relativePath, sizeBytes: sz, sha256: sha))
        }

        let status: String
        if presentCount == 0 {
            status = "not_installed"
        } else if validCount == specs.count {
            status = "installed"
        } else {
            status = "incomplete"
        }

        let bundle = FluidAudioModelBundlePayload(
            bundleName: dir.lastPathComponent,
            bundlePath: dir.lastPathComponent,
            totalBytes: totalBytes,
            fileCount: payloads.count,
            files: payloads
        )
        return (status, bundle, totalBytes)
    }

    static func downloadPinnedFiles(
        repo: String,
        revision: String,
        specs: [PinnedMlxFileSpec],
        to dir: URL,
        maxCacheGb: Double
    ) async throws -> (cacheHit: Bool, bundle: FluidAudioModelBundlePayload, totalBytes: UInt64) {
        let requiredBytes = specs.reduce(UInt64(0)) { $0 + $1.sizeBytes }
        let capBytes = UInt64(max(0.5, maxCacheGb) * 1_073_741_824.0)
        if requiredBytes > capBytes {
            throw NSError(
                domain: "TrackdubAppleWorker.MLX",
                code: 2,
                userInfo: [NSLocalizedDescriptionKey: "Pinned MLX snapshot requires \(requiredBytes) bytes, exceeding maxCacheGb (\(maxCacheGb) GiB)."]
            )
        }

        let initial = inspectPinnedFiles(in: dir, specs: specs, verifySha256: true)
        if initial.status == "installed" {
            return (true, initial.bundle, initial.totalBytes)
        }

        let fm = FileManager.default
        // Pre-check accounting for what is already cached plus what this call still needs
        // to download, so the cap is enforced before committing new files. Reuses the
        // hashes inspectPinnedFiles just computed; files that are present but invalid are
        // counted in both existing and pending bytes (conservative, safe direction).
        let inspectedByPath = Dictionary(uniqueKeysWithValues: initial.bundle.files.map { ($0.path, $0) })
        var pendingSpecs: [PinnedMlxFileSpec] = []
        var pendingBytes: UInt64 = 0
        for spec in specs {
            let file = inspectedByPath[spec.relativePath]
            let valid = file != nil
                && file!.sizeBytes == spec.sizeBytes
                && file!.sha256?.lowercased() == spec.sha256.lowercased()
            if !valid {
                pendingSpecs.append(spec)
                pendingBytes += spec.sizeBytes
            }
        }
        let existingBytes = SystemTelemetry.directorySizeBytes(dir)
        if existingBytes + pendingBytes > capBytes {
            throw NSError(
                domain: "TrackdubAppleWorker.MLX",
                code: 2,
                userInfo: [NSLocalizedDescriptionKey: "MLX cache at '\(dir.path)' holds \(existingBytes) bytes and this snapshot needs \(pendingBytes) more, exceeding maxCacheGb (\(maxCacheGb) GiB)."]
            )
        }

        try fm.createDirectory(at: dir, withIntermediateDirectories: true)
        let endpoint = (ProcessInfo.processInfo.environment["TRACKDUB_HF_ENDPOINT"] ?? "https://huggingface.co")
            .trimmingCharacters(in: CharacterSet(charactersIn: "/"))

        var writtenFiles: [URL] = []
        for spec in pendingSpecs {
            let dest = dir.appendingPathComponent(spec.relativePath)
            try fm.createDirectory(at: dest.deletingLastPathComponent(), withIntermediateDirectories: true)

            guard let url = URL(string: "\(endpoint)/\(repo)/resolve/\(revision)/\(spec.relativePath)") else {
                throw NSError(domain: "TrackdubAppleWorker.MLX", code: 3, userInfo: [NSLocalizedDescriptionKey: "Invalid download URL for \(spec.relativePath)."])
            }
            let (tempFile, response) = try await URLSession.shared.download(from: url)
            if let http = response as? HTTPURLResponse, !(200...299).contains(http.statusCode) {
                try? fm.removeItem(at: tempFile)
                throw NSError(domain: "TrackdubAppleWorker.MLX", code: http.statusCode, userInfo: [NSLocalizedDescriptionKey: "HTTP \(http.statusCode) fetching \(spec.relativePath)."])
            }
            let partUrl = dest.appendingPathExtension("part")
            try? fm.removeItem(at: partUrl)
            try fm.moveItem(at: tempFile, to: partUrl)

            let downloadedAttrs = try fm.attributesOfItem(atPath: partUrl.path)
            let downloadedSize = (downloadedAttrs[.size] as? NSNumber)?.uint64Value ?? 0
            let downloadedSha = SystemTelemetry.sha256Hex(ofFileAt: partUrl)?.lowercased() ?? ""
            guard downloadedSize == spec.sizeBytes && downloadedSha == spec.sha256.lowercased() else {
                try? fm.removeItem(at: partUrl)
                throw NSError(
                    domain: "TrackdubAppleWorker.MLX",
                    code: 4,
                    userInfo: [NSLocalizedDescriptionKey: "SHA-256 or byte-size mismatch for '\(spec.relativePath)' (expected \(spec.sizeBytes)B / \(spec.sha256), got \(downloadedSize)B / \(downloadedSha))."]
                )
            }
            if fm.fileExists(atPath: dest.path) {
                try fm.removeItem(at: dest)
            }
            try fm.moveItem(at: partUrl, to: dest)
            writtenFiles.append(dest)
        }

        // Post-download enforcement: a concurrent process can grow the cache between the
        // pre-check and now, so re-measure before reporting success. On overflow, roll
        // back only the files this call wrote (never pre-existing or unrelated files) and
        // fail explicitly with the measured sizes.
        let totalBytes = SystemTelemetry.directorySizeBytes(dir)
        if totalBytes > capBytes {
            for written in writtenFiles {
                try? fm.removeItem(at: written)
            }
            throw NSError(
                domain: "TrackdubAppleWorker.MLX",
                code: 2,
                userInfo: [NSLocalizedDescriptionKey: "MLX cache at '\(dir.path)' grew to \(totalBytes) bytes during download, exceeding maxCacheGb (\(maxCacheGb) GiB); the files downloaded by this call were rolled back."]
            )
        }

        let verified = inspectPinnedFiles(in: dir, specs: specs, verifySha256: true)
        guard verified.status == "installed" else {
            throw NSError(domain: "TrackdubAppleWorker.MLX", code: 5, userInfo: [NSLocalizedDescriptionKey: "Post-download MLX snapshot verification failed."])
        }
        return (false, verified.bundle, verified.totalBytes)
    }
}

actor MlxQwen3Service {
    private var cancelled = false
    #if canImport(MLX) && canImport(MLXLLM) && canImport(MLXLMCommon) && canImport(Tokenizers) && canImport(MLXAudioCore) && canImport(MLXAudioTTS)
    private var cachedTranslator: (path: String, container: ModelContainer)?
    private var cachedTts: (path: String, model: Qwen3TTSModel)?
    #endif

    func requestCancel() {
        cancelled = true
    }

    func resetCancel() {
        cancelled = false
    }

    func handle(_ request: WorkerRequest, isTranslation: Bool) async -> WorkerResponse {
        resetCancel()
        let family = isTranslation
            ? AppleWorkerConstants.mlxQwen3TranslationEngineFamily
            : AppleWorkerConstants.mlxQwen3TtsEngineFamily
        if let fakeMode = ProcessInfo.processInfo.environment["TRACKDUB_APPLE_WORKER_FAKE_MODE"], !fakeMode.isEmpty {
            return handleFakeMode(request, family: family, isTranslation: isTranslation, mode: fakeMode)
        }

        switch request.command.lowercased() {
        case "probe":
            return handleProbe(request, family: family, isTranslation: isTranslation)
        case "acquire":
            return await handleAcquire(request, family: family, isTranslation: isTranslation)
        case "translate" where isTranslation:
            return await handleTranslate(request)
        case "synthesize" where !isTranslation:
            return await handleSynthesize(request)
        default:
            return errorResponse(
                id: request.id,
                code: "unsupported_command",
                message: "Unsupported \(family) worker command '\(request.command)'."
            )
        }
    }

    private func handleFakeMode(_ request: WorkerRequest, family: String, isTranslation: Bool, mode: String) -> WorkerResponse {
        let requestedAccel = request.requestedAcceleration ?? "gpu"
        let dir = resolveModelsDirectory(request: request, isTranslation: isTranslation)
        let repo = isTranslation ? AppleWorkerConstants.mlxQwen3TranslationModelRepo : AppleWorkerConstants.mlxQwen3TtsModelRepo
        let rev = isTranslation ? AppleWorkerConstants.mlxQwen3TranslationModelRevision : AppleWorkerConstants.mlxQwen3TtsModelRevision
        let accel = WorkerAccelerationEvidence(
            requested: requestedAccel,
            planned: "gpu",
            verified: nil,
            verificationLevel: "SelectedProviderOnly",
            detail: "Fake hosted-packaging mode (\(mode)); Metal GPU runtime unverified."
        )
        let metadata = FluidAudioModelMetadata(
            modelRepo: repo,
            modelRevision: rev,
            packageRevision: AppleWorkerConstants.mlxSwiftVersion,
            modelsDirectory: dir.path,
            installStatus: request.command.lowercased() == "acquire" ? "installed" : "not_installed",
            downloadDurationMs: request.command.lowercased() == "acquire" ? 1.0 : nil,
            compilationDurationMs: nil,
            cacheHit: false,
            excludedModels: [],
            bundles: []
        )
        let memory = SystemTelemetry.captureMemorySnapshot(includeXpcUnavailable: false)
        switch request.command.lowercased() {
        case "probe":
            return WorkerResponse(
                id: request.id,
                protocolVersion: AppleWorkerConstants.protocolVersion,
                workerVersion: AppleWorkerConstants.workerVersion,
                backendId: AppleWorkerConstants.backendId,
                ok: true,
                error: nil,
                probe: ProbePayload(
                    available: true,
                    engineFamily: family,
                    osVersion: SystemTelemetry.osVersionString(),
                    osBuild: SystemTelemetry.osBuild(),
                    chipModel: SystemTelemetry.chipModel(),
                    reason: "Hosted packaging fake mode active.",
                    asset: nil,
                    fluidAudioModels: metadata
                ),
                acquire: nil,
                transcribe: nil,
                memory: memory,
                acceleration: accel
            )
        case "acquire":
            return WorkerResponse(
                id: request.id,
                protocolVersion: AppleWorkerConstants.protocolVersion,
                workerVersion: AppleWorkerConstants.workerVersion,
                backendId: AppleWorkerConstants.backendId,
                ok: true,
                error: nil,
                probe: nil,
                acquire: AcquirePayload(
                    acquired: true,
                    locale: request.locale ?? "en_US",
                    engineFamily: family,
                    asset: nil,
                    fluidAudioModels: metadata
                ),
                transcribe: nil,
                memory: memory,
                acceleration: accel
            )
        default:
            return errorResponse(id: request.id, code: "hosted_packaging_only", message: "Real MLX execution is disabled in TRACKDUB_APPLE_WORKER_FAKE_MODE.")
        }
    }

    private func resolveModelsDirectory(request: WorkerRequest, isTranslation: Bool) -> URL {
        if let dir = request.modelDirectory, !dir.isEmpty {
            return URL(fileURLWithPath: dir, isDirectory: true)
        }
        let leaf = isTranslation ? "mlx-qwen3-4b-instruct-4bit" : "mlx-qwen3-tts-0.6b-8bit"
        if let caches = FileManager.default.urls(for: .cachesDirectory, in: .userDomainMask).first {
            return caches.appendingPathComponent("Trackdub/models/\(leaf)", isDirectory: true)
        }
        return URL(fileURLWithPath: NSTemporaryDirectory(), isDirectory: true)
            .appendingPathComponent("trackdub-\(leaf)", isDirectory: true)
    }

    private func handleProbe(_ request: WorkerRequest, family: String, isTranslation: Bool) -> WorkerResponse {
        let requestedAccel = request.requestedAcceleration ?? "gpu"
        let dir = resolveModelsDirectory(request: request, isTranslation: isTranslation)
        let specs = isTranslation ? MlxPinnedCatalog.qwen3TranslationFiles : MlxPinnedCatalog.qwen3Tts06BFiles
        let repo = isTranslation ? AppleWorkerConstants.mlxQwen3TranslationModelRepo : AppleWorkerConstants.mlxQwen3TtsModelRepo
        let rev = isTranslation ? AppleWorkerConstants.mlxQwen3TranslationModelRevision : AppleWorkerConstants.mlxQwen3TtsModelRevision

        let metalStatus = MlxRuntimeEnvironment.configureMetalRuntime()
        let inspected = MlxRuntimeEnvironment.inspectPinnedFiles(in: dir, specs: specs, verifySha256: false)
        let isAvailable = metalStatus.available
        let reason: String
        if !metalStatus.available {
            reason = metalStatus.reason ?? "Metal / MLX runtime unavailable."
        } else if inspected.status == "installed" {
            reason = "MLX pinned snapshot '\(repo)@\(rev.prefix(8))' and Metal shader ready on \(metalStatus.deviceName ?? "Metal GPU")."
        } else {
            reason = "MLX snapshot status: \(inspected.status) on \(metalStatus.deviceName ?? "Metal GPU")."
        }

        let metadata = FluidAudioModelMetadata(
            modelRepo: repo,
            modelRevision: rev,
            packageRevision: AppleWorkerConstants.mlxSwiftVersion,
            modelsDirectory: dir.path,
            installStatus: inspected.status,
            downloadDurationMs: nil,
            compilationDurationMs: nil,
            cacheHit: inspected.status == "installed",
            excludedModels: [],
            bundles: inspected.bundle.fileCount > 0 ? [inspected.bundle] : []
        )
        let accel = WorkerAccelerationEvidence(
            requested: requestedAccel,
            planned: metalStatus.available ? "gpu" : nil,
            verified: nil,
            verificationLevel: metalStatus.available ? "SelectedProviderOnly" : "Unverified",
            detail: reason
        )
        return WorkerResponse(
            id: request.id,
            protocolVersion: AppleWorkerConstants.protocolVersion,
            workerVersion: AppleWorkerConstants.workerVersion,
            backendId: AppleWorkerConstants.backendId,
            ok: true,
            error: nil,
            probe: ProbePayload(
                available: isAvailable,
                engineFamily: family,
                osVersion: SystemTelemetry.osVersionString(),
                osBuild: SystemTelemetry.osBuild(),
                chipModel: SystemTelemetry.chipModel(),
                reason: reason,
                asset: nil,
                fluidAudioModels: metadata
            ),
            acquire: nil,
            transcribe: nil,
            memory: SystemTelemetry.captureMemorySnapshot(
                includeXpcUnavailable: false,
                modelFolderBytes: inspected.totalBytes > 0 ? inspected.totalBytes : nil
            ),
            acceleration: accel
        )
    }

    private func handleAcquire(_ request: WorkerRequest, family: String, isTranslation: Bool) async -> WorkerResponse {
        let requestedAccel = request.requestedAcceleration ?? "gpu"
        let dir = resolveModelsDirectory(request: request, isTranslation: isTranslation)
        let specs = isTranslation ? MlxPinnedCatalog.qwen3TranslationFiles : MlxPinnedCatalog.qwen3Tts06BFiles
        let repo = isTranslation ? AppleWorkerConstants.mlxQwen3TranslationModelRepo : AppleWorkerConstants.mlxQwen3TtsModelRepo
        let rev = isTranslation ? AppleWorkerConstants.mlxQwen3TranslationModelRevision : AppleWorkerConstants.mlxQwen3TtsModelRevision
        let maxCacheGb = request.maxCacheGb ?? 6.0

        do {
            let start = Date()
            let result = try await MlxRuntimeEnvironment.downloadPinnedFiles(
                repo: repo,
                revision: rev,
                specs: specs,
                to: dir,
                maxCacheGb: maxCacheGb
            )
            let downloadMs = Date().timeIntervalSince(start) * 1000.0
            let metalStatus = MlxRuntimeEnvironment.configureMetalRuntime()
            let metadata = FluidAudioModelMetadata(
                modelRepo: repo,
                modelRevision: rev,
                packageRevision: AppleWorkerConstants.mlxSwiftVersion,
                modelsDirectory: dir.path,
                installStatus: "installed",
                downloadDurationMs: downloadMs,
                compilationDurationMs: nil,
                cacheHit: result.cacheHit,
                excludedModels: [],
                bundles: [result.bundle]
            )
            let accel = WorkerAccelerationEvidence(
                requested: requestedAccel,
                planned: metalStatus.available ? "gpu" : nil,
                verified: nil,
                verificationLevel: metalStatus.available ? "SelectedProviderOnly" : "Unverified",
                detail: metalStatus.reason ?? "Pinned MLX snapshot SHA-256 verified."
            )
            return WorkerResponse(
                id: request.id,
                protocolVersion: AppleWorkerConstants.protocolVersion,
                workerVersion: AppleWorkerConstants.workerVersion,
                backendId: AppleWorkerConstants.backendId,
                ok: true,
                error: nil,
                probe: nil,
                acquire: AcquirePayload(
                    acquired: true,
                    locale: request.locale ?? "en_US",
                    engineFamily: family,
                    asset: nil,
                    fluidAudioModels: metadata
                ),
                transcribe: nil,
                memory: SystemTelemetry.captureMemorySnapshot(
                    includeXpcUnavailable: false,
                    modelFolderBytes: result.totalBytes
                ),
                acceleration: accel
            )
        } catch {
            let nsErr = error as NSError
            let code = nsErr.code == 2 ? "cache_cap_exceeded" : "acquire_failed"
            return errorResponse(
                id: request.id,
                code: code,
                message: "MLX snapshot acquisition failed for '\(repo)': \(error.localizedDescription)",
                retryable: code != "cache_cap_exceeded",
                detail: String(describing: error)
            )
        }
    }

    private func handleTranslate(_ request: WorkerRequest) async -> WorkerResponse {
        let requestedAccel = request.requestedAcceleration ?? "gpu"
        guard let inputSegments = request.segments, !inputSegments.isEmpty else {
            return errorResponse(id: request.id, code: "missing_segments", message: "Non-empty segments array is required for translate.")
        }
        let sourceLang = request.sourceLanguage ?? "en"
        let targetLang = request.targetLanguage ?? "es"
        #if canImport(Metal) && canImport(MLX) && canImport(MLXLLM) && canImport(MLXLMCommon) && canImport(Tokenizers)
        let metalStatus = MlxRuntimeEnvironment.configureMetalRuntime()
        guard metalStatus.available, let gpu = MTLCreateSystemDefaultDevice() else {
            return errorResponse(
                id: request.id,
                code: "missing_metal_runtime",
                message: metalStatus.reason ?? "Metal GPU / mlx.metallib unavailable."
            )
        }

        let dir = resolveModelsDirectory(request: request, isTranslation: true)
        let inspected = MlxRuntimeEnvironment.inspectPinnedFiles(in: dir, specs: MlxPinnedCatalog.qwen3TranslationFiles, verifySha256: false)
        guard inspected.status == "installed" else {
            return errorResponse(
                id: request.id,
                code: "missing_models",
                message: "Pinned MLX Qwen3-4B snapshot is not installed in '\(dir.path)' (status: \(inspected.status)). Run acquire first."
            )
        }

        do {
            let container: ModelContainer
            let loadMs: Double
            if let cached = cachedTranslator, cached.path == dir.path {
                container = cached.container
                loadMs = 0.0
            } else {
                let t0 = Date()
                let loaded = try await LLMModelFactory.shared.loadContainer(from: dir, using: LocalMlxTokenizerLoader())
                loadMs = Date().timeIntervalSince(t0) * 1000.0
                cachedTranslator = (dir.path, loaded)
                container = loaded
            }

            let params = MLXLMCommon.GenerateParameters(maxTokens: 256, temperature: 0.0)
            var outputs: [TranslatedSegmentOutputPayload] = []
            let inferStart = Date()

            for seg in inputSegments {
                if cancelled {
                    MLX.Memory.clearCache()
                    return errorResponse(id: request.id, code: "cancelled", message: "MLX translation cancelled.", retryable: true)
                }
                let trimmedSource = seg.text.trimmingCharacters(in: .whitespacesAndNewlines)
                if trimmedSource.isEmpty {
                    outputs.append(TranslatedSegmentOutputPayload(
                        index: seg.index,
                        startSeconds: seg.startSeconds,
                        endSeconds: seg.endSeconds,
                        text: ""
                    ))
                    continue
                }
                let prompt = "Translate this \(Self.displayLanguageName(sourceLang)) dialogue to natural \(Self.displayLanguageName(targetLang)). Preserve the meaning and all details. Reply with only the translated dialogue.\n\n\(trimmedSource)"
                let chat = ChatSession(container, generateParameters: params)
                let rawResponse = try await chat.respond(to: prompt)
                let cleaned = Self.stripThinkingTags(rawResponse).trimmingCharacters(in: .whitespacesAndNewlines)
                if cleaned.isEmpty {
                    MLX.Memory.clearCache()
                    return errorResponse(id: request.id, code: "empty_translation", message: "MLX Qwen3-4B returned an empty translation for segment \(seg.index).")
                }
                outputs.append(TranslatedSegmentOutputPayload(
                    index: seg.index,
                    startSeconds: seg.startSeconds,
                    endSeconds: seg.endSeconds,
                    text: cleaned
                ))
            }

            let inferMs = Date().timeIntervalSince(inferStart) * 1000.0
            let mlxPeak = UInt64(max(0, MLX.Memory.peakMemory))
            let metalAlloc = UInt64(max(0, gpu.currentAllocatedSize))
            // Flush MLX's Metal buffer cache after each batch so cached graph buffers do not accumulate across runs.
            MLX.Memory.clearCache()
            let wasCancelled = cancelled
            resetCancel()

            let payload = TranslatePayload(
                modelId: AppleWorkerConstants.mlxQwen3TranslationModelRepo,
                sourceLanguage: sourceLang,
                targetLanguage: targetLang,
                modelLoadMs: loadMs,
                totalInferenceMs: inferMs,
                segments: outputs,
                metalCacheCleared: true,
                cancelled: wasCancelled
            )
            let accel = WorkerAccelerationEvidence(
                requested: requestedAccel,
                planned: "gpu",
                verified: metalAlloc > 0 ? "gpu" : nil,
                verificationLevel: metalAlloc > 0 ? "SelectedProviderOnly" : "Unverified",
                detail: "Executed on Metal GPU (\(gpu.name)); MLX buffer cache cleared post-request."
            )
            return WorkerResponse(
                id: request.id,
                protocolVersion: AppleWorkerConstants.protocolVersion,
                workerVersion: AppleWorkerConstants.workerVersion,
                backendId: AppleWorkerConstants.backendId,
                ok: true,
                error: nil,
                probe: nil,
                acquire: nil,
                transcribe: nil,
                translate: payload,
                memory: SystemTelemetry.captureMemorySnapshot(
                    includeXpcUnavailable: false,
                    modelFolderBytes: inspected.totalBytes,
                    mlxPeakMemoryBytes: mlxPeak,
                    metalAllocatedBytes: metalAlloc
                ),
                acceleration: accel
            )
        } catch {
            MLX.Memory.clearCache()
            return errorResponse(
                id: request.id,
                code: "translate_failed",
                message: "MLX Qwen3-4B translation failed: \(error.localizedDescription)",
                detail: String(describing: error)
            )
        }
        #else
        return errorResponse(id: request.id, code: "mlx_unavailable", message: "MLX translation frameworks are unavailable.")
        #endif
    }

    private func handleSynthesize(_ request: WorkerRequest) async -> WorkerResponse {
        let requestedAccel = request.requestedAcceleration ?? "gpu"
        guard let text = request.text?.trimmingCharacters(in: .whitespacesAndNewlines), !text.isEmpty else {
            return errorResponse(id: request.id, code: "missing_text", message: "Non-empty text is required for synthesize.")
        }
        guard let outputAudioPath = request.outputAudioPath, !outputAudioPath.isEmpty else {
            return errorResponse(id: request.id, code: "missing_output_path", message: "outputAudioPath is required for synthesize.")
        }
        let requestedSpeed = request.speed ?? 1.0
        guard requestedSpeed == 1.0 else {
            return errorResponse(
                id: request.id,
                code: "speed_unsupported",
                message: "MLX Qwen3-TTS does not support speed adjustment (requested \(requestedSpeed)); the pinned mlx-audio engine exposes no speaking-rate control. Use speed 1.0."
            )
        }
        let hasReferenceAudio = !(request.referenceAudioPath?.isEmpty ?? true)
        let referenceTranscript = request.referenceText?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        if hasReferenceAudio && referenceTranscript.isEmpty {
            return errorResponse(
                id: request.id,
                code: "reference_text_required",
                message: "Voice cloning with a reference clip requires a non-empty referenceText transcript for ICL mode; refusing to fall back to a stock voice."
            )
        }
        #if canImport(Metal) && canImport(MLX) && canImport(MLXAudioCore) && canImport(MLXAudioTTS)
        let metalStatus = MlxRuntimeEnvironment.configureMetalRuntime()
        guard metalStatus.available, let gpu = MTLCreateSystemDefaultDevice() else {
            return errorResponse(
                id: request.id,
                code: "missing_metal_runtime",
                message: metalStatus.reason ?? "Metal GPU / mlx.metallib unavailable."
            )
        }

        let dir = resolveModelsDirectory(request: request, isTranslation: false)
        let inspected = MlxRuntimeEnvironment.inspectPinnedFiles(in: dir, specs: MlxPinnedCatalog.qwen3Tts06BFiles, verifySha256: false)
        guard inspected.status == "installed" else {
            return errorResponse(
                id: request.id,
                code: "missing_models",
                message: "Pinned MLX Qwen3-TTS 0.6B snapshot is not installed in '\(dir.path)' (status: \(inspected.status)). Run acquire first."
            )
        }

        do {
            let model: Qwen3TTSModel
            let loadMs: Double
            if let cached = cachedTts, cached.path == dir.path {
                model = cached.model
                loadMs = 0.0
            } else {
                let t0 = Date()
                let loaded = try await Qwen3TTSModel.fromModelDirectory(dir)
                loadMs = Date().timeIntervalSince(t0) * 1000.0
                cachedTts = (dir.path, loaded)
                model = loaded
            }

            let voice = Self.normalizeQwenVoice(request.voiceId)
            let lang = Self.displayLanguageName(request.targetLanguage ?? request.locale ?? "en").lowercased()
            var refArray: MLXArray? = nil
            if let refPath = request.referenceAudioPath, !refPath.isEmpty {
                guard FileManager.default.fileExists(atPath: refPath) else {
                    return errorResponse(id: request.id, code: "reference_audio_not_found", message: "Reference audio file not found: '\(refPath)'.")
                }
                let refSamples = try Self.loadMonoFloatSamples(from: URL(fileURLWithPath: refPath), targetSampleRate: Double(model.sampleRate))
                refArray = MLXArray(refSamples)
            }

            let params = MLXAudioCore.GenerateParameters(
                maxTokens: 512,
                temperature: 0.9,
                topP: 1.0,
                repetitionPenalty: 1.05
            )
            let inferStart = Date()
            let audioTensor = try await model.generate(
                text: text,
                voice: refArray == nil ? voice : nil,
                refAudio: refArray?.materialized(),
                refText: request.referenceText,
                language: lang,
                generationParameters: params
            )
            let samples = audioTensor.asArray(Float.self)
            let inferMs = Date().timeIntervalSince(inferStart) * 1000.0
            let rate = model.sampleRate
            let peak = samples.lazy.map { abs($0) }.max() ?? 0.0
            guard !samples.isEmpty, samples.allSatisfy(\.isFinite), peak > 0.001 else {
                MLX.Memory.clearCache()
                return errorResponse(id: request.id, code: "invalid_synthesized_audio", message: "MLX Qwen3-TTS generated silent or non-finite PCM samples.")
            }

            let outUrl = URL(fileURLWithPath: outputAudioPath)
            try FileManager.default.createDirectory(at: outUrl.deletingLastPathComponent(), withIntermediateDirectories: true)
            let wavData = Self.encodeMono16BitWav(samples: samples, sampleRate: rate)
            try wavData.write(to: outUrl, options: .atomic)

            let mlxPeak = UInt64(max(0, MLX.Memory.peakMemory))
            let metalAlloc = UInt64(max(0, gpu.currentAllocatedSize))
            MLX.Memory.clearCache()
            let wasCancelled = cancelled
            resetCancel()

            let durationSec = rate > 0 ? Double(samples.count) / Double(rate) : 0.0
            let payload = SynthesizePayload(
                modelId: AppleWorkerConstants.mlxQwen3TtsModelRepo,
                voiceId: voice,
                outputAudioPath: outUrl.path,
                outputWavBytes: wavData.count,
                sampleRateHz: rate,
                durationSamples: samples.count,
                audioDurationSeconds: durationSec,
                modelLoadMs: loadMs,
                totalInferenceMs: inferMs,
                metalCacheCleared: true,
                cancelled: wasCancelled
            )
            let accel = WorkerAccelerationEvidence(
                requested: requestedAccel,
                planned: "gpu",
                verified: metalAlloc > 0 ? "gpu" : nil,
                verificationLevel: metalAlloc > 0 ? "SelectedProviderOnly" : "Unverified",
                detail: "Executed on Metal GPU (\(gpu.name)); MLX buffer cache cleared post-request."
            )
            return WorkerResponse(
                id: request.id,
                protocolVersion: AppleWorkerConstants.protocolVersion,
                workerVersion: AppleWorkerConstants.workerVersion,
                backendId: AppleWorkerConstants.backendId,
                ok: true,
                error: nil,
                probe: nil,
                acquire: nil,
                transcribe: nil,
                synthesize: payload,
                memory: SystemTelemetry.captureMemorySnapshot(
                    includeXpcUnavailable: false,
                    modelFolderBytes: inspected.totalBytes,
                    mlxPeakMemoryBytes: mlxPeak,
                    metalAllocatedBytes: metalAlloc
                ),
                acceleration: accel
            )
        } catch {
            MLX.Memory.clearCache()
            return errorResponse(
                id: request.id,
                code: "synthesize_failed",
                message: "MLX Qwen3-TTS 0.6B synthesis failed: \(error.localizedDescription)",
                detail: String(describing: error)
            )
        }
        #else
        return errorResponse(id: request.id, code: "mlx_unavailable", message: "MLX TTS frameworks are unavailable.")
        #endif
    }

    private static func stripThinkingTags(_ raw: String) -> String {
        guard let endRange = raw.range(of: "</think>", options: .caseInsensitive) else {
            return raw
        }
        return String(raw[endRange.upperBound...])
    }

    private static func normalizeQwenVoice(_ voiceId: String?) -> String {
        guard let raw = voiceId?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased(), !raw.isEmpty else {
            return "aiden"
        }
        let presetPrefix = "qwen3:"
        let voice = raw.hasPrefix(presetPrefix) ? String(raw.dropFirst(presetPrefix.count)) : raw
        let presets = ["aiden", "ryan", "serena", "vivian", "eric", "dylan", "uncle_fu", "ono_anna", "sohee"]
        if presets.contains(voice) { return voice }
        if raw.contains("ryan") { return "ryan" }
        if raw.contains("aiden") { return "aiden" }
        return "aiden"
    }

    private static func displayLanguageName(_ code: String) -> String {
        let prefix = code.lowercased().split(whereSeparator: { $0 == "-" || $0 == "_" }).first.map(String.init) ?? code.lowercased()
        switch prefix {
        case "en": return "English"
        case "es": return "Spanish"
        case "fr": return "French"
        case "de": return "German"
        case "it": return "Italian"
        case "pt": return "Portuguese"
        case "ja": return "Japanese"
        case "ko": return "Korean"
        case "zh": return "Chinese"
        default: return code
        }
    }

    private static func encodeMono16BitWav(samples: [Float], sampleRate: Int) -> Data {
        let dataBytes = UInt32(samples.count * 2)
        var wav = Data(capacity: Int(dataBytes + 44))
        func putTag(_ s: String) { wav.append(contentsOf: s.utf8) }
        func putLE<T: FixedWidthInteger>(_ x: T) { withUnsafeBytes(of: x.littleEndian) { wav.append(contentsOf: $0) } }
        putTag("RIFF")
        putLE(dataBytes + 36)
        putTag("WAVE")
        putTag("fmt ")
        putLE(UInt32(16))
        putLE(UInt16(1))
        putLE(UInt16(1))
        putLE(UInt32(sampleRate))
        putLE(UInt32(sampleRate * 2))
        putLE(UInt16(2))
        putLE(UInt16(16))
        putTag("data")
        putLE(dataBytes)
        for sample in samples {
            let clamped = min(1.0, max(-1.0, sample))
            putLE(Int16((clamped * 32767.0).rounded()))
        }
        return wav
    }

    private static func loadMonoFloatSamples(from url: URL, targetSampleRate: Double) throws -> [Float] {
        let file = try AVAudioFile(forReading: url)
        guard let targetFormat = AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: targetSampleRate, channels: 1, interleaved: false) else {
            throw NSError(domain: "TrackdubAppleWorker.Audio", code: 1, userInfo: [NSLocalizedDescriptionKey: "Unable to create target mono float32 format."])
        }
        let sourceFrames = AVAudioFrameCount(file.length)
        guard let sourceBuffer = AVAudioPCMBuffer(pcmFormat: file.processingFormat, frameCapacity: sourceFrames) else {
            throw NSError(domain: "TrackdubAppleWorker.Audio", code: 2, userInfo: [NSLocalizedDescriptionKey: "Unable to allocate source PCM buffer."])
        }
        try file.read(into: sourceBuffer)
        if file.processingFormat.sampleRate == targetSampleRate && file.processingFormat.channelCount == 1,
           let ptr = sourceBuffer.floatChannelData?[0] {
            return Array(UnsafeBufferPointer(start: ptr, count: Int(sourceBuffer.frameLength)))
        }
        guard let converter = AVAudioConverter(from: file.processingFormat, to: targetFormat) else {
            throw NSError(domain: "TrackdubAppleWorker.Audio", code: 3, userInfo: [NSLocalizedDescriptionKey: "Unable to initialize AVAudioConverter."])
        }
        let ratio = targetSampleRate / file.processingFormat.sampleRate
        let outCapacity = AVAudioFrameCount(Double(sourceBuffer.frameLength) * ratio + 64)
        guard let outBuffer = AVAudioPCMBuffer(pcmFormat: targetFormat, frameCapacity: outCapacity) else {
            throw NSError(domain: "TrackdubAppleWorker.Audio", code: 4, userInfo: [NSLocalizedDescriptionKey: "Unable to allocate converted PCM buffer."])
        }
        nonisolated(unsafe) let capturedSource = sourceBuffer
        var consumed = false
        var convError: NSError?
        _ = converter.convert(to: outBuffer, error: &convError) { _, outStatus in
            if consumed {
                outStatus.pointee = .endOfStream
                return nil
            }
            consumed = true
            outStatus.pointee = .haveData
            return capturedSource
        }
        if let convError {
            throw convError
        }
        guard let ptr = outBuffer.floatChannelData?[0] else {
            return []
        }
        return Array(UnsafeBufferPointer(start: ptr, count: Int(outBuffer.frameLength)))
    }

    private func errorResponse(id: String?, code: String, message: String, retryable: Bool = false, detail: String? = nil) -> WorkerResponse {
        WorkerResponse(
            id: id,
            protocolVersion: AppleWorkerConstants.protocolVersion,
            workerVersion: AppleWorkerConstants.workerVersion,
            backendId: AppleWorkerConstants.backendId,
            ok: false,
            error: WorkerError(code: code, message: message, retryable: retryable, detail: detail),
            probe: nil,
            acquire: nil,
            transcribe: nil,
            memory: SystemTelemetry.captureMemorySnapshot(includeXpcUnavailable: false),
            acceleration: nil
        )
    }
}
