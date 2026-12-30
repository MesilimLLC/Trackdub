import Foundation
#if canImport(CoreML)
@preconcurrency import CoreML
#endif
#if canImport(CryptoKit)
import CryptoKit
#endif
#if canImport(FluidAudio)
import FluidAudio
#endif

actor FluidAudioService {
    private static let minimumAudioDurationSeconds = 0.5
    private static let excludedModelTokens = ["campplus", "sortformer"]

    private var cancelled = false
    #if canImport(FluidAudio) && canImport(CoreML)
    // Exact legacy bundles covered by the MIT / CC-BY-4.0 provenance notice.
    // Keep these byte hashes aligned with the bundled model manifest.
    private static let pinnedFiles: [(path: String, sha256: String, bytes: UInt64)] = [
        ("pyannote_segmentation.mlmodelc/analytics/coremldata.bin", "b379db0541b35344a34bb7540783ae704c11599bbed5aa8bbbda11c20ad215ee", 243),
        ("pyannote_segmentation.mlmodelc/coremldata.bin", "4a450ea1b053b9eb7eef0cab6971018076600840c7e246d064e7c5387f456c98", 316),
        ("pyannote_segmentation.mlmodelc/metadata.json", "44e1fa36d6abafacf688beccad99f7569394248d8bb41545829997c67668c08c", 1763),
        ("pyannote_segmentation.mlmodelc/model.mil", "97f2dec6f83e80bf4247b98e13c2dde19f92c05820ef08068bbf554488d70bdd", 29490),
        ("pyannote_segmentation.mlmodelc/weights/weight.bin", "0266f4ad4d843ecf31ef9220ad6b80616b3ec64a4404b64f3ea0371554e236ec", 5734720),
        ("wespeaker_v2.mlmodelc/analytics/coremldata.bin", "d2b1fcde6121aea3ff0e14c1dc50d09dacb0314a2e89156353c31804230a422f", 243),
        ("wespeaker_v2.mlmodelc/coremldata.bin", "6feb2472a71fa9d8a84020c85206138a4f6261c565c9884bf518d59dd5838da7", 359),
        ("wespeaker_v2.mlmodelc/metadata.json", "ddc4858b4051254098015cd0b97080149839d697faf7b036f933190e70b26758", 2738),
        ("wespeaker_v2.mlmodelc/model.mil", "2850f775d6ba659f01f616fed77ce6a45a25de3eb7e4bf3a4b07b658be4e13dd", 706900),
        ("wespeaker_v2.mlmodelc/weights/weight.bin", "34004f6798d35cad7071e2fdc67e63faaa782f53697e1cb49bcb452cf81ae151", 7243904),
    ]
    private static let pinnedBundleNames = ["pyannote_segmentation.mlmodelc", "wespeaker_v2.mlmodelc"]
    private var cachedCompilePlans: [String: WorkerAccelerationEvidence] = [:]
    private var cachedModels: (key: String, models: DiarizerModels)?
    #endif

    func requestCancel() {
        cancelled = true
    }

    func resetCancel() {
        cancelled = false
    }

    func handle(_ request: WorkerRequest) async -> WorkerResponse {
        resetCancel()
        let fakeMode = ProcessInfo.processInfo.environment["TRACKDUB_APPLE_WORKER_FAKE_MODE"]
        if let fakeMode, !fakeMode.isEmpty {
            return handleFakeMode(request, mode: fakeMode)
        }

        switch request.command.lowercased() {
        case "probe":
            return await handleProbe(request)
        case "acquire":
            return await handleAcquire(request)
        case "diarize":
            return await handleDiarize(request)
        default:
            return errorResponse(
                id: request.id,
                code: "unsupported_command",
                message: "Unsupported FluidAudio worker command '\(request.command)'.",
                retryable: false
            )
        }
    }

    private func handleFakeMode(_ request: WorkerRequest, mode: String) -> WorkerResponse {
        let requestedAccel = request.requestedAcceleration ?? "automatic"
        let memory = SystemTelemetry.captureMemorySnapshot(includeXpcUnavailable: false)
        let acceleration = WorkerAccelerationEvidence(
            requested: requestedAccel,
            planned: "compile_plan_only_fake",
            verified: nil,
            verificationLevel: "CompilePlanOnly",
            detail: "Fake hosted-packaging mode (\(mode)); runtime acceleration is unverified."
        )
        let modelsDir = resolveModelsDirectory(request: request).path

        switch request.command.lowercased() {
        case "probe":
            let models = FluidAudioModelMetadata(
                modelRepo: AppleWorkerConstants.fluidAudioModelRepo,
                modelRevision: AppleWorkerConstants.fluidAudioModelRevision,
                packageRevision: AppleWorkerConstants.fluidAudioPackageRevision,
                modelsDirectory: modelsDir,
                installStatus: "not_installed",
                downloadDurationMs: nil,
                compilationDurationMs: nil,
                cacheHit: false,
                excludedModels: Self.excludedModelTokens,
                bundles: []
            )
            return WorkerResponse(
                id: request.id,
                protocolVersion: AppleWorkerConstants.protocolVersion,
                workerVersion: AppleWorkerConstants.workerVersion,
                backendId: AppleWorkerConstants.backendId,
                ok: true,
                error: nil,
                probe: ProbePayload(
                    available: true,
                    engineFamily: AppleWorkerConstants.fluidAudioEngineFamily,
                    osVersion: SystemTelemetry.osVersionString(),
                    osBuild: SystemTelemetry.osBuild(),
                    chipModel: SystemTelemetry.chipModel(),
                    reason: "Hosted packaging fake mode active.",
                    asset: nil,
                    fluidAudioModels: models
                ),
                acquire: nil,
                transcribe: nil,
                diarize: nil,
                memory: memory,
                acceleration: acceleration
            )
        case "acquire":
            let models = FluidAudioModelMetadata(
                modelRepo: AppleWorkerConstants.fluidAudioModelRepo,
                modelRevision: AppleWorkerConstants.fluidAudioModelRevision,
                packageRevision: AppleWorkerConstants.fluidAudioPackageRevision,
                modelsDirectory: modelsDir,
                installStatus: "installed",
                downloadDurationMs: 1.0,
                compilationDurationMs: 1.0,
                cacheHit: false,
                excludedModels: Self.excludedModelTokens,
                bundles: []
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
                    engineFamily: AppleWorkerConstants.fluidAudioEngineFamily,
                    asset: nil,
                    fluidAudioModels: models
                ),
                transcribe: nil,
                diarize: nil,
                memory: memory,
                acceleration: acceleration
            )
        default:
            return errorResponse(
                id: request.id,
                code: "hosted_packaging_only",
                message: "Real FluidAudio diarization is disabled in TRACKDUB_APPLE_WORKER_FAKE_MODE.",
                retryable: false
            )
        }
    }

    private func handleProbe(_ request: WorkerRequest) async -> WorkerResponse {
        let memory = SystemTelemetry.captureMemorySnapshot(includeXpcUnavailable: false)
        let requestedAccel = request.requestedAcceleration ?? "automatic"
        #if canImport(FluidAudio) && canImport(CoreML)
        let modelsDir = resolveModelsDirectory(request: request)
        let bundlePaths = findModelBundlePaths(in: modelsDir)
        let bundles = bundlePaths.map { inspectBundle(at: URL(fileURLWithPath: $0, isDirectory: true)) }
        let validationError = validateModelSet(bundles: bundles, modelsDir: modelsDir)
            ?? validatePinnedNotice(bundlePaths: bundlePaths)
        let isInstalled = validationError == nil
        let installStatus = bundles.isEmpty ? "not_installed" : (isInstalled ? "installed" : "incomplete")
        let accel = await inspectCompilePlanCached(
            bundlePaths: bundlePaths,
            requestedAcceleration: requestedAccel
        )
        let metadata = FluidAudioModelMetadata(
            modelRepo: AppleWorkerConstants.fluidAudioModelRepo,
            modelRevision: AppleWorkerConstants.fluidAudioModelRevision,
            packageRevision: AppleWorkerConstants.fluidAudioPackageRevision,
            modelsDirectory: modelsDir.path,
            installStatus: installStatus,
            downloadDurationMs: nil,
            compilationDurationMs: nil,
            cacheHit: isInstalled,
            excludedModels: Self.excludedModelTokens,
            bundles: bundles
        )
        return WorkerResponse(
            id: request.id,
            protocolVersion: AppleWorkerConstants.protocolVersion,
            workerVersion: AppleWorkerConstants.workerVersion,
            backendId: AppleWorkerConstants.backendId,
            ok: true,
            error: nil,
            probe: ProbePayload(
                available: true,
                engineFamily: AppleWorkerConstants.fluidAudioEngineFamily,
                osVersion: SystemTelemetry.osVersionString(),
                osBuild: SystemTelemetry.osBuild(),
                chipModel: SystemTelemetry.chipModel(),
                reason: validationError ?? "FluidAudio CoreML diarization bundles present.",
                asset: nil,
                fluidAudioModels: metadata
            ),
            acquire: nil,
            transcribe: nil,
            diarize: nil,
            memory: memory,
            acceleration: accel
        )
        #else
        return WorkerResponse(
            id: request.id,
            protocolVersion: AppleWorkerConstants.protocolVersion,
            workerVersion: AppleWorkerConstants.workerVersion,
            backendId: AppleWorkerConstants.backendId,
            ok: true,
            error: nil,
            probe: ProbePayload(
                available: false,
                engineFamily: AppleWorkerConstants.fluidAudioEngineFamily,
                osVersion: SystemTelemetry.osVersionString(),
                osBuild: SystemTelemetry.osBuild(),
                chipModel: SystemTelemetry.chipModel(),
                reason: "FluidAudio framework is unavailable in this build.",
                asset: nil,
                fluidAudioModels: nil
            ),
            acquire: nil,
            transcribe: nil,
            diarize: nil,
            memory: memory,
            acceleration: WorkerAccelerationEvidence(
                requested: requestedAccel,
                planned: nil,
                verified: nil,
                verificationLevel: "Unverified",
                detail: "FluidAudio framework unavailable."
            )
        )
        #endif
    }

    private func handleAcquire(_ request: WorkerRequest) async -> WorkerResponse {
        let memory = SystemTelemetry.captureMemorySnapshot(includeXpcUnavailable: false)
        let requestedAccel = request.requestedAcceleration ?? "automatic"
        #if canImport(FluidAudio) && canImport(CoreML)
        let modelsDir = resolveModelsDirectory(request: request)
        guard let cacheLimit = Self.resolvedCacheLimit(request.maxCacheGb) else {
            return errorResponse(
                id: request.id,
                code: "invalid_request",
                message: "maxCacheGb is outside the supported range.",
                retryable: false,
                memory: memory
            )
        }
        let maxCacheGb = cacheLimit.gb
        let existingBytes = directorySizeBytes(modelsDir)
        let maxCacheBytes = cacheLimit.bytes
        if existingBytes > maxCacheBytes {
            return errorResponse(
                id: request.id,
                code: "cache_cap_exceeded",
                message: "FluidAudio cache directory already exceeds maxCacheGb (\(maxCacheGb) GiB).",
                retryable: false,
                memory: memory
            )
        }

        let preExistingBundles = findModelBundlePaths(in: modelsDir)
        // A fully verified cache (pinned or legacy) is reusable as-is; re-downloading the pinned
        // set would fail offline even though a valid cache is already present.
        let preExistingSetValid = !preExistingBundles.isEmpty
            && validateModelSet(
                bundles: preExistingBundles.map { inspectBundle(at: URL(fileURLWithPath: $0, isDirectory: true)) },
                modelsDir: modelsDir) == nil
        let cacheHit = preExistingSetValid
        do {
            try FileManager.default.createDirectory(at: modelsDir, withIntermediateDirectories: true)
            let diarizerDir = pinnedDirectory(in: modelsDir)
            let start = Date()
            if !preExistingSetValid {
                try await acquirePinnedFiles(in: diarizerDir, cacheRoot: modelsDir, maxCacheBytes: maxCacheBytes)
            }
            let downloadMs = Date().timeIntervalSince(start) * 1000.0
            let bundlePaths = findModelBundlePaths(in: modelsDir)
            let bundles = bundlePaths.map { inspectBundle(at: URL(fileURLWithPath: $0, isDirectory: true)) }
            if let reason = validateModelSet(bundles: bundles, modelsDir: modelsDir) {
                throw NSError(domain: "TrackdubFluidAudio", code: 1, userInfo: [NSLocalizedDescriptionKey: reason])
            }
            // A verified cache (pinned or legacy) may lack the license notice; ensure it is
            // present beside the bundles we are about to use, even when nothing was downloaded.
            let noticeDirectory = URL(fileURLWithPath: bundlePaths[0]).deletingLastPathComponent()
            try await ensurePinnedNotice(in: noticeDirectory, cacheRoot: modelsDir, maxCacheBytes: maxCacheBytes)
            guard let segPath = bundlePaths.first(where: { URL(fileURLWithPath: $0).lastPathComponent == Self.pinnedBundleNames[0] }),
                  let embPath = bundlePaths.first(where: { URL(fileURLWithPath: $0).lastPathComponent == Self.pinnedBundleNames[1] }) else {
                throw NSError(domain: "TrackdubFluidAudio", code: 9, userInfo: [NSLocalizedDescriptionKey: "Validated FluidAudio bundles are missing the pinned segmentation or embedding bundle."])
            }
            let models = try DiarizerModels.load(
                localSegmentationModel: URL(fileURLWithPath: segPath, isDirectory: true),
                localEmbeddingModel: URL(fileURLWithPath: embPath, isDirectory: true),
                configuration: Self.makeModelConfiguration(requestedAcceleration: requestedAccel)
            )
            let accel = await inspectCompilePlanCached(
                bundlePaths: bundlePaths,
                requestedAcceleration: requestedAccel
            )
            let metadata = FluidAudioModelMetadata(
                modelRepo: AppleWorkerConstants.fluidAudioModelRepo,
                modelRevision: AppleWorkerConstants.fluidAudioModelRevision,
                packageRevision: AppleWorkerConstants.fluidAudioPackageRevision,
                modelsDirectory: modelsDir.path,
                installStatus: "installed",
                downloadDurationMs: downloadMs,
                compilationDurationMs: models.compilationDuration * 1000.0,
                cacheHit: cacheHit,
                excludedModels: Self.excludedModelTokens,
                bundles: bundles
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
                    engineFamily: AppleWorkerConstants.fluidAudioEngineFamily,
                    asset: nil,
                    fluidAudioModels: metadata
                ),
                transcribe: nil,
                diarize: nil,
                memory: memory,
                acceleration: accel
            )
        } catch {
            return errorResponse(
                id: request.id,
                code: "acquire_failed",
                message: "FluidAudio model acquisition failed: \(error.localizedDescription)",
                retryable: true,
                detail: String(describing: error),
                memory: memory
            )
        }
        #else
        return errorResponse(
            id: request.id,
            code: "fluid_audio_unavailable",
            message: "FluidAudio framework is unavailable in this build.",
            retryable: false,
            memory: memory
        )
        #endif
    }

    private func handleDiarize(_ request: WorkerRequest) async -> WorkerResponse {
        let memoryBefore = SystemTelemetry.captureMemorySnapshot(includeXpcUnavailable: false)
        let requestedAccel = request.requestedAcceleration ?? "automatic"
        guard let audioPath = request.audioPath, !audioPath.isEmpty else {
            return errorResponse(
                id: request.id,
                code: "missing_audio_path",
                message: "audioPath is required for diarize.",
                retryable: false,
                memory: memoryBefore
            )
        }

        guard FileManager.default.fileExists(atPath: audioPath) else {
            return errorResponse(
                id: request.id,
                code: "audio_not_found",
                message: "Audio file not found: '\(audioPath)'.",
                retryable: false,
                memory: memoryBefore
            )
        }

        #if canImport(FluidAudio) && canImport(CoreML)
        let modelsDir = resolveModelsDirectory(request: request)
        let bundlePaths = findModelBundlePaths(in: modelsDir)
        if bundlePaths.isEmpty {
            return errorResponse(
                id: request.id,
                code: "missing_models",
                message: "FluidAudio CoreML model bundles not found in '\(modelsDir.path)'. Run acquire first.",
                retryable: false,
                memory: memoryBefore
            )
        }

        let inspectedBundles = bundlePaths.map { inspectBundle(at: URL(fileURLWithPath: $0, isDirectory: true)) }
        if inspectedBundles.contains(where: { $0.fileCount == 0 || $0.totalBytes == 0 }) {
            return errorResponse(
                id: request.id,
                code: "corrupt_models",
                message: "One or more FluidAudio CoreML model bundles in '\(modelsDir.path)' are empty or corrupt.",
                retryable: false,
                memory: memoryBefore
            )
        }
        if validateModelSet(bundles: inspectedBundles, modelsDir: modelsDir) == nil {
            let noticeDirectory = URL(fileURLWithPath: bundlePaths[0]).deletingLastPathComponent()
            guard let cacheLimit = Self.resolvedCacheLimit(request.maxCacheGb) else {
                return errorResponse(
                    id: request.id,
                    code: "invalid_request",
                    message: "maxCacheGb is outside the supported range.",
                    retryable: false,
                    memory: memoryBefore
                )
            }
            let maxCacheBytes = cacheLimit.bytes
            do {
                try await ensurePinnedNotice(in: noticeDirectory, cacheRoot: modelsDir, maxCacheBytes: maxCacheBytes)
            } catch {
                return errorResponse(
                    id: request.id,
                    code: "incomplete_models",
                    message: error.localizedDescription,
                    retryable: false,
                    memory: memoryBefore
                )
            }
        }
        if let incompleteReason = validateModelSet(bundles: inspectedBundles, modelsDir: modelsDir)
            ?? validatePinnedNotice(bundlePaths: bundlePaths) {
            return errorResponse(
                id: request.id,
                code: "incomplete_models",
                message: incompleteReason,
                retryable: false,
                memory: memoryBefore
            )
        }

        let samples: [Float]
        let audioLoadMs: Double
        do {
            let audioStart = Date()
            samples = try AudioConverter().resampleAudioFile(path: audioPath)
            audioLoadMs = Date().timeIntervalSince(audioStart) * 1000.0
        } catch {
            return errorResponse(
                id: request.id,
                code: "invalid_audio",
                message: "Failed to decode/resample audio for FluidAudio diarization: \(error.localizedDescription)",
                retryable: false,
                detail: String(describing: error),
                memory: memoryBefore
            )
        }

        let audioDurationSeconds = Double(samples.count) / 16000.0
        if samples.isEmpty || audioDurationSeconds < Self.minimumAudioDurationSeconds {
            return errorResponse(
                id: request.id,
                code: "audio_too_short",
                message: "Audio duration (\(String(format: "%.3f", audioDurationSeconds))s) is below minimum FluidAudio diarization length (\(Self.minimumAudioDurationSeconds)s).",
                retryable: false,
                memory: memoryBefore
            )
        }

        if cancelled {
            return errorResponse(
                id: request.id,
                code: "cancelled",
                message: "FluidAudio diarization was cancelled before model load.",
                retryable: true,
                memory: SystemTelemetry.captureMemorySnapshot(includeXpcUnavailable: false)
            )
        }

        let config = Self.makeModelConfiguration(requestedAcceleration: requestedAccel)
        let accel = await inspectCompilePlanCached(
            bundlePaths: bundlePaths,
            requestedAcceleration: requestedAccel
        )
        do {
            let diarizerKey = "\(modelsDir.path)|\(requestedAccel.lowercased())"
            let models: DiarizerModels
            let modelLoadMs: Double
            if let cached = cachedModels, cached.key == diarizerKey {
                models = cached.models
                modelLoadMs = 0.0
            } else {
                guard let segPath = bundlePaths.first(where: { URL(fileURLWithPath: $0).lastPathComponent == "pyannote_segmentation.mlmodelc" }),
                      let embPath = bundlePaths.first(where: { URL(fileURLWithPath: $0).lastPathComponent == "wespeaker_v2.mlmodelc" }) else {
                    return errorResponse(
                        id: request.id,
                        code: "incomplete_models",
                        message: "Incomplete FluidAudio diarization model cache in '\(modelsDir.path)': expected both 'pyannote_segmentation.mlmodelc' and 'wespeaker_v2.mlmodelc' bundles.",
                        retryable: false,
                        memory: SystemTelemetry.captureMemorySnapshot(includeXpcUnavailable: false)
                    )
                }
                let modelLoadStart = Date()
                models = try DiarizerModels.load(
                    localSegmentationModel: URL(fileURLWithPath: segPath, isDirectory: true),
                    localEmbeddingModel: URL(fileURLWithPath: embPath, isDirectory: true),
                    configuration: config
                )
                modelLoadMs = Date().timeIntervalSince(modelLoadStart) * 1000.0
                cachedModels = (diarizerKey, models)
            }

            if cancelled {
                resetCancel()
                return errorResponse(
                    id: request.id,
                    code: "cancelled",
                    message: "FluidAudio diarization was cancelled before inference.",
                    retryable: true,
                    memory: SystemTelemetry.captureMemorySnapshot(includeXpcUnavailable: false)
                )
            }

            var diagConfig = DiarizerConfig.default
            if ProcessInfo.processInfo.environment["TRACKDUB_APPLE_WORKER_DEBUG"] == "1" {
                diagConfig.debugMode = true
            }
            let manager = DiarizerManager(config: diagConfig)
            manager.initialize(models: models)

            let inferStart = Date()
            let result = try manager.performCompleteDiarization(samples, sampleRate: 16000)
            let inferWallMs = Date().timeIntervalSince(inferStart) * 1000.0
            let wasCancelled = cancelled
            resetCancel()

            let timings = result.timings
            let turns = result.segments.map { seg in
                DiarizedTurnPayload(
                    speakerId: seg.speakerId,
                    startSeconds: Double(seg.startTimeSeconds),
                    endSeconds: Double(seg.endTimeSeconds),
                    durationSeconds: Double(seg.durationSeconds),
                    qualityScore: Double(seg.qualityScore)
                )
            }
            let payload = DiarizePayload(
                audioDurationSeconds: audioDurationSeconds,
                audioSampleRateHz: 16000,
                audioChannels: 1,
                audioLoadMs: audioLoadMs,
                modelLoadMs: modelLoadMs,
                modelCompilationMs: timings != nil ? timings!.modelCompilationSeconds * 1000.0 : (models.compilationDuration * 1000.0),
                segmentationMs: (timings?.segmentationSeconds ?? 0.0) * 1000.0,
                embeddingExtractionMs: (timings?.embeddingExtractionSeconds ?? 0.0) * 1000.0,
                speakerClusteringMs: (timings?.speakerClusteringSeconds ?? 0.0) * 1000.0,
                postProcessingMs: (timings?.postProcessingSeconds ?? 0.0) * 1000.0,
                totalInferenceMs: timings != nil ? timings!.totalInferenceSeconds * 1000.0 : inferWallMs,
                totalProcessingMs: timings != nil ? timings!.totalProcessingSeconds * 1000.0 : inferWallMs,
                turns: turns,
                cancelled: wasCancelled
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
                diarize: payload,
                memory: SystemTelemetry.captureMemorySnapshot(includeXpcUnavailable: false),
                acceleration: accel
            )
        } catch {
            return errorResponse(
                id: request.id,
                code: "diarize_failed",
                message: "FluidAudio diarization failed: \(error.localizedDescription)",
                retryable: false,
                detail: String(describing: error),
                memory: SystemTelemetry.captureMemorySnapshot(includeXpcUnavailable: false)
            )
        }
        #else
        return errorResponse(
            id: request.id,
            code: "fluid_audio_unavailable",
            message: "FluidAudio framework is unavailable in this build.",
            retryable: false,
            memory: memoryBefore
        )
        #endif
    }

    private func resolveModelsDirectory(request: WorkerRequest) -> URL {
        if let dir = request.modelDirectory, !dir.isEmpty {
            return URL(fileURLWithPath: dir, isDirectory: true)
        }
        if let caches = FileManager.default.urls(for: .cachesDirectory, in: .userDomainMask).first {
            return caches.appendingPathComponent("Trackdub/models/fluid-audio", isDirectory: true)
        }
        return URL(fileURLWithPath: NSTemporaryDirectory(), isDirectory: true)
            .appendingPathComponent("trackdub-fluid-audio", isDirectory: true)
    }

    #if canImport(FluidAudio) && canImport(CoreML)
    private static func makeModelConfiguration(requestedAcceleration: String) -> MLModelConfiguration {
        let config = MLModelConfiguration()
        switch requestedAcceleration.lowercased() {
        case "ane", "npu":
            config.computeUnits = .cpuAndNeuralEngine
        case "gpu":
            config.computeUnits = .cpuAndGPU
        case "cpu":
            config.computeUnits = .cpuOnly
        default:
            config.computeUnits = .all
        }
        config.allowLowPrecisionAccumulationOnGPU = true
        return config
    }

    private func validateModelSet(bundles: [FluidAudioModelBundlePayload], modelsDir: URL) -> String? {
        guard bundles.count == Self.pinnedBundleNames.count,
              Set(bundles.map(\.bundleName)) == Set(Self.pinnedBundleNames) else {
            return "Incomplete FluidAudio cache in '\(modelsDir.path)': expected the two pinned legacy bundles."
        }
        var actual: [String: FluidAudioBundleFilePayload] = [:]
        for bundle in bundles {
            let prefix = bundle.bundlePath + "/"
            for file in bundle.files {
                guard file.path.hasPrefix(prefix) else { return "Invalid FluidAudio bundle file path." }
                let key = bundle.bundleName + "/" + String(file.path.dropFirst(prefix.count))
                guard actual.updateValue(file, forKey: key) == nil else { return "Duplicate FluidAudio bundle file." }
            }
        }
        guard actual.count == Self.pinnedFiles.count else { return "Unexpected FluidAudio bundle file count." }
        for expected in Self.pinnedFiles {
            guard let file = actual[expected.path], file.sizeBytes == expected.bytes,
                  file.sha256 == expected.sha256 else {
                return "FluidAudio pinned artifact integrity mismatch: \(expected.path)."
            }
        }
        return nil
    }

    private func pinnedDirectory(in root: URL) -> URL {
        root.appendingPathComponent("pinned-\(AppleWorkerConstants.fluidAudioModelRevision)", isDirectory: true)
    }

    private func acquirePinnedFiles(in directory: URL, cacheRoot: URL, maxCacheBytes: UInt64) async throws {
        let manager = FileManager.default
        for expected in Self.pinnedFiles {
            if cancelled { throw CancellationError() }
            let destination = directory.appendingPathComponent(expected.path)
            if manager.fileExists(atPath: destination.path) {
                guard sha256Hex(ofFileAt: destination) == expected.sha256 else {
                    throw NSError(domain: "TrackdubFluidAudio", code: 2, userInfo: [NSLocalizedDescriptionKey:
                        "Existing pinned asset does not match: \(expected.path). Preserve the cache for inspection."])
                }
                continue
            }
            let usedBytes = directorySizeBytes(cacheRoot)
            guard usedBytes <= maxCacheBytes,
                  expected.bytes <= maxCacheBytes - usedBytes else {
                throw NSError(domain: "TrackdubFluidAudio", code: 3, userInfo: [NSLocalizedDescriptionKey: "FluidAudio cache limit exceeded."])
            }
            guard let url = URL(string: "https://huggingface.co/\(AppleWorkerConstants.fluidAudioModelRepo)/resolve/\(AppleWorkerConstants.fluidAudioModelRevision)/\(expected.path)") else {
                throw NSError(domain: "TrackdubFluidAudio", code: 5, userInfo: [NSLocalizedDescriptionKey: "Invalid pinned asset URL."])
            }
            let (data, response) = try await URLSession.shared.data(from: url)
            guard let http = response as? HTTPURLResponse, (200..<300).contains(http.statusCode),
                  UInt64(data.count) == expected.bytes,
                  SHA256.hash(data: data).map({ String(format: "%02x", $0) }).joined() == expected.sha256 else {
                throw NSError(domain: "TrackdubFluidAudio", code: 4, userInfo: [NSLocalizedDescriptionKey: "Pinned FluidAudio download failed integrity verification: \(expected.path)."])
            }
            try manager.createDirectory(at: destination.deletingLastPathComponent(), withIntermediateDirectories: true)
            try data.write(to: destination, options: .atomic)
        }
        try await ensurePinnedNotice(in: directory, cacheRoot: cacheRoot, maxCacheBytes: maxCacheBytes)
    }

    private static let pinnedNoticeSha256 = "0964a66893fa5c3a574758257d30d2944669f44eeed5784b30ec3bab902012b3"
    private static let previousPinnedNoticeSha256 = "d8e53d399c5345cabc4763732ba096e7e18ff42c861d57b73edb73b0c9ce9356"
    private static let bytesPerGiB = 1_073_741_824.0

    /// Convert a request cache cap to bytes without trapping. `UInt64(Double)` traps when the
    /// byte count is NaN, infinite, or outside `UInt64`.
    private static func resolvedCacheLimit(_ requestedGb: Double?) -> (gb: Double, bytes: UInt64)? {
        let maxCacheGb = max(0.5, requestedGb ?? 2.0)
        guard maxCacheGb.isFinite else {
            return nil
        }
        let bytes = maxCacheGb * bytesPerGiB
        // 2^64 is exactly representable; UInt64.max is not. Reject anything that cannot convert.
        guard bytes.isFinite, bytes >= 0, bytes < 0x1p64 else {
            return nil
        }
        return (maxCacheGb, UInt64(bytes))
    }

    private func validatePinnedNotice(bundlePaths: [String]) -> String? {
        guard let firstBundle = bundlePaths.first else {
            return "Missing FluidAudio bundles for license notice validation."
        }
        let noticeDirectory = URL(fileURLWithPath: firstBundle).deletingLastPathComponent()
        let notice = noticeDirectory.appendingPathComponent("NOTICE.md")
        guard FileManager.default.fileExists(atPath: notice.path) else {
            return "Missing FluidAudio license notice (NOTICE.md)."
        }
        let noticeSha256 = sha256Hex(ofFileAt: notice)
        if noticeSha256 == Self.previousPinnedNoticeSha256 {
            return "Existing FluidAudio NOTICE.md is the previous pinned license notice and must be upgraded."
        }
        guard noticeSha256 == Self.pinnedNoticeSha256 else {
            return "Existing FluidAudio NOTICE.md is not the pinned license notice."
        }
        return nil
    }

    /// Preserve the exact clarifying upstream notice (including the segmentation MIT
    /// permission notice and embedding attribution) beside the licensed assets. Downloads and
    /// verifies it on first install and re-validates any existing copy on every call.
    private func ensurePinnedNotice(in directory: URL, cacheRoot: URL, maxCacheBytes: UInt64) async throws {
        let manager = FileManager.default
        let notice = directory.appendingPathComponent("NOTICE.md")
        if manager.fileExists(atPath: notice.path) {
            let existingSha256 = sha256Hex(ofFileAt: notice)
            if existingSha256 == Self.pinnedNoticeSha256 {
                return
            }
            // Replace only the previously accepted pin. Unknown NOTICE.md files stay untouched.
            guard existingSha256 == Self.previousPinnedNoticeSha256 else {
                throw NSError(domain: "TrackdubFluidAudio", code: 6, userInfo: [NSLocalizedDescriptionKey: "Existing FluidAudio NOTICE.md is not the pinned license notice."])
            }
        }
        guard let url = URL(string: "https://huggingface.co/\(AppleWorkerConstants.fluidAudioModelRepo)/resolve/\(AppleWorkerConstants.fluidAudioModelRevision)/NOTICE.md") else {
            throw NSError(domain: "TrackdubFluidAudio", code: 7, userInfo: [NSLocalizedDescriptionKey: "Invalid FluidAudio notice URL."])
        }
        let (data, response) = try await URLSession.shared.data(from: url)
        let usedBytes = directorySizeBytes(cacheRoot)
        guard let http = response as? HTTPURLResponse, (200..<300).contains(http.statusCode),
              usedBytes <= maxCacheBytes, UInt64(data.count) <= maxCacheBytes - usedBytes,
              SHA256.hash(data: data).map({ String(format: "%02x", $0) }).joined() == Self.pinnedNoticeSha256 else {
            throw NSError(domain: "TrackdubFluidAudio", code: 8, userInfo: [NSLocalizedDescriptionKey: "FluidAudio license notice verification failed."])
        }
        try data.write(to: notice, options: .atomic)
    }

    private func inspectCompilePlanCached(
        bundlePaths: [String],
        requestedAcceleration: String
    ) async -> WorkerAccelerationEvidence {
        let cacheKey = "\(requestedAcceleration.lowercased())|\(bundlePaths.joined(separator: ";"))"
        if let cached = cachedCompilePlans[cacheKey] {
            return cached
        }
        let result = await inspectCompilePlan(
            bundlePaths: bundlePaths,
            requestedAcceleration: requestedAcceleration
        )
        if !bundlePaths.isEmpty {
            cachedCompilePlans[cacheKey] = result
        }
        return result
    }

    private func inspectCompilePlan(
        bundlePaths: [String],
        requestedAcceleration: String
    ) async -> WorkerAccelerationEvidence {
        guard !bundlePaths.isEmpty else {
            return WorkerAccelerationEvidence(
                requested: requestedAcceleration,
                planned: nil,
                verified: nil,
                verificationLevel: "Unverified",
                detail: "No CoreML bundles present to inspect MLComputePlan."
            )
        }

        if #available(macOS 14.4, *) {
            var hasAne = false
            var hasGpu = false
            var hasCpu = false
            for path in bundlePaths {
                let url = URL(fileURLWithPath: path, isDirectory: true)
                let loopConfig = Self.makeModelConfiguration(requestedAcceleration: requestedAcceleration)
                if let plan = try? await MLComputePlan.load(contentsOf: url, configuration: loopConfig) {
                    if case .program(let program) = plan.modelStructure {
                        for fn in program.functions.values {
                            for op in fn.block.operations {
                                if let usage = plan.deviceUsage(for: op) {
                                    for dev in usage.supported {
                                        switch dev {
                                        case .neuralEngine: hasAne = true
                                        case .gpu: hasGpu = true
                                        case .cpu: hasCpu = true
                                        @unknown default: break
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            var parts: [String] = []
            if hasAne { parts.append("ane") }
            if hasGpu { parts.append("gpu") }
            if hasCpu { parts.append("cpu") }
            let planned = parts.isEmpty ? nil : parts.joined(separator: "+")
            return WorkerAccelerationEvidence(
                requested: requestedAcceleration,
                planned: planned,
                verified: nil,
                verificationLevel: planned == nil ? "Unverified" : "CompilePlanOnly",
                detail: planned == nil
                    ? "MLComputePlan inspection returned no device usage; runtime execution is unverified."
                    : "MLComputePlan reported supported devices (\(planned ?? "unknown")); runtime execution dispatch is unverified."
            )
        }

        return WorkerAccelerationEvidence(
            requested: requestedAcceleration,
            planned: nil,
            verified: nil,
            verificationLevel: "Unverified",
            detail: "MLComputePlan requires macOS 14.4+; runtime execution is unverified."
        )
    }

    private func findModelBundlePaths(in root: URL) -> [String] {
        // Never select similarly named models from arbitrary subdirectories. Existing legacy
        // caches can still be used, but only if their exact files verify in validateModelSet.
        let candidates = [pinnedDirectory(in: root), root.appendingPathComponent("diarizer", isDirectory: true), root]
        var firstRejectedPaths: [String] = []
        for directory in candidates {
            let paths = Self.pinnedBundleNames.map { directory.appendingPathComponent($0, isDirectory: true).path }
                .filter { FileManager.default.fileExists(atPath: $0) }
            guard !paths.isEmpty else { continue }
            if firstRejectedPaths.isEmpty {
                firstRejectedPaths = paths
            }
            guard paths.count == Self.pinnedBundleNames.count else { continue }

            let bundles = paths.map { inspectBundle(at: URL(fileURLWithPath: $0, isDirectory: true)) }
            if validateModelSet(bundles: bundles, modelsDir: root) == nil {
                return paths
            }
        }
        // Keep a rejected set available so callers can report an incomplete cache; they validate
        // it again before use, and the rejected files remain in place for inspection.
        return firstRejectedPaths
    }

    private func inspectBundle(at bundleURL: URL) -> FluidAudioModelBundlePayload {
        var files: [FluidAudioBundleFilePayload] = []
        var totalBytes: UInt64 = 0
        if let enumerator = FileManager.default.enumerator(
            at: bundleURL,
            includingPropertiesForKeys: [.isRegularFileKey, .fileSizeKey]
        ) {
            for case let fileURL as URL in enumerator {
                guard let vals = try? fileURL.resourceValues(forKeys: [.isRegularFileKey, .fileSizeKey]),
                      vals.isRegularFile == true else {
                    continue
                }
                let size = UInt64(max(0, vals.fileSize ?? 0))
                totalBytes += size
                files.append(FluidAudioBundleFilePayload(
                    path: fileURL.path,
                    sizeBytes: size,
                    sha256: sha256Hex(ofFileAt: fileURL)
                ))
            }
        }
        files.sort { $0.path < $1.path }
        return FluidAudioModelBundlePayload(
            bundleName: bundleURL.lastPathComponent,
            bundlePath: bundleURL.path,
            totalBytes: totalBytes,
            fileCount: files.count,
            files: files
        )
    }

    private func sha256Hex(ofFileAt url: URL) -> String? {
        guard let handle = try? FileHandle(forReadingFrom: url) else { return nil }
        defer { try? handle.close() }
        var hasher = SHA256()
        let chunkSize = 64 * 1024
        while true {
            guard let chunk = try? handle.read(upToCount: chunkSize), !chunk.isEmpty else {
                break
            }
            hasher.update(data: chunk)
        }
        let digest = hasher.finalize()
        return digest.map { String(format: "%02x", $0) }.joined()
    }

    private func directorySizeBytes(_ root: URL) -> UInt64 {
        guard let enumerator = FileManager.default.enumerator(
            at: root,
            includingPropertiesForKeys: [.isRegularFileKey, .fileSizeKey]
        ) else {
            return 0
        }
        var total: UInt64 = 0
        for case let fileURL as URL in enumerator {
            guard let vals = try? fileURL.resourceValues(forKeys: [.isRegularFileKey, .fileSizeKey]),
                  vals.isRegularFile == true else {
                continue
            }
            total += UInt64(max(0, vals.fileSize ?? 0))
        }
        return total
    }
    #endif

    private func errorResponse(
        id: String?,
        code: String,
        message: String,
        retryable: Bool,
        detail: String? = nil,
        memory: WorkerMemorySnapshot? = nil
    ) -> WorkerResponse {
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
            diarize: nil,
            memory: memory,
            acceleration: nil
        )
    }
}
