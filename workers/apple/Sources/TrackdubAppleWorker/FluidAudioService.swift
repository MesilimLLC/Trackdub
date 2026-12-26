import Foundation
#if canImport(CoreML)
import CoreML
#endif
#if canImport(CryptoKit)
import CryptoKit
#endif
#if canImport(FluidAudio)
import FluidAudio
#endif

actor FluidAudioService {
    private static let minimumAudioDurationSeconds = 0.5
    private static let excludedModelTokens = ["campplus"]

    private var cancelled = false
    #if canImport(FluidAudio) && canImport(CoreML)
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
        let isInstalled = validationError == nil
        let installStatus = bundles.isEmpty ? "not_installed" : (isInstalled ? "installed" : "incomplete")
        let config = makeModelConfiguration(requestedAcceleration: requestedAccel)
        let accel = await inspectCompilePlanCached(
            bundlePaths: bundlePaths,
            configuration: config,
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
        let maxCacheGb = max(0.5, request.maxCacheGb ?? 2.0)
        let existingBytes = directorySizeBytes(modelsDir)
        let maxCacheBytes = UInt64(maxCacheGb * 1_073_741_824.0)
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
        let cacheHit = !preExistingBundles.isEmpty
        let config = makeModelConfiguration(requestedAcceleration: requestedAccel)
        do {
            try FileManager.default.createDirectory(at: modelsDir, withIntermediateDirectories: true)
            let diarizerDir = modelsDir.appendingPathComponent("diarizer", isDirectory: true)
            let start = Date()
            let models = try await DiarizerModels.download(to: diarizerDir, configuration: config)
            let downloadMs = Date().timeIntervalSince(start) * 1000.0
            let bundlePaths = findModelBundlePaths(in: modelsDir)
            let bundles = bundlePaths.map { inspectBundle(at: URL(fileURLWithPath: $0, isDirectory: true)) }
            let accel = await inspectCompilePlanCached(
                bundlePaths: bundlePaths,
                configuration: config,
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
        if let incompleteReason = validateModelSet(bundles: inspectedBundles, modelsDir: modelsDir) {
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

        let config = makeModelConfiguration(requestedAcceleration: requestedAccel)
        let accel = await inspectCompilePlanCached(
            bundlePaths: bundlePaths,
            configuration: config,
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
    private func makeModelConfiguration(requestedAcceleration: String) -> MLModelConfiguration {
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
        guard !bundles.isEmpty else {
            return "FluidAudio CoreML model bundles not found in '\(modelsDir.path)'."
        }
        let names = Set(bundles.map(\.bundleName))
        let hasSegmentation = names.contains("pyannote_segmentation.mlmodelc")
        let hasEmbedding = names.contains("wespeaker_v2.mlmodelc")
        if !hasSegmentation || !hasEmbedding {
            return "Incomplete FluidAudio diarization model cache in '\(modelsDir.path)': expected both 'pyannote_segmentation.mlmodelc' and 'wespeaker_v2.mlmodelc' bundles."
        }
        if bundles.contains(where: { $0.fileCount == 0 || $0.totalBytes == 0 }) {
            return "One or more FluidAudio CoreML model bundles in '\(modelsDir.path)' are empty or corrupt."
        }
        return nil
    }

    private func inspectCompilePlanCached(
        bundlePaths: [String],
        configuration: MLModelConfiguration,
        requestedAcceleration: String
    ) async -> WorkerAccelerationEvidence {
        let cacheKey = "\(requestedAcceleration.lowercased())|\(bundlePaths.joined(separator: ";"))"
        if let cached = cachedCompilePlans[cacheKey] {
            return cached
        }
        let result = await inspectCompilePlan(
            bundlePaths: bundlePaths,
            configuration: configuration,
            requestedAcceleration: requestedAcceleration
        )
        if !bundlePaths.isEmpty {
            cachedCompilePlans[cacheKey] = result
        }
        return result
    }

    private func inspectCompilePlan(
        bundlePaths: [String],
        configuration: MLModelConfiguration,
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
                if let plan = try? await MLComputePlan.load(contentsOf: url, configuration: configuration) {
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
        guard let enumerator = FileManager.default.enumerator(
            at: root,
            includingPropertiesForKeys: [.isDirectoryKey]
        ) else {
            return []
        }
        var bundles: Set<String> = []
        for case let item as URL in enumerator {
            let path = item.path
            let lower = path.lowercased()
            if Self.excludedModelTokens.contains(where: { lower.contains($0) }) {
                continue
            }
            if path.hasSuffix(".mlmodelc") {
                bundles.insert(path)
                enumerator.skipDescendants()
            }
        }
        return bundles.sorted()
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
