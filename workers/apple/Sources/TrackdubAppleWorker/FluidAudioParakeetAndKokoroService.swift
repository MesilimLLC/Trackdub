import Foundation
@preconcurrency import AVFoundation
#if canImport(CoreML)
@preconcurrency import CoreML
#endif
#if canImport(FluidAudio)
import FluidAudio
#endif

#if canImport(FluidAudio)
/// Groups backend word timings into phrase-level transcript segments for the Parakeet
/// worker. Segment boundaries come only from the backend's own word start/end times: a
/// new segment starts after sentence-terminal punctuation, after a pause longer than
/// `pauseThresholdSeconds`, or once the current segment reaches `maxDurationSeconds`.
/// When the backend produced no usable word timings, the caller falls back to a single
/// file-wide segment instead of inventing timing data.
enum ParakeetTimedSegmentBuilder {
    static let pauseThresholdSeconds = 0.7
    static let maxDurationSeconds = 12.0

    static func buildSegments(
        from words: [WordTiming],
        fallbackText: String,
        audioDurationSeconds: Double
    ) -> [TranscriptSegmentPayload] {
        let fallback = TranscriptSegmentPayload(
            startSeconds: 0.0,
            endSeconds: max(0.0, audioDurationSeconds),
            text: fallbackText,
            isFinal: true,
            alternativeCount: 1
        )
        guard !words.isEmpty else { return [fallback] }

        var segments: [TranscriptSegmentPayload] = []
        var current: [WordTiming] = []

        func flush() {
            guard let first = current.first, let last = current.last else { return }
            let text = current.map { $0.word }.joined(separator: " ").trimmingCharacters(in: .whitespacesAndNewlines)
            current = []
            guard !text.isEmpty else { return }
            segments.append(TranscriptSegmentPayload(
                startSeconds: max(0.0, first.startTime),
                endSeconds: max(first.startTime, last.endTime),
                text: text,
                isFinal: true,
                alternativeCount: 1
            ))
        }

        for word in words {
            if let previous = current.last, let first = current.first {
                let gap = word.startTime - previous.endTime
                let duration = word.endTime - first.startTime
                let sentenceEnd = previous.word.last.map { ".!?\u{2026}".contains($0) } ?? false
                if gap > pauseThresholdSeconds || duration > maxDurationSeconds || sentenceEnd {
                    flush()
                }
            }
            current.append(word)
        }
        flush()

        return segments.isEmpty ? [fallback] : segments
    }
}
#endif

actor FluidAudioParakeetService {
    private var cancelled = false
    #if canImport(FluidAudio) && canImport(CoreML)
    private var cachedCompilePlans: [String: WorkerAccelerationEvidence] = [:]
    private var cachedManager: (key: String, manager: AsrManager)?
    #endif

    func requestCancel() {
        cancelled = true
    }

    func resetCancel() {
        cancelled = false
    }

    func handle(_ request: WorkerRequest) async -> WorkerResponse {
        resetCancel()
        if let fakeMode = ProcessInfo.processInfo.environment["TRACKDUB_APPLE_WORKER_FAKE_MODE"], !fakeMode.isEmpty {
            return handleFakeMode(request, mode: fakeMode)
        }

        switch request.command.lowercased() {
        case "probe":
            return await handleProbe(request)
        case "acquire":
            return await handleAcquire(request)
        case "transcribe":
            return await handleTranscribe(request)
        default:
            return errorResponse(
                id: request.id,
                code: "unsupported_command",
                message: "Unsupported FluidAudio Parakeet worker command '\(request.command)'."
            )
        }
    }

    private func handleFakeMode(_ request: WorkerRequest, mode: String) -> WorkerResponse {
        let requestedAccel = request.requestedAcceleration ?? "automatic"
        let modelsDir = resolveModelsDirectory(request: request)
        let memory = SystemTelemetry.captureMemorySnapshot(includeXpcUnavailable: false, includeAnedUnavailable: true)
        let accel = WorkerAccelerationEvidence(
            requested: requestedAccel,
            planned: "compile_plan_only_fake",
            verified: nil,
            verificationLevel: "CompilePlanOnly",
            detail: "Fake hosted-packaging mode (\(mode)); runtime acceleration is unverified."
        )
        let metadata = FluidAudioModelMetadata(
            modelRepo: AppleWorkerConstants.fluidAudioParakeetModelRepo,
            modelRevision: "v3",
            packageRevision: AppleWorkerConstants.fluidAudioPackageRevision,
            modelsDirectory: modelsDir.path,
            installStatus: request.command.lowercased() == "acquire" ? "installed" : "not_installed",
            downloadDurationMs: request.command.lowercased() == "acquire" ? 1.0 : nil,
            compilationDurationMs: request.command.lowercased() == "acquire" ? 1.0 : nil,
            cacheHit: false,
            excludedModels: [],
            bundles: []
        )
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
                    engineFamily: AppleWorkerConstants.fluidAudioParakeetEngineFamily,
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
                    engineFamily: AppleWorkerConstants.fluidAudioParakeetEngineFamily,
                    asset: nil,
                    fluidAudioModels: metadata
                ),
                transcribe: nil,
                memory: memory,
                acceleration: accel
            )
        default:
            return errorResponse(
                id: request.id,
                code: "hosted_packaging_only",
                message: "Real FluidAudio Parakeet transcription is disabled in TRACKDUB_APPLE_WORKER_FAKE_MODE."
            )
        }
    }

    private func resolveModelsDirectory(request: WorkerRequest) -> URL {
        if let dir = request.modelDirectory, !dir.isEmpty {
            return URL(fileURLWithPath: dir, isDirectory: true)
        }
        if let caches = FileManager.default.urls(for: .cachesDirectory, in: .userDomainMask).first {
            return caches.appendingPathComponent("Trackdub/models/fluid-audio-parakeet", isDirectory: true)
        }
        return URL(fileURLWithPath: NSTemporaryDirectory(), isDirectory: true)
            .appendingPathComponent("trackdub-fluid-audio-parakeet", isDirectory: true)
    }

    private func targetRepoDirectory(from baseDir: URL) -> URL {
        baseDir.appendingPathComponent("parakeet-tdt-0.6b-v3-coreml", isDirectory: true)
    }

    /// Removes only the entries inside `directory` that this attempt added (those not in
    /// `preExistingEntries`). When the directory itself did not exist before the attempt,
    /// it is removed once nothing pre-existing remains inside it. Pre-existing files -
    /// including valid bundles left by an earlier interrupted download - are never deleted.
    private func rollbackNewEntries(in directory: URL, preExisting: [URL], directoryExisted: Bool) {
        guard let entries = try? FileManager.default.contentsOfDirectory(at: directory, includingPropertiesForKeys: nil) else { return }
        let preExistingPaths = Set(preExisting.map { $0.path })
        for entry in entries where !preExistingPaths.contains(entry.path) {
            try? FileManager.default.removeItem(at: entry)
        }
        if !directoryExisted,
           (try? FileManager.default.contentsOfDirectory(at: directory, includingPropertiesForKeys: nil))?.isEmpty == true {
            try? FileManager.default.removeItem(at: directory)
        }
    }

    private func handleProbe(_ request: WorkerRequest) async -> WorkerResponse {
        let requestedAccel = request.requestedAcceleration ?? "automatic"
        let baseDir = resolveModelsDirectory(request: request)
        #if canImport(FluidAudio) && canImport(CoreML)
        let bundlePaths = SystemTelemetry.findCoreMlBundlePaths(in: baseDir)
        let bundles = bundlePaths.map { SystemTelemetry.inspectBundle(at: URL(fileURLWithPath: $0, isDirectory: true), includeFileSha256: false) }
        let folderBytes = SystemTelemetry.directorySizeBytes(baseDir)
        let memory = SystemTelemetry.captureMemorySnapshot(
            includeXpcUnavailable: false,
            includeAnedUnavailable: true,
            modelFolderBytes: folderBytes > 0 ? folderBytes : nil
        )
        // Readiness requires the complete load-ready asset set (models + vocabulary), not
        // a bundle count: an interrupted download that left three non-empty bundles behind
        // must report incomplete. AsrModels.modelsExist rejects partial weights and checks
        // the vocabulary file as well.
        let targetDir = targetRepoDirectory(from: baseDir)
        let modelsReady = AsrModels.modelsExist(at: targetDir, version: .v3)
        let isReady = modelsReady
        let status = modelsReady ? "installed" : (bundles.isEmpty ? "not_installed" : "incomplete")
        let accel = await inspectCompilePlanCached(bundlePaths: bundlePaths, requestedAcceleration: requestedAccel)
        let metadata = FluidAudioModelMetadata(
            modelRepo: AppleWorkerConstants.fluidAudioParakeetModelRepo,
            modelRevision: "v3",
            packageRevision: AppleWorkerConstants.fluidAudioPackageRevision,
            modelsDirectory: baseDir.path,
            installStatus: status,
            downloadDurationMs: nil,
            compilationDurationMs: nil,
            cacheHit: isReady,
            excludedModels: [],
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
                engineFamily: AppleWorkerConstants.fluidAudioParakeetEngineFamily,
                osVersion: SystemTelemetry.osVersionString(),
                osBuild: SystemTelemetry.osBuild(),
                chipModel: SystemTelemetry.chipModel(),
                reason: isReady ? "FluidAudio Parakeet TDT 0.6B v3 model set complete (models + vocabulary)." : "FluidAudio Parakeet CoreML model set status: \(status) (complete models + vocabulary required; run acquire to repair).",
                asset: nil,
                fluidAudioModels: metadata
            ),
            acquire: nil,
            transcribe: nil,
            memory: memory,
            acceleration: accel
        )
        #else
        return errorResponse(id: request.id, code: "fluid_audio_unavailable", message: "FluidAudio framework is unavailable.")
        #endif
    }

    private func handleAcquire(_ request: WorkerRequest) async -> WorkerResponse {
        let requestedAccel = request.requestedAcceleration ?? "automatic"
        let baseDir = resolveModelsDirectory(request: request)
        #if canImport(FluidAudio) && canImport(CoreML)
        let maxCacheGb = max(0.5, request.maxCacheGb ?? 4.0)
        let existingBytes = SystemTelemetry.directorySizeBytes(baseDir)
        if existingBytes > UInt64(maxCacheGb * 1_073_741_824.0) {
            return errorResponse(
                id: request.id,
                code: "cache_cap_exceeded",
                message: "FluidAudio Parakeet cache directory exceeds maxCacheGb (\(maxCacheGb) GiB)."
            )
        }
        let targetDir = targetRepoDirectory(from: baseDir)
        let cacheHit = AsrModels.modelsExist(at: targetDir, version: .v3)
        // Snapshot the repo directory so a rollback removes only entries this attempt
        // added; pre-existing files (including valid bundles left by an earlier
        // interrupted download) are preserved.
        let targetDirExisted = FileManager.default.fileExists(atPath: targetDir.path)
        let preExistingTargetEntries = (try? FileManager.default.contentsOfDirectory(at: targetDir, includingPropertiesForKeys: nil)) ?? []
        do {
            try FileManager.default.createDirectory(at: targetDir, withIntermediateDirectories: true)
            let config = SystemTelemetry.makeModelConfiguration(requestedAcceleration: requestedAccel)
            let start = Date()
            _ = try await AsrModels.download(
                to: targetDir,
                version: .v3,
                encoderComputeUnits: config.computeUnits
            )
            let downloadMs = Date().timeIntervalSince(start) * 1000.0
            let bundlePaths = SystemTelemetry.findCoreMlBundlePaths(in: baseDir)
            let bundles = bundlePaths.map { SystemTelemetry.inspectBundle(at: URL(fileURLWithPath: $0, isDirectory: true), includeFileSha256: true) }
            let folderBytes = SystemTelemetry.directorySizeBytes(baseDir)
            // Post-download cap enforcement: the pre-check only measured existing bytes, so
            // an acquisition that grew the cache past maxCacheGb must fail here instead of
            // reporting success. The rollback removes only the entries this attempt added;
            // pre-existing models and unrelated files are never removed. Concurrent
            // processes can still transiently exceed the cap between their own pre-check
            // and this measurement.
            if folderBytes > UInt64(maxCacheGb * 1_073_741_824.0) {
                if !cacheHit {
                    rollbackNewEntries(in: targetDir, preExisting: preExistingTargetEntries, directoryExisted: targetDirExisted)
                }
                return errorResponse(
                    id: request.id,
                    code: "cache_cap_exceeded",
                    message: "FluidAudio Parakeet acquisition grew the cache to \(folderBytes) bytes, exceeding maxCacheGb (\(maxCacheGb) GiB).",
                    retryable: false,
                    detail: "cacheHit=\(cacheHit) targetDir='\(targetDir.path)'"
                )
            }
            let accel = await inspectCompilePlanCached(bundlePaths: bundlePaths, requestedAcceleration: requestedAccel)
            let metadata = FluidAudioModelMetadata(
                modelRepo: AppleWorkerConstants.fluidAudioParakeetModelRepo,
                modelRevision: "v3",
                packageRevision: AppleWorkerConstants.fluidAudioPackageRevision,
                modelsDirectory: baseDir.path,
                installStatus: "installed",
                downloadDurationMs: downloadMs,
                compilationDurationMs: nil,
                cacheHit: cacheHit,
                excludedModels: [],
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
                    engineFamily: AppleWorkerConstants.fluidAudioParakeetEngineFamily,
                    asset: nil,
                    fluidAudioModels: metadata
                ),
                transcribe: nil,
                memory: SystemTelemetry.captureMemorySnapshot(
                    includeXpcUnavailable: false,
                    includeAnedUnavailable: true,
                    modelFolderBytes: folderBytes
                ),
                acceleration: accel
            )
        } catch {
            // Clean up partial downloads from this failed attempt so they neither waste
            // cache space nor resemble an installed model set. Only entries this attempt
            // added are removed, and only while the complete asset set is still missing;
            // pre-existing files are preserved.
            if !cacheHit, !AsrModels.modelsExist(at: targetDir, version: .v3) {
                rollbackNewEntries(in: targetDir, preExisting: preExistingTargetEntries, directoryExisted: targetDirExisted)
            }
            return errorResponse(
                id: request.id,
                code: "acquire_failed",
                message: "FluidAudio Parakeet acquisition failed: \(error.localizedDescription)",
                retryable: true,
                detail: String(describing: error)
            )
        }
        #else
        return errorResponse(id: request.id, code: "fluid_audio_unavailable", message: "FluidAudio framework is unavailable.")
        #endif
    }

    private func handleTranscribe(_ request: WorkerRequest) async -> WorkerResponse {
        let requestedAccel = request.requestedAcceleration ?? "automatic"
        guard let audioPath = request.audioPath, !audioPath.isEmpty else {
            return errorResponse(id: request.id, code: "missing_audio_path", message: "audioPath is required for transcribe.")
        }
        guard FileManager.default.fileExists(atPath: audioPath) else {
            return errorResponse(id: request.id, code: "audio_not_found", message: "Audio file not found: '\(audioPath)'.")
        }
        #if canImport(FluidAudio) && canImport(CoreML)
        let baseDir = resolveModelsDirectory(request: request)
        let targetDir = targetRepoDirectory(from: baseDir)
        let bundlePaths = SystemTelemetry.findCoreMlBundlePaths(in: baseDir)
        if !AsrModels.modelsExist(at: targetDir, version: .v3) {
            return errorResponse(
                id: request.id,
                code: "missing_models",
                message: "FluidAudio Parakeet model set is not completely installed in '\(targetDir.path)' (models + vocabulary required). Run acquire first."
            )
        }
        let audioUrl = URL(fileURLWithPath: audioPath)
        let audioDurationSeconds: Double
        let sampleRateHz: Int
        let channels: Int
        do {
            let file = try AVAudioFile(forReading: audioUrl)
            sampleRateHz = Int(file.processingFormat.sampleRate.rounded())
            channels = Int(file.processingFormat.channelCount)
            audioDurationSeconds = sampleRateHz > 0 ? Double(file.length) / file.processingFormat.sampleRate : 0.0
        } catch {
            return errorResponse(
                id: request.id,
                code: "invalid_audio",
                message: "Failed to read audio file header: \(error.localizedDescription)",
                detail: String(describing: error)
            )
        }

        if cancelled {
            return errorResponse(id: request.id, code: "cancelled", message: "Parakeet transcription cancelled before load.", retryable: true)
        }

        let accel = await inspectCompilePlanCached(bundlePaths: bundlePaths, requestedAcceleration: requestedAccel)
        do {
            let cacheKey = "\(targetDir.path)|\(requestedAccel.lowercased())"
            let manager: AsrManager
            let prepareMs: Double
            if let cached = cachedManager, cached.key == cacheKey {
                manager = cached.manager
                prepareMs = 0.0
            } else {
                let t0 = Date()
                let config = SystemTelemetry.makeModelConfiguration(requestedAcceleration: requestedAccel)
                let loadRoot = FileManager.default.fileExists(atPath: targetDir.path) ? targetDir : baseDir
                let models = try await AsrModels.downloadAndLoad(
                    to: loadRoot,
                    configuration: config,
                    version: .v3,
                    encoderComputeUnits: config.computeUnits
                )
                let m = AsrManager(config: .default)
                try await m.loadModels(models)
                prepareMs = Date().timeIntervalSince(t0) * 1000.0
                cachedManager = (cacheKey, m)
                manager = m
            }

            let inferStart = Date()
            var state = TdtDecoderState.make(decoderLayers: await manager.decoderLayerCount)
            let result = try await manager.transcribe(audioUrl, decoderState: &state)
            let inferMs = Date().timeIntervalSince(inferStart) * 1000.0
            let wasCancelled = cancelled
            resetCancel()

            let trimmed = result.text.trimmingCharacters(in: .whitespacesAndNewlines)
            if (request.failOnEmptyFinal ?? true) && trimmed.isEmpty {
                return errorResponse(
                    id: request.id,
                    code: "empty_transcript",
                    message: "FluidAudio Parakeet returned an empty transcript."
                )
            }

            let finalSegments: [TranscriptSegmentPayload]
            if trimmed.isEmpty {
                finalSegments = []
            } else if let tokenTimings = result.tokenTimings, !tokenTimings.isEmpty {
                // Preserve the backend's real token timings: group them into words with
                // the SDK helper, then into phrase segments. Every segment boundary comes
                // from the backend's own timestamps; no timing data is synthesized.
                finalSegments = ParakeetTimedSegmentBuilder.buildSegments(
                    from: buildWordTimings(from: tokenTimings),
                    fallbackText: trimmed,
                    audioDurationSeconds: audioDurationSeconds
                )
            } else {
                // The backend returned no token timings (legacy decode path): keep the
                // previous file-wide segment rather than inventing timing data.
                finalSegments = [
                    TranscriptSegmentPayload(
                        startSeconds: 0.0,
                        endSeconds: max(result.duration, audioDurationSeconds),
                        text: trimmed,
                        isFinal: true,
                        alternativeCount: 1
                    )
                ]
            }

            let folderBytes = SystemTelemetry.directorySizeBytes(baseDir)
            let payload = TranscribePayload(
                locale: request.locale ?? "en_US",
                audioDurationSeconds: audioDurationSeconds > 0 ? audioDurationSeconds : result.duration,
                audioSampleRateHz: sampleRateHz,
                audioChannels: channels,
                prepareToAnalyzeMs: prepareMs,
                analyzeSequenceMs: inferMs,
                finalizeMs: 0.0,
                totalInferenceMs: prepareMs + inferMs,
                finalSegments: finalSegments,
                volatileSegments: [],
                fullText: trimmed,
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
                transcribe: payload,
                memory: SystemTelemetry.captureMemorySnapshot(
                    includeXpcUnavailable: false,
                    includeAnedUnavailable: true,
                    modelFolderBytes: folderBytes
                ),
                acceleration: accel
            )
        } catch {
            return errorResponse(
                id: request.id,
                code: "transcribe_failed",
                message: "FluidAudio Parakeet transcription failed: \(error.localizedDescription)",
                detail: String(describing: error)
            )
        }
        #else
        return errorResponse(id: request.id, code: "fluid_audio_unavailable", message: "FluidAudio framework is unavailable.")
        #endif
    }

    #if canImport(CoreML)
    private func inspectCompilePlanCached(bundlePaths: [String], requestedAcceleration: String) async -> WorkerAccelerationEvidence {
        let key = "\(requestedAcceleration.lowercased())|\(bundlePaths.joined(separator: ";"))"
        if let cached = cachedCompilePlans[key] {
            return cached
        }
        let plan = await SystemTelemetry.inspectCoreMlComputePlan(bundlePaths: bundlePaths, requestedAcceleration: requestedAcceleration)
        if !bundlePaths.isEmpty {
            cachedCompilePlans[key] = plan
        }
        return plan
    }
    #endif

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
            memory: SystemTelemetry.captureMemorySnapshot(includeXpcUnavailable: false, includeAnedUnavailable: true),
            acceleration: nil
        )
    }
}

actor FluidAudioKokoroService {
    private var cancelled = false
    #if canImport(FluidAudio) && canImport(CoreML)
    private var cachedCompilePlans: [String: WorkerAccelerationEvidence] = [:]
    private var cachedManager: (key: String, manager: KokoroAneManager)?
    #endif

    func requestCancel() {
        cancelled = true
    }

    func resetCancel() {
        cancelled = false
    }

    func handle(_ request: WorkerRequest) async -> WorkerResponse {
        resetCancel()
        if let fakeMode = ProcessInfo.processInfo.environment["TRACKDUB_APPLE_WORKER_FAKE_MODE"], !fakeMode.isEmpty {
            return handleFakeMode(request, mode: fakeMode)
        }

        switch request.command.lowercased() {
        case "probe":
            return await handleProbe(request)
        case "acquire":
            return await handleAcquire(request)
        case "synthesize":
            return await handleSynthesize(request)
        default:
            return errorResponse(
                id: request.id,
                code: "unsupported_command",
                message: "Unsupported FluidAudio Kokoro worker command '\(request.command)'."
            )
        }
    }

    private func handleFakeMode(_ request: WorkerRequest, mode: String) -> WorkerResponse {
        let requestedAccel = request.requestedAcceleration ?? "automatic"
        let modelsDir = resolveModelsDirectory(request: request)
        let memory = SystemTelemetry.captureMemorySnapshot(includeXpcUnavailable: false, includeAnedUnavailable: true)
        let accel = WorkerAccelerationEvidence(
            requested: requestedAccel,
            planned: "compile_plan_only_fake",
            verified: nil,
            verificationLevel: "CompilePlanOnly",
            detail: "Fake hosted-packaging mode (\(mode)); runtime acceleration is unverified."
        )
        let metadata = FluidAudioModelMetadata(
            modelRepo: AppleWorkerConstants.fluidAudioKokoroModelRepo,
            modelRevision: "v3",
            packageRevision: AppleWorkerConstants.fluidAudioPackageRevision,
            modelsDirectory: modelsDir.path,
            installStatus: request.command.lowercased() == "acquire" ? "installed" : "not_installed",
            downloadDurationMs: request.command.lowercased() == "acquire" ? 1.0 : nil,
            compilationDurationMs: request.command.lowercased() == "acquire" ? 1.0 : nil,
            cacheHit: false,
            excludedModels: [],
            bundles: []
        )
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
                    engineFamily: AppleWorkerConstants.fluidAudioKokoroEngineFamily,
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
                    engineFamily: AppleWorkerConstants.fluidAudioKokoroEngineFamily,
                    asset: nil,
                    fluidAudioModels: metadata
                ),
                transcribe: nil,
                memory: memory,
                acceleration: accel
            )
        default:
            return errorResponse(
                id: request.id,
                code: "hosted_packaging_only",
                message: "Real FluidAudio Kokoro synthesis is disabled in TRACKDUB_APPLE_WORKER_FAKE_MODE."
            )
        }
    }

    private func resolveModelsDirectory(request: WorkerRequest) -> URL {
        if let dir = request.modelDirectory, !dir.isEmpty {
            return URL(fileURLWithPath: dir, isDirectory: true)
        }
        if let caches = FileManager.default.urls(for: .cachesDirectory, in: .userDomainMask).first {
            return caches.appendingPathComponent("Trackdub/models/fluid-audio-kokoro", isDirectory: true)
        }
        return URL(fileURLWithPath: NSTemporaryDirectory(), isDirectory: true)
            .appendingPathComponent("trackdub-fluid-audio-kokoro", isDirectory: true)
    }

    #if canImport(FluidAudio)
    private static func mapComputeUnits(_ requestedAcceleration: String) -> KokoroAneComputeUnits {
        switch requestedAcceleration.lowercased() {
        case "cpu":
            return .cpuOnly
        case "gpu":
            return .cpuAndGpu
        default:
            // `.default` selects OS-safe ANE routing (`.aneTailCpu` on macOS 27+, `.aneTailGpu` on macOS 26),
            // avoiding PostAlbert 48-token shape bug (#1200) on `.allAne`.
            return .default
        }
    }

    private static func mapVariant(locale: String?) -> KokoroAneVariant {
        let prefix = (locale ?? "en").lowercased().split(whereSeparator: { $0 == "-" || $0 == "_" }).first.map(String.init) ?? "en"
        switch prefix {
        case "es": return .spanish
        case "fr": return .french
        case "ja": return .japanese
        case "zh": return .mandarin
        default: return .english
        }
    }

    /// Recursively searches for a file whose path ends with the given suffix.
    private static func findFile(suffixing suffix: String, under root: URL) -> Bool {
        guard let enumerator = FileManager.default.enumerator(at: root, includingPropertiesForKeys: nil) else { return false }
        for case let url as URL in enumerator {
            if url.path.hasSuffix(suffix) { return true }
        }
        return false
    }
    #endif

    private func handleProbe(_ request: WorkerRequest) async -> WorkerResponse {
        let requestedAccel = request.requestedAcceleration ?? "automatic"
        let baseDir = resolveModelsDirectory(request: request)
        #if canImport(FluidAudio) && canImport(CoreML)
        let bundlePaths = SystemTelemetry.findCoreMlBundlePaths(in: baseDir)
        let bundles = bundlePaths.map { SystemTelemetry.inspectBundle(at: URL(fileURLWithPath: $0, isDirectory: true), includeFileSha256: false) }
        let folderBytes = SystemTelemetry.directorySizeBytes(baseDir)
        // Marker-asset readiness: a complete installation has the vocabulary, the
        // variant's default voice pack, and non-empty Core ML bundles. A single non-empty
        // bundle left behind by an interrupted download must not report ready. The pinned
        // SDK exposes no public disk-completeness API for the v3 manifest layout, so the
        // probe checks these marker assets; full per-file hash verification is enforced by
        // the SDK at acquire/load time (KokoroAneV3Assets.ensure), which also repairs
        // incomplete installs on the next acquire.
        let variant = Self.mapVariant(locale: request.locale)
        let vocabPresent = Self.findFile(suffixing: ModelNames.KokoroAne.vocab, under: baseDir)
        let voicePresent = Self.findFile(suffixing: "\(variant.defaultVoice).bin", under: baseDir)
        let bundlesReady = !bundles.isEmpty && !bundles.contains(where: { $0.fileCount == 0 || $0.totalBytes == 0 })
        let isReady = bundlesReady && vocabPresent && voicePresent
        let status = isReady ? "installed" : (bundles.isEmpty && !vocabPresent && !voicePresent ? "not_installed" : "incomplete")
        let accel = await inspectCompilePlanCached(bundlePaths: bundlePaths, requestedAcceleration: requestedAccel)
        let metadata = FluidAudioModelMetadata(
            modelRepo: AppleWorkerConstants.fluidAudioKokoroModelRepo,
            modelRevision: "v3",
            packageRevision: AppleWorkerConstants.fluidAudioPackageRevision,
            modelsDirectory: baseDir.path,
            installStatus: status,
            downloadDurationMs: nil,
            compilationDurationMs: nil,
            cacheHit: isReady,
            excludedModels: [],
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
                engineFamily: AppleWorkerConstants.fluidAudioKokoroEngineFamily,
                osVersion: SystemTelemetry.osVersionString(),
                osBuild: SystemTelemetry.osBuild(),
                chipModel: SystemTelemetry.chipModel(),
                reason: isReady ? "FluidAudio Kokoro 82M v3 assets present (bundles + vocabulary + default voice)." : "FluidAudio Kokoro CoreML assets status: \(status) (bundles + vocabulary + default voice required; run acquire to repair).",
                asset: nil,
                fluidAudioModels: metadata
            ),
            acquire: nil,
            transcribe: nil,
            memory: SystemTelemetry.captureMemorySnapshot(
                includeXpcUnavailable: false,
                includeAnedUnavailable: true,
                modelFolderBytes: folderBytes > 0 ? folderBytes : nil
            ),
            acceleration: accel
        )
        #else
        return errorResponse(id: request.id, code: "fluid_audio_unavailable", message: "FluidAudio framework is unavailable.")
        #endif
    }

    private func handleAcquire(_ request: WorkerRequest) async -> WorkerResponse {
        let requestedAccel = request.requestedAcceleration ?? "automatic"
        let baseDir = resolveModelsDirectory(request: request)
        #if canImport(FluidAudio) && canImport(CoreML)
        let maxCacheGb = max(0.5, request.maxCacheGb ?? 4.0)
        let existingBytes = SystemTelemetry.directorySizeBytes(baseDir)
        if existingBytes > UInt64(maxCacheGb * 1_073_741_824.0) {
            return errorResponse(
                id: request.id,
                code: "cache_cap_exceeded",
                message: "FluidAudio Kokoro cache directory exceeds maxCacheGb (\(maxCacheGb) GiB)."
            )
        }
        let variant = Self.mapVariant(locale: request.locale)
        let preExisting = SystemTelemetry.findCoreMlBundlePaths(in: baseDir)
        let cacheHit = !preExisting.isEmpty
            && Self.findFile(suffixing: ModelNames.KokoroAne.vocab, under: baseDir)
            && Self.findFile(suffixing: "\(variant.defaultVoice).bin", under: baseDir)
        // Snapshot the top-level entries so a cap rollback can remove only what this
        // acquisition added, never pre-existing or unrelated files.
        let entriesBefore = (try? FileManager.default.contentsOfDirectory(at: baseDir, includingPropertiesForKeys: nil)) ?? []
        do {
            try FileManager.default.createDirectory(at: baseDir, withIntermediateDirectories: true)
            let voice = (request.voiceId?.isEmpty == false) ? request.voiceId : nil
            let start = Date()
            let manager = KokoroAneManager(
                variant: variant,
                defaultVoice: voice,
                directory: baseDir,
                computeUnits: Self.mapComputeUnits(requestedAccel),
                version: .v3
            )
            try await manager.initialize()
            let initMs = Date().timeIntervalSince(start) * 1000.0
            let key = "\(baseDir.path)|\(variant)|\(requestedAccel.lowercased())"
            cachedManager = (key, manager)

            let bundlePaths = SystemTelemetry.findCoreMlBundlePaths(in: baseDir)
            let bundles = bundlePaths.map { SystemTelemetry.inspectBundle(at: URL(fileURLWithPath: $0, isDirectory: true), includeFileSha256: false) }
            let folderBytes = SystemTelemetry.directorySizeBytes(baseDir)
            // Post-download cap enforcement: the pre-check only measured existing bytes, so
            // an acquisition that grew the cache past maxCacheGb must fail here instead of
            // reporting success. Roll back only the top-level entries this call added;
            // pre-existing models and unrelated files are never removed. Concurrent
            // processes can still transiently exceed the cap between their pre-check and
            // this measurement.
            if folderBytes > UInt64(maxCacheGb * 1_073_741_824.0) {
                if !cacheHit,
                   let entriesAfter = try? FileManager.default.contentsOfDirectory(at: baseDir, includingPropertiesForKeys: nil) {
                    let beforePaths = Set(entriesBefore.map { $0.path })
                    for entry in entriesAfter where !beforePaths.contains(entry.path) {
                        try? FileManager.default.removeItem(at: entry)
                    }
                    cachedManager = nil
                }
                return errorResponse(
                    id: request.id,
                    code: "cache_cap_exceeded",
                    message: "FluidAudio Kokoro acquisition grew the cache to \(folderBytes) bytes, exceeding maxCacheGb (\(maxCacheGb) GiB).",
                    retryable: false,
                    detail: "cacheHit=\(cacheHit) variant=\(variant)"
                )
            }
            let accel = await inspectCompilePlanCached(bundlePaths: bundlePaths, requestedAcceleration: requestedAccel)
            let metadata = FluidAudioModelMetadata(
                modelRepo: AppleWorkerConstants.fluidAudioKokoroModelRepo,
                modelRevision: "v3",
                packageRevision: AppleWorkerConstants.fluidAudioPackageRevision,
                modelsDirectory: baseDir.path,
                installStatus: "installed",
                downloadDurationMs: initMs,
                compilationDurationMs: nil,
                cacheHit: cacheHit,
                excludedModels: [],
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
                    engineFamily: AppleWorkerConstants.fluidAudioKokoroEngineFamily,
                    asset: nil,
                    fluidAudioModels: metadata
                ),
                transcribe: nil,
                memory: SystemTelemetry.captureMemorySnapshot(
                    includeXpcUnavailable: false,
                    includeAnedUnavailable: true,
                    modelFolderBytes: folderBytes
                ),
                acceleration: accel
            )
        } catch {
            return errorResponse(
                id: request.id,
                code: "acquire_failed",
                message: "FluidAudio Kokoro acquisition failed: \(error.localizedDescription)",
                retryable: true,
                detail: String(describing: error)
            )
        }
        #else
        return errorResponse(id: request.id, code: "fluid_audio_unavailable", message: "FluidAudio framework is unavailable.")
        #endif
    }

    private func handleSynthesize(_ request: WorkerRequest) async -> WorkerResponse {
        let requestedAccel = request.requestedAcceleration ?? "automatic"
        guard let text = request.text?.trimmingCharacters(in: .whitespacesAndNewlines), !text.isEmpty else {
            return errorResponse(id: request.id, code: "missing_text", message: "Non-empty text is required for synthesize.")
        }
        guard let outputAudioPath = request.outputAudioPath, !outputAudioPath.isEmpty else {
            return errorResponse(id: request.id, code: "missing_output_path", message: "outputAudioPath is required for synthesize.")
        }
        #if canImport(FluidAudio) && canImport(CoreML)
        let baseDir = resolveModelsDirectory(request: request)
        let bundlePaths = SystemTelemetry.findCoreMlBundlePaths(in: baseDir)
        if bundlePaths.isEmpty {
            return errorResponse(
                id: request.id,
                code: "missing_models",
                message: "FluidAudio Kokoro CoreML bundles not found in '\(baseDir.path)'. Run acquire first."
            )
        }
        let accel = await inspectCompilePlanCached(bundlePaths: bundlePaths, requestedAcceleration: requestedAccel)
        do {
            let variant = Self.mapVariant(locale: request.targetLanguage ?? request.locale)
            let voice = (request.voiceId?.isEmpty == false) ? request.voiceId! : variant.defaultVoice
            let key = "\(baseDir.path)|\(variant)|\(requestedAccel.lowercased())"
            let manager: KokoroAneManager
            let loadMs: Double
            if let cached = cachedManager, cached.key == key {
                manager = cached.manager
                loadMs = 0.0
            } else {
                let t0 = Date()
                let m = KokoroAneManager(
                    variant: variant,
                    defaultVoice: voice,
                    directory: baseDir,
                    computeUnits: Self.mapComputeUnits(requestedAccel),
                    version: .v3
                )
                try await m.initialize()
                loadMs = Date().timeIntervalSince(t0) * 1000.0
                cachedManager = (key, m)
                manager = m
            }

            let speed = max(0.5, min(2.0, request.speed ?? 1.0))
            let inferStart = Date()
            let wavData = try await manager.synthesize(text: text, voice: voice, speed: speed)
            let inferMs = Date().timeIntervalSince(inferStart) * 1000.0
            let outUrl = URL(fileURLWithPath: outputAudioPath)
            try FileManager.default.createDirectory(at: outUrl.deletingLastPathComponent(), withIntermediateDirectories: true)
            try wavData.write(to: outUrl, options: .atomic)

            let audioFile = try AVAudioFile(forReading: outUrl)
            let sampleRate = Int(audioFile.processingFormat.sampleRate.rounded())
            let durationSamples = Int(audioFile.length)
            let durationSec = sampleRate > 0 ? Double(durationSamples) / Double(sampleRate) : 0.0
            let wasCancelled = cancelled
            resetCancel()

            let folderBytes = SystemTelemetry.directorySizeBytes(baseDir)
            let payload = SynthesizePayload(
                modelId: AppleWorkerConstants.fluidAudioKokoroModelRepo,
                voiceId: voice,
                outputAudioPath: outUrl.path,
                outputWavBytes: wavData.count,
                sampleRateHz: sampleRate,
                durationSamples: durationSamples,
                audioDurationSeconds: durationSec,
                modelLoadMs: loadMs,
                totalInferenceMs: inferMs,
                metalCacheCleared: false,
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
                synthesize: payload,
                memory: SystemTelemetry.captureMemorySnapshot(
                    includeXpcUnavailable: false,
                    includeAnedUnavailable: true,
                    modelFolderBytes: folderBytes
                ),
                acceleration: accel
            )
        } catch {
            return errorResponse(
                id: request.id,
                code: "synthesize_failed",
                message: "FluidAudio Kokoro synthesis failed: \(error.localizedDescription)",
                detail: String(describing: error)
            )
        }
        #else
        return errorResponse(id: request.id, code: "fluid_audio_unavailable", message: "FluidAudio framework is unavailable.")
        #endif
    }

    #if canImport(CoreML)
    private func inspectCompilePlanCached(bundlePaths: [String], requestedAcceleration: String) async -> WorkerAccelerationEvidence {
        let key = "\(requestedAcceleration.lowercased())|\(bundlePaths.joined(separator: ";"))"
        if let cached = cachedCompilePlans[key] {
            return cached
        }
        let plan = await SystemTelemetry.inspectCoreMlComputePlan(bundlePaths: bundlePaths, requestedAcceleration: requestedAcceleration)
        if !bundlePaths.isEmpty {
            cachedCompilePlans[key] = plan
        }
        return plan
    }
    #endif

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
            memory: SystemTelemetry.captureMemorySnapshot(includeXpcUnavailable: false, includeAnedUnavailable: true),
            acceleration: nil
        )
    }
}
