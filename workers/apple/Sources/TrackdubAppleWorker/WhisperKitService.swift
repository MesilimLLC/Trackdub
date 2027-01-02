import Foundation
@preconcurrency import AVFoundation
#if canImport(CoreML)
@preconcurrency import CoreML
#endif
#if canImport(WhisperKit)
import WhisperKit
#endif

actor WhisperKitService {
    private var cancelled = false
    #if canImport(WhisperKit) && canImport(CoreML)
    private var cachedCompilePlans: [String: WorkerAccelerationEvidence] = [:]
    private var cachedPipeline: (key: String, pipe: WhisperKit, folder: URL)?
    #endif

    func requestCancel() {
        cancelled = true
    }

    func resetCancel() {
        cancelled = false
    }

    /// Maps logical WhisperKit variant requests onto ANE-qualified bundles.
    /// Bare `large-v3-turbo` / `openai_whisper-large-v3_turbo` resolves to the palettized 632 MB bundle
    /// by default because the 3.05 GB unquantized FP16 bundle spills off M1's ANE (6.63s vs 0.93s).
    static func resolveModelVariant(requested: String?, allowUnquantizedTurbo: Bool) -> String {
        guard let raw = requested?.trimmingCharacters(in: .whitespacesAndNewlines), !raw.isEmpty else {
            return AppleWorkerConstants.whisperKitDefaultQuantizedTurboVariant
        }
        let lower = raw.lowercased()
        switch lower {
        case "default", "turbo", "large-v3-turbo", "large-v3_turbo", "whisper-large-v3-turbo",
             "openai_whisper-large-v3_turbo", "openai_whisper-large-v3-v20240930_turbo":
            return allowUnquantizedTurbo ? "openai_whisper-large-v3_turbo" : AppleWorkerConstants.whisperKitDefaultQuantizedTurboVariant
        case "turbo-632mb", "large-v3-turbo-632mb", "openai_whisper-large-v3-v20240930_turbo_632mb":
            return AppleWorkerConstants.whisperKitDefaultQuantizedTurboVariant
        case "turbo-954mb", "large-v3-turbo-954mb", "openai_whisper-large-v3_turbo_954mb":
            return "openai_whisper-large-v3_turbo_954MB"
        case "small", "whisper-small", "openai_whisper-small":
            return "openai_whisper-small"
        case "base", "whisper-base", "openai_whisper-base":
            return "openai_whisper-base"
        default:
            return raw
        }
    }

    /// WhisperKit segment text can include timestamp and task tokens such as
    /// `<|startoftranscript|>` and `<|1.56|>`. Product transcripts must keep
    /// only the spoken words.
    static func stripSpecialTokens(_ text: String) -> String {
        var cleaned = ""
        cleaned.reserveCapacity(text.count)
        var index = text.startIndex
        while index < text.endIndex {
            if text[index] == "<",
               text.index(after: index) < text.endIndex,
               text[text.index(after: index)] == "|" {
                if let close = text[index...].range(of: "|>") {
                    index = close.upperBound
                    continue
                }
            }
            cleaned.append(text[index])
            index = text.index(after: index)
        }
        return cleaned
            .replacingOccurrences(of: "  ", with: " ")
            .trimmingCharacters(in: .whitespacesAndNewlines)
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
                message: "Unsupported WhisperKit worker command '\(request.command)'."
            )
        }
    }

    private func handleFakeMode(_ request: WorkerRequest, mode: String) -> WorkerResponse {
        let requestedAccel = request.requestedAcceleration ?? "automatic"
        let variant = Self.resolveModelVariant(requested: request.modelVariant, allowUnquantizedTurbo: request.allowUnquantizedTurbo ?? false)
        let baseDir = resolveModelsDirectory(request: request)
        let memory = SystemTelemetry.captureMemorySnapshot(includeXpcUnavailable: false, includeAnedUnavailable: true)
        let accel = WorkerAccelerationEvidence(
            requested: requestedAccel,
            planned: "compile_plan_only_fake",
            verified: nil,
            verificationLevel: "CompilePlanOnly",
            detail: "Fake hosted-packaging mode (\(mode)); variant=\(variant)."
        )
        let metadata = FluidAudioModelMetadata(
            modelRepo: AppleWorkerConstants.whisperKitModelRepo,
            modelRevision: variant,
            packageRevision: AppleWorkerConstants.whisperKitPackageRevision,
            modelsDirectory: baseDir.path,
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
                    engineFamily: AppleWorkerConstants.whisperKitEngineFamily,
                    osVersion: SystemTelemetry.osVersionString(),
                    osBuild: SystemTelemetry.osBuild(),
                    chipModel: SystemTelemetry.chipModel(),
                    reason: "Hosted packaging fake mode active (\(variant)).",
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
                    locale: Self.reportedLocale(sourceLanguage: request.sourceLanguage, locale: request.locale),
                    engineFamily: AppleWorkerConstants.whisperKitEngineFamily,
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
                message: "Real WhisperKit transcription is disabled in TRACKDUB_APPLE_WORKER_FAKE_MODE."
            )
        }
    }

    private func resolveModelsDirectory(request: WorkerRequest) -> URL {
        if let dir = request.modelDirectory, !dir.isEmpty {
            return URL(fileURLWithPath: dir, isDirectory: true)
        }
        if let caches = FileManager.default.urls(for: .cachesDirectory, in: .userDomainMask).first {
            return caches.appendingPathComponent("Trackdub/models/whisperkit", isDirectory: true)
        }
        return URL(fileURLWithPath: NSTemporaryDirectory(), isDirectory: true)
            .appendingPathComponent("trackdub-whisperkit", isDirectory: true)
    }

    private func locateVariantFolder(in baseDir: URL, variant: String) -> URL? {
        guard let enumerator = FileManager.default.enumerator(
            at: baseDir,
            includingPropertiesForKeys: [.isDirectoryKey]
        ) else {
            return nil
        }
        for case let url as URL in enumerator {
            if url.lastPathComponent == variant {
                let encoder = url.appendingPathComponent("AudioEncoder.mlmodelc")
                let decoder = url.appendingPathComponent("TextDecoder.mlmodelc")
                let mel = url.appendingPathComponent("MelSpectrogram.mlmodelc")
                // All three bundles are required: an interrupted download that left only
                // the encoder and decoder must not pass the readiness check.
                if FileManager.default.fileExists(atPath: encoder.path) &&
                   FileManager.default.fileExists(atPath: decoder.path) &&
                   FileManager.default.fileExists(atPath: mel.path) {
                    return url
                }
            }
        }
        return nil
    }

    /// Removes only the top-level entries inside `directory` that this attempt added
    /// (those not in `preExisting`). Pre-existing files - including bundles left by an
    /// earlier interrupted download - are never deleted.
    private func rollbackNewEntries(in directory: URL, preExisting: [URL]) {
        guard let entries = try? FileManager.default.contentsOfDirectory(at: directory, includingPropertiesForKeys: nil) else { return }
        let preExistingPaths = Set(preExisting.map { $0.path })
        for entry in entries where !preExistingPaths.contains(entry.path) {
            try? FileManager.default.removeItem(at: entry)
        }
    }

    private func handleProbe(_ request: WorkerRequest) async -> WorkerResponse {
        let requestedAccel = request.requestedAcceleration ?? "automatic"
        let variant = Self.resolveModelVariant(requested: request.modelVariant, allowUnquantizedTurbo: request.allowUnquantizedTurbo ?? false)
        let baseDir = resolveModelsDirectory(request: request)
        #if canImport(WhisperKit) && canImport(CoreML)
        let variantFolder = locateVariantFolder(in: baseDir, variant: variant)
        let bundlePaths = variantFolder.map { SystemTelemetry.findCoreMlBundlePaths(in: $0) } ?? []
        let bundles = bundlePaths.map { SystemTelemetry.inspectBundle(at: URL(fileURLWithPath: $0, isDirectory: true), includeFileSha256: false) }
        let folderBytes = variantFolder.map { SystemTelemetry.directorySizeBytes($0) } ?? 0
        let isReady = variantFolder != nil && !bundles.isEmpty && !bundles.contains(where: { $0.fileCount == 0 || $0.totalBytes == 0 })
        let status = isReady ? "installed" : (bundles.isEmpty ? "not_installed" : "incomplete")
        let accel = await inspectCompilePlanCached(bundlePaths: bundlePaths, requestedAcceleration: requestedAccel)
        let metadata = FluidAudioModelMetadata(
            modelRepo: AppleWorkerConstants.whisperKitModelRepo,
            modelRevision: variant,
            packageRevision: AppleWorkerConstants.whisperKitPackageRevision,
            modelsDirectory: (variantFolder ?? baseDir).path,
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
                engineFamily: AppleWorkerConstants.whisperKitEngineFamily,
                osVersion: SystemTelemetry.osVersionString(),
                osBuild: SystemTelemetry.osBuild(),
                chipModel: SystemTelemetry.chipModel(),
                reason: isReady ? "WhisperKit CoreML variant '\(variant)' installed." : "WhisperKit CoreML variant '\(variant)' status: \(status).",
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
        return errorResponse(id: request.id, code: "whisperkit_unavailable", message: "WhisperKit framework is unavailable.")
        #endif
    }

    private func handleAcquire(_ request: WorkerRequest) async -> WorkerResponse {
        let requestedAccel = request.requestedAcceleration ?? "automatic"
        let variant = Self.resolveModelVariant(requested: request.modelVariant, allowUnquantizedTurbo: request.allowUnquantizedTurbo ?? false)
        let baseDir = resolveModelsDirectory(request: request)
        #if canImport(WhisperKit) && canImport(CoreML)
        let maxCacheGb = max(0.5, request.maxCacheGb ?? 6.0)
        let existingBytes = SystemTelemetry.directorySizeBytes(baseDir)
        if existingBytes > UInt64(maxCacheGb * 1_073_741_824.0) {
            return errorResponse(
                id: request.id,
                code: "cache_cap_exceeded",
                message: "WhisperKit cache directory exceeds maxCacheGb (\(maxCacheGb) GiB)."
            )
        }
        let cacheHit = locateVariantFolder(in: baseDir, variant: variant) != nil
        // Snapshot the cache directory so a rollback removes only entries this attempt
        // added; pre-existing files (including bundles left by an earlier interrupted
        // download) are preserved.
        let preExistingBaseEntries = (try? FileManager.default.contentsOfDirectory(at: baseDir, includingPropertiesForKeys: nil)) ?? []
        do {
            try FileManager.default.createDirectory(at: baseDir, withIntermediateDirectories: true)
            let start = Date()
            let config = WhisperKitConfig(
                model: variant,
                downloadBase: baseDir,
                modelRepo: AppleWorkerConstants.whisperKitModelRepo,
                computeOptions: Self.makeComputeOptions(requestedAcceleration: requestedAccel),
                verbose: false,
                logLevel: .error,
                prewarm: false,
                load: true,
                download: true
            )
            let pipe = try await WhisperKit(config)
            let elapsedMs = Date().timeIntervalSince(start) * 1000.0
            guard let folder = pipe.modelFolder ?? locateVariantFolder(in: baseDir, variant: variant) else {
                return errorResponse(id: request.id, code: "acquire_failed", message: "WhisperKit completed without a modelFolder for '\(variant)'.")
            }
            let key = "\(folder.path)|\(requestedAccel.lowercased())"
            cachedPipeline = (key, pipe, folder)

            let bundlePaths = SystemTelemetry.findCoreMlBundlePaths(in: folder)
            let bundles = bundlePaths.map { SystemTelemetry.inspectBundle(at: URL(fileURLWithPath: $0, isDirectory: true), includeFileSha256: false) }
            let folderBytes = SystemTelemetry.directorySizeBytes(folder)
            // Post-download cap enforcement: the pre-check only measured existing bytes, so
            // a download that grew the cache past maxCacheGb must fail here instead of
            // reporting success. The rollback removes only the top-level entries this
            // attempt added; pre-existing models and unrelated files are never removed.
            // Concurrent processes can still transiently exceed the cap between their own
            // pre-check and this measurement.
            let totalBytes = SystemTelemetry.directorySizeBytes(baseDir)
            if totalBytes > UInt64(maxCacheGb * 1_073_741_824.0) {
                if !cacheHit {
                    cachedPipeline = nil
                    rollbackNewEntries(in: baseDir, preExisting: preExistingBaseEntries)
                }
                return errorResponse(
                    id: request.id,
                    code: "cache_cap_exceeded",
                    message: "WhisperKit acquisition grew the cache to \(totalBytes) bytes, exceeding maxCacheGb (\(maxCacheGb) GiB).",
                    retryable: false,
                    detail: "variant='\(variant)' cacheHit=\(cacheHit) folderBytes=\(folderBytes)"
                )
            }
            let accel = await inspectCompilePlanCached(bundlePaths: bundlePaths, requestedAcceleration: requestedAccel)
            let metadata = FluidAudioModelMetadata(
                modelRepo: AppleWorkerConstants.whisperKitModelRepo,
                modelRevision: variant,
                packageRevision: AppleWorkerConstants.whisperKitPackageRevision,
                modelsDirectory: folder.path,
                installStatus: "installed",
                downloadDurationMs: elapsedMs,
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
                    locale: Self.reportedLocale(sourceLanguage: request.sourceLanguage, locale: request.locale),
                    engineFamily: AppleWorkerConstants.whisperKitEngineFamily,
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
            // Clean up partial downloads from this attempt so an interrupted acquisition
            // neither wastes cache space nor passes a later readiness check. Only entries
            // this attempt added are removed, and only while the variant is still
            // incomplete; pre-existing files are preserved.
            if !cacheHit, locateVariantFolder(in: baseDir, variant: variant) == nil {
                rollbackNewEntries(in: baseDir, preExisting: preExistingBaseEntries)
            }
            return errorResponse(
                id: request.id,
                code: "acquire_failed",
                message: "WhisperKit model acquisition failed for '\(variant)': \(error.localizedDescription)",
                retryable: true,
                detail: String(describing: error)
            )
        }
        #else
        return errorResponse(id: request.id, code: "whisperkit_unavailable", message: "WhisperKit framework is unavailable.")
        #endif
    }

    private func handleTranscribe(_ request: WorkerRequest) async -> WorkerResponse {
        let requestedAccel = request.requestedAcceleration ?? "automatic"
        let variant = Self.resolveModelVariant(requested: request.modelVariant, allowUnquantizedTurbo: request.allowUnquantizedTurbo ?? false)
        guard let audioPath = request.audioPath, !audioPath.isEmpty else {
            return errorResponse(id: request.id, code: "missing_audio_path", message: "audioPath is required for transcribe.")
        }
        guard FileManager.default.fileExists(atPath: audioPath) else {
            return errorResponse(id: request.id, code: "audio_not_found", message: "Audio file not found: '\(audioPath)'.")
        }
        #if canImport(WhisperKit) && canImport(CoreML)
        let baseDir = resolveModelsDirectory(request: request)
        guard let folder = locateVariantFolder(in: baseDir, variant: variant) else {
            return errorResponse(
                id: request.id,
                code: "missing_models",
                message: "WhisperKit variant '\(variant)' is not installed in '\(baseDir.path)'. Run acquire first."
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

        let bundlePaths = SystemTelemetry.findCoreMlBundlePaths(in: folder)
        let accel = await inspectCompilePlanCached(bundlePaths: bundlePaths, requestedAcceleration: requestedAccel)
        do {
            let key = "\(folder.path)|\(requestedAccel.lowercased())"
            let pipe: WhisperKit
            let prepareMs: Double
            if let cached = cachedPipeline, cached.key == key {
                pipe = cached.pipe
                prepareMs = 0.0
            } else {
                let t0 = Date()
                let config = WhisperKitConfig(
                    model: variant,
                    downloadBase: baseDir,
                    modelFolder: folder.path,
                    computeOptions: Self.makeComputeOptions(requestedAcceleration: requestedAccel),
                    verbose: false,
                    logLevel: .error,
                    prewarm: false,
                    load: true,
                    download: false
                )
                let loaded = try await WhisperKit(config)
                prepareMs = Date().timeIntervalSince(t0) * 1000.0
                cachedPipeline = (key, loaded, folder)
                pipe = loaded
            }

            let langCode = Self.resolveTranscriptionLanguageCode(
                sourceLanguage: request.sourceLanguage,
                locale: request.locale
            )
            let inferStart = Date()
            // TranscriptionResult.language silently falls back to English when in-transcribe
            // language detection fails or samples an unsupported token, so take the reported
            // locale only from a standalone detection call that recognized the sampled token.
            let detectedLanguage: String?
            if langCode == nil {
                if let detected = try? await pipe.detectLanguage(audioPath: audioPath),
                   detected.langProbs[detected.language] != nil {
                    detectedLanguage = detected.language
                } else {
                    detectedLanguage = nil
                }
            } else {
                detectedLanguage = nil
            }
            let effectiveLanguage = langCode ?? detectedLanguage
            let decodeOptions = effectiveLanguage == nil
                ? DecodingOptions(language: nil, detectLanguage: true)
                : DecodingOptions(language: effectiveLanguage)
            let results = try await pipe.transcribe(audioPath: audioPath, decodeOptions: decodeOptions)
            let inferMs = Date().timeIntervalSince(inferStart) * 1000.0
            let wasCancelled = cancelled
            resetCancel()

            var segments: [TranscriptSegmentPayload] = []
            for res in results {
                for seg in res.segments {
                    let clean = Self.stripSpecialTokens(seg.text)
                    if !clean.isEmpty {
                        segments.append(TranscriptSegmentPayload(
                            startSeconds: Double(seg.start),
                            endSeconds: Double(seg.end),
                            text: clean,
                            isFinal: true,
                            alternativeCount: 1
                        ))
                    }
                }
            }
            let fullText = Self.stripSpecialTokens(results.map(\.text).joined(separator: " "))
            if segments.isEmpty && !fullText.isEmpty {
                segments.append(TranscriptSegmentPayload(
                    startSeconds: 0.0,
                    endSeconds: audioDurationSeconds,
                    text: fullText,
                    isFinal: true,
                    alternativeCount: 1
                ))
            }

            if (request.failOnEmptyFinal ?? true) && segments.isEmpty {
                return errorResponse(id: request.id, code: "empty_transcript", message: "WhisperKit returned an empty transcript.")
            }

            let folderBytes = SystemTelemetry.directorySizeBytes(folder)
            let payload = TranscribePayload(
                locale: Self.reportedLocale(
                    sourceLanguage: request.sourceLanguage,
                    locale: request.locale,
                    detectedLanguage: detectedLanguage
                ),
                audioDurationSeconds: audioDurationSeconds,
                audioSampleRateHz: sampleRateHz,
                audioChannels: channels,
                prepareToAnalyzeMs: prepareMs,
                analyzeSequenceMs: inferMs,
                finalizeMs: 0.0,
                totalInferenceMs: prepareMs + inferMs,
                finalSegments: segments,
                volatileSegments: [],
                fullText: fullText,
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
                message: "WhisperKit transcription failed: \(error.localizedDescription)",
                detail: String(describing: error)
            )
        }
        #else
        return errorResponse(id: request.id, code: "whisperkit_unavailable", message: "WhisperKit framework is unavailable.")
        #endif
    }

    #if canImport(WhisperKit) && canImport(CoreML)
    private static func makeComputeOptions(requestedAcceleration: String) -> ModelComputeOptions {
        switch requestedAcceleration.lowercased() {
        case "cpu":
            return ModelComputeOptions(
                melCompute: .cpuOnly,
                audioEncoderCompute: .cpuOnly,
                textDecoderCompute: .cpuOnly
            )
        case "gpu":
            return ModelComputeOptions(
                melCompute: .cpuAndGPU,
                audioEncoderCompute: .cpuAndGPU,
                textDecoderCompute: .cpuAndGPU
            )
        default:
            return ModelComputeOptions(
                melCompute: .cpuAndGPU,
                audioEncoderCompute: .cpuAndNeuralEngine,
                textDecoderCompute: .cpuAndNeuralEngine
            )
        }
    }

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

    private static func reportedLocale(
        sourceLanguage: String?,
        locale: String?,
        detectedLanguage: String? = nil
    ) -> String? {
        if let raw = sourceLanguage?.trimmingCharacters(in: .whitespacesAndNewlines), !raw.isEmpty {
            return raw
        }
        if let raw = locale?.trimmingCharacters(in: .whitespacesAndNewlines), !raw.isEmpty {
            return raw
        }
        if let raw = detectedLanguage?.trimmingCharacters(in: .whitespacesAndNewlines), !raw.isEmpty {
            return raw
        }
        return nil
    }

    private static func resolveTranscriptionLanguageCode(sourceLanguage: String?, locale: String?) -> String? {
        if let fromSource = normalizeLanguageCode(sourceLanguage) {
            return fromSource
        }
        return normalizeLanguageCode(locale)
    }

    private static func normalizeLanguageCode(_ locale: String?) -> String? {
        guard let raw = locale?.trimmingCharacters(in: .whitespacesAndNewlines), !raw.isEmpty else {
            return nil
        }
        let prefix = raw.lowercased().split(whereSeparator: { $0 == "-" || $0 == "_" }).first.map(String.init)
        return (prefix?.isEmpty == false) ? prefix : nil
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
            memory: SystemTelemetry.captureMemorySnapshot(includeXpcUnavailable: false, includeAnedUnavailable: true),
            acceleration: nil
        )
    }
}
