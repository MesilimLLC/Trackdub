import Foundation
@preconcurrency import AVFoundation
#if canImport(Speech)
import Speech
#endif

actor SpeechAnalyzerService {
    private var cancelled = false

    func requestCancel() {
        cancelled = true
    }

    func resetCancel() {
        cancelled = false
    }

    func isCancelled() -> Bool {
        cancelled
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
        case "transcribe":
            return await handleTranscribe(request)
        default:
            return errorResponse(
                id: request.id,
                code: "unsupported_command",
                message: "Unsupported Apple worker command '\(request.command)'.",
                retryable: false
            )
        }
    }

    private func handleFakeMode(_ request: WorkerRequest, mode: String) -> WorkerResponse {
        let locale = request.locale ?? "en_US"
        let requestedAccel = request.requestedAcceleration ?? "automatic"
        let memory = SystemTelemetry.captureMemorySnapshot(includeXpcUnavailable: true)
        let acceleration = WorkerAccelerationEvidence(
            requested: requestedAccel,
            planned: "ane_and_cpu_asset_metadata",
            verified: nil,
            verificationLevel: "AssetMetadataOnly",
            detail: "Fake hosted-packaging mode (\(mode)); runtime acceleration is unverified."
        )

        switch request.command.lowercased() {
        case "probe":
            let asset = SpeechAssetMetadata(
                bundleId: "com.apple.speech.asr.transcription.en",
                assetVersion: "fake-hosted-packaging",
                assetSizeBytes: 0,
                installStatus: "supported",
                downloadDurationMs: nil,
                reservedLocaleCount: 0,
                maxReservedLocales: AppleWorkerConstants.maxReservedSpeechLocales,
                supportedLocales: [locale],
                installedLocales: [],
                compatibleAudioFormats: ["pcm_16000hz_1ch"]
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
                    engineFamily: AppleWorkerConstants.speechAnalyzerEngineFamily,
                    osVersion: SystemTelemetry.osVersionString(),
                    osBuild: SystemTelemetry.osBuild(),
                    chipModel: SystemTelemetry.chipModel(),
                    reason: "Hosted packaging fake mode active.",
                    asset: asset
                ),
                acquire: nil,
                transcribe: nil,
                memory: memory,
                acceleration: acceleration
            )
        case "acquire":
            let asset = SpeechAssetMetadata(
                bundleId: "com.apple.speech.asr.transcription.en",
                assetVersion: "fake-hosted-packaging",
                assetSizeBytes: 0,
                installStatus: "installed",
                downloadDurationMs: 1.0,
                reservedLocaleCount: 1,
                maxReservedLocales: AppleWorkerConstants.maxReservedSpeechLocales,
                supportedLocales: [locale],
                installedLocales: [locale],
                compatibleAudioFormats: ["pcm_16000hz_1ch"]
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
                    locale: locale,
                    engineFamily: AppleWorkerConstants.speechAnalyzerEngineFamily,
                    asset: asset
                ),
                transcribe: nil,
                memory: memory,
                acceleration: acceleration
            )
        default:
            return errorResponse(
                id: request.id,
                code: "hosted_packaging_only",
                message: "Real transcription is disabled in TRACKDUB_APPLE_WORKER_FAKE_MODE.",
                retryable: false
            )
        }
    }

    private func handleProbe(_ request: WorkerRequest) async -> WorkerResponse {
        let memory = SystemTelemetry.captureMemorySnapshot(includeXpcUnavailable: true)
        let requestedAccel = request.requestedAcceleration ?? "automatic"
        #if compiler(>=6.2) && canImport(Speech)
        if #available(macOS 26.0, *) {
            let requestedLocale = Locale(identifier: request.locale ?? "en_US")
            let isAvailable = SpeechTranscriber.isAvailable
            let supported = await SpeechTranscriber.supportedLocales.map { $0.identifier }.sorted()
            let installed = await SpeechTranscriber.installedLocales.map { $0.identifier }.sorted()
            let transcriber = SpeechTranscriber(locale: requestedLocale, preset: .timeIndexedTranscriptionWithAlternatives)
            let status = await AssetInventory.status(forModules: [transcriber])
            let bestFormat = await SpeechAnalyzer.bestAvailableAudioFormat(compatibleWith: [transcriber])
            let formats: [String] = bestFormat.map { formatDescription($0) }.map { [$0] } ?? []
            let assetDiskInfo = inspectSpeechAssetOnDisk(localeIdentifier: requestedLocale.identifier)
            let asset = SpeechAssetMetadata(
                bundleId: assetDiskInfo.bundleId,
                assetVersion: assetDiskInfo.version,
                assetSizeBytes: assetDiskInfo.sizeBytes,
                installStatus: describeAssetStatus(status),
                downloadDurationMs: nil,
                reservedLocaleCount: installed.count,
                maxReservedLocales: AppleWorkerConstants.maxReservedSpeechLocales,
                supportedLocales: supported,
                installedLocales: installed,
                compatibleAudioFormats: formats
            )
            let acceleration = WorkerAccelerationEvidence(
                requested: requestedAccel,
                planned: assetDiskInfo.hasAneWeights ? "ane_and_bnns_asset_metadata" : nil,
                verified: nil,
                verificationLevel: assetDiskInfo.hasAneWeights ? "AssetMetadataOnly" : "Unverified",
                detail: assetDiskInfo.hasAneWeights
                    ? "Asset contains ANE-compiled weights with BNNS fallback; runtime dispatch is unverified."
                    : "Runtime acceleration dispatch is unverified."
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
                    engineFamily: AppleWorkerConstants.speechAnalyzerEngineFamily,
                    osVersion: SystemTelemetry.osVersionString(),
                    osBuild: SystemTelemetry.osBuild(),
                    chipModel: SystemTelemetry.chipModel(),
                    reason: isAvailable ? nil : "SpeechTranscriber.isAvailable returned false on this host.",
                    asset: asset
                ),
                acquire: nil,
                transcribe: nil,
                memory: memory,
                acceleration: acceleration
            )
        }
        #endif
        return WorkerResponse(
            id: request.id,
            protocolVersion: AppleWorkerConstants.protocolVersion,
            workerVersion: AppleWorkerConstants.workerVersion,
            backendId: AppleWorkerConstants.backendId,
            ok: true,
            error: nil,
            probe: ProbePayload(
                available: false,
                engineFamily: AppleWorkerConstants.speechAnalyzerEngineFamily,
                osVersion: SystemTelemetry.osVersionString(),
                osBuild: SystemTelemetry.osBuild(),
                chipModel: SystemTelemetry.chipModel(),
                reason: "SpeechAnalyzer requires macOS 26.0+ and the macOS 26 Speech SDK.",
                asset: nil
            ),
            acquire: nil,
            transcribe: nil,
            memory: memory,
            acceleration: WorkerAccelerationEvidence(
                requested: requestedAccel,
                planned: nil,
                verified: nil,
                verificationLevel: "Unverified",
                detail: "SpeechAnalyzer unavailable on this OS/SDK."
            )
        )
    }

    private func handleAcquire(_ request: WorkerRequest) async -> WorkerResponse {
        #if compiler(>=6.2) && canImport(Speech)
        if #available(macOS 26.0, *) {
            let localeId = request.locale ?? "en_US"
            let locale = Locale(identifier: localeId)
            let supported = await SpeechTranscriber.supportedLocales
            guard supported.contains(where: { $0.identifier.caseInsensitiveCompare(localeId) == .orderedSame }) else {
                return errorResponse(
                    id: request.id,
                    code: "unsupported_locale",
                    message: "Locale '\(localeId)' is not supported by SpeechTranscriber.",
                    retryable: false
                )
            }

            let installed = await SpeechTranscriber.installedLocales
            let alreadyInstalled = installed.contains(where: { $0.identifier.caseInsensitiveCompare(localeId) == .orderedSame })
            if !alreadyInstalled && installed.count >= AppleWorkerConstants.maxReservedSpeechLocales {
                return errorResponse(
                    id: request.id,
                    code: "too_many_reserved_locales",
                    message: "Maximum reserved SpeechAnalyzer locales (\(AppleWorkerConstants.maxReservedSpeechLocales)) already allocated.",
                    retryable: false
                )
            }

            let transcriber = SpeechTranscriber(locale: locale, preset: .timeIndexedTranscriptionWithAlternatives)
            let statusBefore = await AssetInventory.status(forModules: [transcriber])
            let start = Date()
            if statusBefore != .installed {
                if let maxCacheGb = request.maxCacheGb {
                    let capBytes = maxCacheGb > 0 ? UInt64(maxCacheGb * 1024.0 * 1024.0 * 1024.0) : 0
                    let currentAssetsBytes = totalSpeechAssetsSizeBytes()
                    if maxCacheGb <= 0 || currentAssetsBytes >= capBytes {
                        return errorResponse(
                            id: request.id,
                            code: "cache_cap_exceeded",
                            message: "SpeechAnalyzer asset cache cap (\(maxCacheGb) GB) would be exceeded (current OS speech asset storage: \(currentAssetsBytes) bytes).",
                            retryable: false
                        )
                    }
                }
                do {
                    if let installRequest = try await AssetInventory.assetInstallationRequest(supporting: [transcriber]) {
                        try await installRequest.downloadAndInstall()
                    }
                } catch {
                    return errorResponse(
                        id: request.id,
                        code: "asset_acquisition_failed",
                        message: "Failed to acquire SpeechAnalyzer asset for locale '\(localeId)': \(error.localizedDescription)",
                        retryable: true
                    )
                }
            }

            let elapsedMs = Date().timeIntervalSince(start) * 1000.0
            let statusAfter = await AssetInventory.status(forModules: [transcriber])
            let installedAfter = await SpeechTranscriber.installedLocales.map { $0.identifier }.sorted()
            let assetDiskInfo = inspectSpeechAssetOnDisk(localeIdentifier: localeId)
            let asset = SpeechAssetMetadata(
                bundleId: assetDiskInfo.bundleId,
                assetVersion: assetDiskInfo.version,
                assetSizeBytes: assetDiskInfo.sizeBytes,
                installStatus: describeAssetStatus(statusAfter),
                downloadDurationMs: elapsedMs,
                reservedLocaleCount: installedAfter.count,
                maxReservedLocales: AppleWorkerConstants.maxReservedSpeechLocales,
                supportedLocales: supported.map { $0.identifier }.sorted(),
                installedLocales: installedAfter,
                compatibleAudioFormats: nil
            )
            return WorkerResponse(
                id: request.id,
                protocolVersion: AppleWorkerConstants.protocolVersion,
                workerVersion: AppleWorkerConstants.workerVersion,
                backendId: AppleWorkerConstants.backendId,
                ok: statusAfter == .installed,
                error: statusAfter == .installed ? nil : WorkerError(
                    code: "asset_not_installed",
                    message: "Asset acquisition finished but status is '\(describeAssetStatus(statusAfter))'.",
                    retryable: true,
                    detail: nil
                ),
                probe: nil,
                acquire: AcquirePayload(
                    acquired: statusAfter == .installed,
                    locale: localeId,
                    engineFamily: AppleWorkerConstants.speechAnalyzerEngineFamily,
                    asset: asset
                ),
                transcribe: nil,
                memory: SystemTelemetry.captureMemorySnapshot(includeXpcUnavailable: true),
                acceleration: WorkerAccelerationEvidence(
                    requested: request.requestedAcceleration ?? "automatic",
                    planned: assetDiskInfo.hasAneWeights ? "ane_and_bnns_asset_metadata" : nil,
                    verified: nil,
                    verificationLevel: assetDiskInfo.hasAneWeights ? "AssetMetadataOnly" : "Unverified",
                    detail: "Asset acquisition completed; runtime acceleration dispatch is unverified."
                )
            )
        }
        #endif
        return errorResponse(
            id: request.id,
            code: "unsupported_os",
            message: "SpeechAnalyzer acquisition requires macOS 26.0+ and the macOS 26 Speech SDK.",
            retryable: false
        )
    }

    private func handleTranscribe(_ request: WorkerRequest) async -> WorkerResponse {
        #if compiler(>=6.2) && canImport(Speech)
        if #available(macOS 26.0, *) {
            guard let audioPath = request.audioPath, !audioPath.isEmpty else {
                return errorResponse(id: request.id, code: "invalid_input", message: "audioPath is required.", retryable: false, requestedAcceleration: request.requestedAcceleration)
            }
            guard FileManager.default.fileExists(atPath: audioPath) else {
                return errorResponse(id: request.id, code: "invalid_input", message: "Audio file not found: \(audioPath)", retryable: false, requestedAcceleration: request.requestedAcceleration)
            }

            let localeId = request.locale ?? "en_US"
            let locale = Locale(identifier: localeId)
            let supported = await SpeechTranscriber.supportedLocales
            guard supported.contains(where: { $0.identifier.caseInsensitiveCompare(localeId) == .orderedSame }) else {
                return errorResponse(id: request.id, code: "unsupported_locale", message: "Locale '\(localeId)' is not supported.", retryable: false, requestedAcceleration: request.requestedAcceleration)
            }

            let transcriber = SpeechTranscriber(locale: locale, preset: .timeIndexedTranscriptionWithAlternatives)
            let status = await AssetInventory.status(forModules: [transcriber])
            guard status == .installed else {
                return errorResponse(
                    id: request.id,
                    code: "missing_asset",
                    message: "SpeechAnalyzer asset for locale '\(localeId)' is not installed (status: \(describeAssetStatus(status))).",
                    retryable: false,
                    requestedAcceleration: request.requestedAcceleration
                )
            }

            let audioFile: AVAudioFile
            do {
                audioFile = try AVAudioFile(forReading: URL(fileURLWithPath: audioPath))
            } catch {
                return errorResponse(id: request.id, code: "invalid_input", message: "Failed to open audio file: \(error.localizedDescription)", retryable: false, requestedAcceleration: request.requestedAcceleration)
            }

            let inputFormat = audioFile.processingFormat
            let sampleRate = Int(inputFormat.sampleRate)
            let channels = Int(inputFormat.channelCount)
            let durationSeconds = inputFormat.sampleRate > 0 ? Double(audioFile.length) / inputFormat.sampleRate : 0.0

            guard let compatibleFormat = await SpeechAnalyzer.bestAvailableAudioFormat(compatibleWith: [transcriber]) else {
                return errorResponse(
                    id: request.id,
                    code: "incompatible_audio_format",
                    message: "SpeechAnalyzer reported no compatible audio format for locale '\(localeId)'.",
                    retryable: false,
                    requestedAcceleration: request.requestedAcceleration
                )
            }

            // Guard against silent empty-output defect (e.g. 8kHz input when 16kHz is required).
            let needsConversion =
                Int(compatibleFormat.sampleRate) != sampleRate ||
                Int(compatibleFormat.channelCount) != channels ||
                inputFormat.commonFormat != compatibleFormat.commonFormat
            let converter: AVAudioConverter?
            if needsConversion {
                guard let createdConverter = AVAudioConverter(from: inputFormat, to: compatibleFormat) else {
                    return errorResponse(
                        id: request.id,
                        code: "incompatible_audio_format",
                        message: "Unable to create AVAudioConverter from (\(sampleRate)Hz, \(channels)ch) to SpeechAnalyzer required format (\(Int(compatibleFormat.sampleRate))Hz, \(Int(compatibleFormat.channelCount))ch).",
                        retryable: false,
                        requestedAcceleration: request.requestedAcceleration
                    )
                }
                converter = createdConverter
            } else {
                converter = nil
            }

            let analyzer = SpeechAnalyzer(modules: [transcriber])
            let includeVolatile = request.includeVolatileResults ?? true
            let failOnEmptyFinal = request.failOnEmptyFinal ?? true

            let prepareStart = Date()
            do {
                try await analyzer.prepareToAnalyze(in: compatibleFormat)
            } catch {
                return errorResponse(id: request.id, code: "prepare_failed", message: "prepareToAnalyze failed: \(error.localizedDescription)", retryable: true, requestedAcceleration: request.requestedAcceleration)
            }
            let prepareMs = Date().timeIntervalSince(prepareStart) * 1000.0

            let collectorTask = Task<([TranscriptSegmentPayload], [TranscriptSegmentPayload]), Error> {
                var collectedFinal: [TranscriptSegmentPayload] = []
                var collectedVolatile: [TranscriptSegmentPayload] = []
                for try await result in transcriber.results {
                    let text = String(result.text.characters)
                    let range = result.range
                    let startSec = range.start.seconds.isFinite ? range.start.seconds : 0.0
                    let endSec = (range.start + range.duration).seconds.isFinite ? (range.start + range.duration).seconds : startSec
                    let payload = TranscriptSegmentPayload(
                        startSeconds: startSec,
                        endSeconds: endSec,
                        text: text,
                        isFinal: result.isFinal,
                        alternativeCount: result.alternatives.count
                    )
                    if result.isFinal {
                        collectedFinal.append(payload)
                    } else if includeVolatile {
                        collectedVolatile.append(payload)
                    }
                }
                return (collectedFinal, collectedVolatile)
            }

            let analyzeStart = Date()
            do {
                let frameCapacity: AVAudioFrameCount = 16_000
                let ratio = compatibleFormat.sampleRate / max(1.0, inputFormat.sampleRate)
                let stream = AsyncThrowingStream<AnalyzerInput, Error> { continuation in
                    Task {
                        do {
                            while !self.cancelled && audioFile.framePosition < audioFile.length {
                                guard let buffer = AVAudioPCMBuffer(pcmFormat: inputFormat, frameCapacity: frameCapacity) else {
                                    throw NSError(domain: "TrackdubAppleWorker", code: 2, userInfo: [NSLocalizedDescriptionKey: "Failed to allocate input PCM buffer."])
                                }
                                try audioFile.read(into: buffer)
                                if buffer.frameLength == 0 {
                                    break
                                }
                                if let converter {
                                    let outCapacity = AVAudioFrameCount(ceil(Double(buffer.frameLength) * ratio)) + 64
                                    guard let outBuffer = AVAudioPCMBuffer(pcmFormat: compatibleFormat, frameCapacity: max(1, outCapacity)) else {
                                        throw NSError(domain: "TrackdubAppleWorker", code: 3, userInfo: [NSLocalizedDescriptionKey: "Failed to allocate converted PCM buffer."])
                                    }
                                    var provided = false
                                    var conversionError: NSError?
                                    let status = converter.convert(to: outBuffer, error: &conversionError) { _, outStatus in
                                        if provided {
                                            outStatus.pointee = .noDataNow
                                            return nil
                                        }
                                        provided = true
                                        outStatus.pointee = .haveData
                                        return buffer
                                    }
                                    if let conversionError {
                                        throw conversionError
                                    }
                                    if status == .error {
                                        throw NSError(domain: "TrackdubAppleWorker", code: 4, userInfo: [NSLocalizedDescriptionKey: "AVAudioConverter returned error status."])
                                    }
                                    if outBuffer.frameLength > 0 {
                                        continuation.yield(AnalyzerInput(buffer: outBuffer))
                                    }
                                } else {
                                    continuation.yield(AnalyzerInput(buffer: buffer))
                                }
                            }
                            if !self.cancelled, let converter {
                                let drainCapacity = AVAudioFrameCount(max(1024, Int(ceil(Double(frameCapacity) * ratio))))
                                while !self.cancelled {
                                    guard let drainBuffer = AVAudioPCMBuffer(pcmFormat: compatibleFormat, frameCapacity: drainCapacity) else {
                                        break
                                    }
                                    var drainError: NSError?
                                    let status = converter.convert(to: drainBuffer, error: &drainError) { _, outStatus in
                                        outStatus.pointee = .endOfStream
                                        return nil
                                    }
                                    if let drainError {
                                        throw drainError
                                    }
                                    if status == .error {
                                        throw NSError(domain: "TrackdubAppleWorker", code: 5, userInfo: [NSLocalizedDescriptionKey: "AVAudioConverter returned error status while draining end of stream."])
                                    }
                                    if drainBuffer.frameLength > 0 {
                                        continuation.yield(AnalyzerInput(buffer: drainBuffer))
                                    }
                                    if status == .endOfStream || drainBuffer.frameLength == 0 {
                                        break
                                    }
                                }
                            }
                            continuation.finish()
                        } catch {
                            continuation.finish(throwing: error)
                        }
                    }
                }
                _ = try await analyzer.analyzeSequence(stream)
            } catch {
                collectorTask.cancel()
                return errorResponse(id: request.id, code: "analyze_failed", message: "analyzeSequence failed: \(error.localizedDescription)", retryable: true, requestedAcceleration: request.requestedAcceleration)
            }
            let analyzeMs = Date().timeIntervalSince(analyzeStart) * 1000.0

            let finalizeStart = Date()
            if cancelled {
                await analyzer.cancelAndFinishNow()
            } else {
                do {
                    try await analyzer.finalizeAndFinishThroughEndOfInput()
                } catch {
                    collectorTask.cancel()
                    return errorResponse(id: request.id, code: "finalize_failed", message: "finalizeAndFinishThroughEndOfInput failed: \(error.localizedDescription)", retryable: true, requestedAcceleration: request.requestedAcceleration)
                }
            }
            let finalizeMs = Date().timeIntervalSince(finalizeStart) * 1000.0

            let finalSegments: [TranscriptSegmentPayload]
            let volatileSegments: [TranscriptSegmentPayload]
            do {
                (finalSegments, volatileSegments) = try await collectorTask.value
            } catch {
                if !cancelled {
                    return errorResponse(
                        id: request.id,
                        code: "results_stream_failed",
                        message: "SpeechTranscriber results stream failed: \(error.localizedDescription)",
                        retryable: true,
                        requestedAcceleration: request.requestedAcceleration
                    )
                }
                finalSegments = []
                volatileSegments = []
            }

            if !cancelled && failOnEmptyFinal && finalSegments.isEmpty {
                return errorResponse(
                    id: request.id,
                    code: "empty_final_transcript",
                    message: "SpeechAnalyzer completed with zero final segments (potential format or asset defect).",
                    retryable: false,
                    requestedAcceleration: request.requestedAcceleration
                )
            }

            let fullText = finalSegments.map { $0.text }.joined().trimmingCharacters(in: .whitespacesAndNewlines)
            let assetDiskInfo = inspectSpeechAssetOnDisk(localeIdentifier: localeId)
            return WorkerResponse(
                id: request.id,
                protocolVersion: AppleWorkerConstants.protocolVersion,
                workerVersion: AppleWorkerConstants.workerVersion,
                backendId: AppleWorkerConstants.backendId,
                ok: true,
                error: nil,
                probe: nil,
                acquire: nil,
                transcribe: TranscribePayload(
                    locale: localeId,
                    audioDurationSeconds: durationSeconds,
                    audioSampleRateHz: sampleRate,
                    audioChannels: channels,
                    prepareToAnalyzeMs: prepareMs,
                    analyzeSequenceMs: analyzeMs,
                    finalizeMs: finalizeMs,
                    totalInferenceMs: analyzeMs + finalizeMs,
                    finalSegments: finalSegments,
                    volatileSegments: volatileSegments,
                    fullText: fullText,
                    cancelled: cancelled
                ),
                memory: SystemTelemetry.captureMemorySnapshot(includeXpcUnavailable: true),
                acceleration: WorkerAccelerationEvidence(
                    requested: request.requestedAcceleration ?? "automatic",
                    planned: assetDiskInfo.hasAneWeights ? "ane_and_bnns_asset_metadata" : nil,
                    verified: nil,
                    verificationLevel: assetDiskInfo.hasAneWeights ? "AssetMetadataOnly" : "Unverified",
                    detail: "Runtime ANE/GPU dispatch is unverified; client RSS excludes localspeechrecognition.xpc."
                )
            )
        }
        #endif
        return errorResponse(
            id: request.id,
            code: "unsupported_os",
            message: "SpeechAnalyzer transcription requires macOS 26.0+ and the macOS 26 Speech SDK.",
            retryable: false,
            requestedAcceleration: request.requestedAcceleration
        )
    }

    private func errorResponse(id: String?, code: String, message: String, retryable: Bool, detail: String? = nil, requestedAcceleration: String? = nil) -> WorkerResponse {
        let normalizedRequested = requestedAcceleration?.trimmingCharacters(in: .whitespacesAndNewlines)
        let effectiveRequested = (normalizedRequested?.isEmpty == false) ? normalizedRequested! : "automatic"
        return WorkerResponse(
            id: id,
            protocolVersion: AppleWorkerConstants.protocolVersion,
            workerVersion: AppleWorkerConstants.workerVersion,
            backendId: AppleWorkerConstants.backendId,
            ok: false,
            error: WorkerError(code: code, message: message, retryable: retryable, detail: detail),
            probe: nil,
            acquire: nil,
            transcribe: nil,
            memory: SystemTelemetry.captureMemorySnapshot(includeXpcUnavailable: true),
            acceleration: WorkerAccelerationEvidence(
                requested: effectiveRequested,
                planned: nil,
                verified: nil,
                verificationLevel: "Unverified",
                detail: nil
            )
        )
    }

    #if compiler(>=6.2) && canImport(Speech)
    @available(macOS 26.0, *)
    private func describeAssetStatus(_ status: AssetInventory.Status) -> String {
        switch status {
        case .unsupported: return "unsupported"
        case .supported: return "supported"
        case .downloading: return "downloading"
        case .installed: return "installed"
        @unknown default: return "unknown"
        }
    }

    private func formatDescription(_ format: AVAudioFormat) -> String {
        "pcm_\(Int(format.sampleRate))hz_\(Int(format.channelCount))ch"
    }

    private func inspectSpeechAssetOnDisk(localeIdentifier: String) -> (bundleId: String?, version: String?, sizeBytes: UInt64?, hasAneWeights: Bool) {
        let normalizedLocale = localeIdentifier.replacingOccurrences(of: "-", with: "_").lowercased()
        let lang = normalizedLocale.split(separator: "_").first.map(String.init) ?? "en"
        let root = "/System/Library/AssetsV2/com_apple_MobileAsset_UAF_Speech_AutomaticSpeechRecognition"
        let fm = FileManager.default
        guard let entries = try? fm.contentsOfDirectory(atPath: root) else {
            return ("com.apple.speech.asr.transcription.\(lang)", nil, nil, false)
        }
        for entry in entries where entry.hasSuffix(".asset") {
            let plistPath = "\(root)/\(entry)/Info.plist"
            guard let dict = NSDictionary(contentsOfFile: plistPath),
                  assetPlistMatchesLocale(dict: dict, normalizedLocale: normalizedLocale, languageCode: lang) else {
                continue
            }
            let version = (dict["CFBundleShortVersionString"] as? String) ?? (dict["CFBundleVersion"] as? String)
            let assetDataDir = "\(root)/\(entry)/AssetData"
            let hasAne = containsAneArtifacts(in: assetDataDir)
            return ("com.apple.speech.asr.transcription.\(lang)", version, directorySizeBytes(assetDataDir), hasAne)
        }
        return ("com.apple.speech.asr.transcription.\(lang)", nil, nil, false)
    }

    private func assetPlistMatchesLocale(dict: NSDictionary, normalizedLocale: String, languageCode: String) -> Bool {
        let candidateKeys = ["Locale", "Language", "AssetLocale", "CFBundleIdentifier", "MobileAssetProperties"]
        for key in candidateKeys {
            guard let value = dict[key] else { continue }
            if let str = value as? String {
                let norm = str.replacingOccurrences(of: "-", with: "_").lowercased()
                if norm == normalizedLocale || norm == languageCode || norm.contains(normalizedLocale) || norm.hasSuffix(".\(languageCode)") {
                    return true
                }
            } else if let nested = value as? NSDictionary {
                if assetPlistMatchesLocale(dict: nested, normalizedLocale: normalizedLocale, languageCode: languageCode) {
                    return true
                }
            } else if let arr = value as? [String] {
                for item in arr {
                    let norm = item.replacingOccurrences(of: "-", with: "_").lowercased()
                    if norm == normalizedLocale || norm == languageCode {
                        return true
                    }
                }
            }
        }
        return false
    }

    private func totalSpeechAssetsSizeBytes() -> UInt64 {
        let root = "/System/Library/AssetsV2/com_apple_MobileAsset_UAF_Speech_AutomaticSpeechRecognition"
        return directorySizeBytes(root) ?? 0
    }

    private func containsAneArtifacts(in dir: String) -> Bool {
        guard let enumerator = FileManager.default.enumerator(atPath: dir) else { return false }
        for case let item as String in enumerator {
            if item.contains("ane_compile") || item.hasSuffix(".hwx") {
                return true
            }
        }
        return false
    }

    private func directorySizeBytes(_ dir: String) -> UInt64? {
        guard let enumerator = FileManager.default.enumerator(atPath: dir) else { return nil }
        var total: UInt64 = 0
        for case let item as String in enumerator {
            let full = "\(dir)/\(item)"
            if let attrs = try? FileManager.default.attributesOfItem(atPath: full),
               let size = attrs[.size] as? NSNumber {
                total += size.uint64Value
            }
        }
        return total > 0 ? total : nil
    }
    #endif
}
