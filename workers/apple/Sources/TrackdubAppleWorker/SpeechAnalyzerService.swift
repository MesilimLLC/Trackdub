import Foundation
import AVFoundation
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
                return errorResponse(id: request.id, code: "invalid_input", message: "audioPath is required.", retryable: false)
            }
            guard FileManager.default.fileExists(atPath: audioPath) else {
                return errorResponse(id: request.id, code: "invalid_input", message: "Audio file not found: \(audioPath)", retryable: false)
            }

            let localeId = request.locale ?? "en_US"
            let locale = Locale(identifier: localeId)
            let supported = await SpeechTranscriber.supportedLocales
            guard supported.contains(where: { $0.identifier.caseInsensitiveCompare(localeId) == .orderedSame }) else {
                return errorResponse(id: request.id, code: "unsupported_locale", message: "Locale '\(localeId)' is not supported.", retryable: false)
            }

            let transcriber = SpeechTranscriber(locale: locale, preset: .timeIndexedTranscriptionWithAlternatives)
            let status = await AssetInventory.status(forModules: [transcriber])
            guard status == .installed else {
                return errorResponse(
                    id: request.id,
                    code: "missing_asset",
                    message: "SpeechAnalyzer asset for locale '\(localeId)' is not installed (status: \(describeAssetStatus(status))).",
                    retryable: false
                )
            }

            let audioFile: AVAudioFile
            do {
                audioFile = try AVAudioFile(forReading: URL(fileURLWithPath: audioPath))
            } catch {
                return errorResponse(id: request.id, code: "invalid_input", message: "Failed to open audio file: \(error.localizedDescription)", retryable: false)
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
                    retryable: false
                )
            }

            // Guard against silent empty-output defect (e.g. 8kHz input when 16kHz is required).
            if Int(compatibleFormat.sampleRate) != sampleRate || Int(compatibleFormat.channelCount) != channels {
                return errorResponse(
                    id: request.id,
                    code: "incompatible_audio_format",
                    message: "Input audio format (\(sampleRate)Hz, \(channels)ch) does not match SpeechAnalyzer required format (\(Int(compatibleFormat.sampleRate))Hz, \(Int(compatibleFormat.channelCount))ch).",
                    retryable: false
                )
            }

            let analyzer = SpeechAnalyzer(modules: [transcriber])
            let includeVolatile = request.includeVolatileResults ?? true
            let failOnEmptyFinal = request.failOnEmptyFinal ?? true

            var finalSegments: [TranscriptSegmentPayload] = []
            var volatileSegments: [TranscriptSegmentPayload] = []
            let collectorTask = Task {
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
                        finalSegments.append(payload)
                    } else if includeVolatile {
                        volatileSegments.append(payload)
                    }
                }
            }

            let prepareStart = Date()
            do {
                try await analyzer.prepareToAnalyze(in: compatibleFormat)
            } catch {
                collectorTask.cancel()
                return errorResponse(id: request.id, code: "prepare_failed", message: "prepareToAnalyze failed: \(error.localizedDescription)", retryable: true)
            }
            let prepareMs = Date().timeIntervalSince(prepareStart) * 1000.0

            let analyzeStart = Date()
            do {
                let frameCapacity: AVAudioFrameCount = 16_000
                let stream = AsyncStream<AnalyzerInput> { continuation in
                    Task {
                        while !(await self.isCancelled()) {
                            guard let buffer = AVAudioPCMBuffer(pcmFormat: inputFormat, frameCapacity: frameCapacity) else {
                                break
                            }
                            do {
                                try audioFile.read(into: buffer)
                            } catch {
                                break
                            }
                            if buffer.frameLength == 0 {
                                break
                            }
                            continuation.yield(AnalyzerInput(buffer: buffer))
                        }
                        continuation.finish()
                    }
                }
                _ = try await analyzer.analyzeSequence(from: stream)
            } catch {
                collectorTask.cancel()
                return errorResponse(id: request.id, code: "analyze_failed", message: "analyzeSequence failed: \(error.localizedDescription)", retryable: true)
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
                    return errorResponse(id: request.id, code: "finalize_failed", message: "finalizeAndFinishThroughEndOfInput failed: \(error.localizedDescription)", retryable: true)
                }
            }
            let finalizeMs = Date().timeIntervalSince(finalizeStart) * 1000.0

            _ = try? await collectorTask.value

            if !cancelled && failOnEmptyFinal && finalSegments.isEmpty {
                return errorResponse(
                    id: request.id,
                    code: "empty_final_transcript",
                    message: "SpeechAnalyzer completed with zero final segments (potential format or asset defect).",
                    retryable: false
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
            retryable: false
        )
    }

    private func errorResponse(id: String?, code: String, message: String, retryable: Bool, detail: String? = nil) -> WorkerResponse {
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
            memory: SystemTelemetry.captureMemorySnapshot(includeXpcUnavailable: true),
            acceleration: WorkerAccelerationEvidence(
                requested: "automatic",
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
        let lang = localeIdentifier.split(separator: "_").first.map(String.init)?.lowercased() ?? "en"
        let root = "/System/Library/AssetsV2/com_apple_MobileAsset_UAF_Speech_AutomaticSpeechRecognition"
        let fm = FileManager.default
        guard let entries = try? fm.contentsOfDirectory(atPath: root) else {
            return ("com.apple.speech.asr.transcription.\(lang)", nil, nil, false)
        }
        for entry in entries where entry.hasSuffix(".asset") {
            let plistPath = "\(root)/\(entry)/Info.plist"
            if let dict = NSDictionary(contentsOfFile: plistPath) {
                let version = (dict["CFBundleShortVersionString"] as? String) ?? (dict["CFBundleVersion"] as? String)
                let assetDataDir = "\(root)/\(entry)/AssetData"
                let hasAne = containsAneArtifacts(in: assetDataDir)
                return ("com.apple.speech.asr.transcription.\(lang)", version, directorySizeBytes(assetDataDir), hasAne)
            }
        }
        return ("com.apple.speech.asr.transcription.\(lang)", nil, nil, false)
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
