import Foundation
import Darwin

@main
struct TrackdubAppleWorkerMain {
    static func main() async {
        // Duplicate original stdout file descriptor for line-delimited JSON protocol responses
        // and redirect fd 1 (STDOUT_FILENO) to stderr so third-party Swift library `print(...)`
        // diagnostics (e.g. MLXAudioTTS, WhisperKit, FluidAudio) never corrupt protocol JSON.
        let rawProtocolFd = dup(STDOUT_FILENO)
        if rawProtocolFd >= 0 {
            _ = dup2(STDERR_FILENO, STDOUT_FILENO)
        }
        let protocolHandle = FileHandle(
            fileDescriptor: rawProtocolFd >= 0 ? rawProtocolFd : STDOUT_FILENO,
            closeOnDealloc: rawProtocolFd >= 0
        )

        let speechService = SpeechAnalyzerService()
        let fluidAudioService = FluidAudioService()
        let parakeetService = FluidAudioParakeetService()
        let kokoroService = FluidAudioKokoroService()
        let whisperKitService = WhisperKitService()
        let mlxService = MlxQwen3Service()

        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        let decoder = JSONDecoder()

        let args = Array(CommandLine.arguments.dropFirst())
        if let reqJsonIndex = args.firstIndex(of: "--request-json"), reqJsonIndex + 1 < args.count {
            let raw = args[reqJsonIndex + 1]
            _ = await processSingleLine(
                raw,
                speechService: speechService,
                fluidAudioService: fluidAudioService,
                parakeetService: parakeetService,
                kokoroService: kokoroService,
                whisperKitService: whisperKitService,
                mlxService: mlxService,
                decoder: decoder,
                encoder: encoder,
                protocolHandle: protocolHandle
            )
            return
        }

        if let cmdIndex = args.firstIndex(of: "--command"), cmdIndex + 1 < args.count {
            let command = args[cmdIndex + 1]
            let engineFamily = valueAfter("--engine-family", in: args) ?? AppleWorkerConstants.speechAnalyzerEngineFamily
            let locale = valueAfter("--locale", in: args)
            let audioPath = valueAfter("--audio-path", in: args)
            let modelDirectory = valueAfter("--model-directory", in: args)
            let modelVariant = valueAfter("--model-variant", in: args)
            let text = valueAfter("--text", in: args)
            let outputAudioPath = valueAfter("--output-audio-path", in: args)
            let voiceId = valueAfter("--voice", in: args)
            let segments = debugCommandSegments(command: command, text: text)
            if command.lowercased() == "translate" && segments == nil {
                // Meaningful error for invalid input instead of a bare missing_segments
                // rejection from the handler.
                let invalid = WorkerResponse(
                    id: "cli",
                    protocolVersion: AppleWorkerConstants.protocolVersion,
                    workerVersion: AppleWorkerConstants.workerVersion,
                    backendId: AppleWorkerConstants.backendId,
                    ok: false,
                    error: WorkerError(
                        code: "missing_text",
                        message: "'translate' command mode requires --text <text>; the debug segments are derived from it.",
                        retryable: false,
                        detail: nil
                    ),
                    probe: nil,
                    acquire: nil,
                    transcribe: nil,
                    memory: nil,
                    acceleration: nil
                )
                emit(invalid, encoder: encoder, protocolHandle: protocolHandle)
                exit(1)
            }
            let req = WorkerRequest(
                id: "cli",
                command: command,
                engineFamily: engineFamily,
                locale: locale,
                audioPath: audioPath,
                modelDirectory: modelDirectory,
                modelVariant: modelVariant,
                sourceLanguage: valueAfter("--source-language", in: args),
                targetLanguage: valueAfter("--target-language", in: args),
                text: text,
                segments: segments,
                voiceId: voiceId,
                outputAudioPath: outputAudioPath,
                timeoutSeconds: nil,
                maxCacheGb: nil,
                requestedAcceleration: valueAfter("--acceleration", in: args),
                includeVolatileResults: true,
                failOnEmptyFinal: true
            )
            let resp = await dispatch(
                req,
                speechService: speechService,
                fluidAudioService: fluidAudioService,
                parakeetService: parakeetService,
                kokoroService: kokoroService,
                whisperKitService: whisperKitService,
                mlxService: mlxService
            )
            emit(resp, encoder: encoder, protocolHandle: protocolHandle)
            exit(resp.ok ? 0 : 1)
        }

        // Line-delimited JSON stdin/stdout protocol loop.
        while let line = readLine(strippingNewline: true) {
            let trimmed = line.trimmingCharacters(in: .whitespacesAndNewlines)
            if trimmed.isEmpty {
                continue
            }
            let shouldContinue = await processSingleLine(
                trimmed,
                speechService: speechService,
                fluidAudioService: fluidAudioService,
                parakeetService: parakeetService,
                kokoroService: kokoroService,
                whisperKitService: whisperKitService,
                mlxService: mlxService,
                decoder: decoder,
                encoder: encoder,
                protocolHandle: protocolHandle
            )
            if !shouldContinue {
                break
            }
        }
    }

    private static func valueAfter(_ flag: String, in args: [String]) -> String? {
        guard let idx = args.firstIndex(of: flag), idx + 1 < args.count else { return nil }
        return args[idx + 1]
    }

    /// Segments for `--command translate` debug mode. The JSON protocol carries segments
    /// explicitly; command mode has no JSON payload, so the segments handleTranslate
    /// requires are derived from `--text` as a single whole-input segment (timestamps are
    /// not meaningful for bare text and default to 0). Returns nil when the command is not
    /// translate or the text is blank, so the caller can emit a clear usage error.
    static func debugCommandSegments(command: String, text: String?) -> [TranslationSegmentInputPayload]? {
        guard command.lowercased() == "translate" else { return nil }
        guard let text, !text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else { return nil }
        return [TranslationSegmentInputPayload(index: 0, startSeconds: 0, endSeconds: 0, text: text)]
    }

    private static func dispatch(
        _ request: WorkerRequest,
        speechService: SpeechAnalyzerService,
        fluidAudioService: FluidAudioService,
        parakeetService: FluidAudioParakeetService,
        kokoroService: FluidAudioKokoroService,
        whisperKitService: WhisperKitService,
        mlxService: MlxQwen3Service
    ) async -> WorkerResponse {
        let family = (request.engineFamily ?? AppleWorkerConstants.speechAnalyzerEngineFamily).lowercased()
        switch family {
        case AppleWorkerConstants.fluidAudioEngineFamily:
            return await fluidAudioService.handle(request)
        case AppleWorkerConstants.fluidAudioParakeetEngineFamily:
            return await parakeetService.handle(request)
        case AppleWorkerConstants.fluidAudioKokoroEngineFamily:
            return await kokoroService.handle(request)
        case AppleWorkerConstants.whisperKitEngineFamily:
            return await whisperKitService.handle(request)
        case AppleWorkerConstants.mlxQwen3TranslationEngineFamily:
            return await mlxService.handle(request, isTranslation: true)
        case AppleWorkerConstants.mlxQwen3TtsEngineFamily:
            return await mlxService.handle(request, isTranslation: false)
        default:
            return await speechService.handle(request)
        }
    }

    private static func processSingleLine(
        _ raw: String,
        speechService: SpeechAnalyzerService,
        fluidAudioService: FluidAudioService,
        parakeetService: FluidAudioParakeetService,
        kokoroService: FluidAudioKokoroService,
        whisperKitService: WhisperKitService,
        mlxService: MlxQwen3Service,
        decoder: JSONDecoder,
        encoder: JSONEncoder,
        protocolHandle: FileHandle
    ) async -> Bool {
        guard let data = raw.data(using: .utf8),
              let request = try? decoder.decode(WorkerRequest.self, from: data) else {
            let invalid = WorkerResponse(
                id: nil,
                protocolVersion: AppleWorkerConstants.protocolVersion,
                workerVersion: AppleWorkerConstants.workerVersion,
                backendId: AppleWorkerConstants.backendId,
                ok: false,
                error: WorkerError(code: "invalid_json", message: "Request was not valid WorkerRequest JSON.", retryable: false, detail: nil),
                probe: nil,
                acquire: nil,
                transcribe: nil,
                diarize: nil,
                memory: nil,
                acceleration: nil
            )
            emit(invalid, encoder: encoder, protocolHandle: protocolHandle)
            return true
        }

        let cmd = request.command.lowercased()
        if cmd == "shutdown" {
            return false
        }

        if cmd == "cancel" {
            await speechService.requestCancel()
            await fluidAudioService.requestCancel()
            await parakeetService.requestCancel()
            await kokoroService.requestCancel()
            await whisperKitService.requestCancel()
            await mlxService.requestCancel()
            let ack = WorkerResponse(
                id: request.id,
                protocolVersion: AppleWorkerConstants.protocolVersion,
                workerVersion: AppleWorkerConstants.workerVersion,
                backendId: AppleWorkerConstants.backendId,
                ok: true,
                error: nil,
                probe: nil,
                acquire: nil,
                transcribe: nil,
                diarize: nil,
                memory: nil,
                acceleration: nil
            )
            emit(ack, encoder: encoder, protocolHandle: protocolHandle)
            return true
        }

        let response = await dispatch(
            request,
            speechService: speechService,
            fluidAudioService: fluidAudioService,
            parakeetService: parakeetService,
            kokoroService: kokoroService,
            whisperKitService: whisperKitService,
            mlxService: mlxService
        )
        emit(response, encoder: encoder, protocolHandle: protocolHandle)
        return true
    }

    private static func emit(_ response: WorkerResponse, encoder: JSONEncoder, protocolHandle: FileHandle) {
        do {
            var data = try encoder.encode(response)
            data.append(0x0A)
            try protocolHandle.write(contentsOf: data)
        } catch {
            let detail = error.localizedDescription.replacingOccurrences(of: "\"", with: "'")
            fputs("trackdub-apple-worker: failed to encode WorkerResponse: \(error)\n", stderr)
            fflush(stderr)
            let fallback = "{\"backendId\":\"\(AppleWorkerConstants.backendId)\",\"error\":{\"code\":\"serialization_failed\",\"detail\":\"\(detail)\",\"message\":\"Failed to serialize WorkerResponse JSON.\",\"retryable\":false},\"ok\":false,\"protocolVersion\":\"\(AppleWorkerConstants.protocolVersion)\",\"workerVersion\":\"\(AppleWorkerConstants.workerVersion)\"}\n"
            if let fallbackData = fallback.data(using: .utf8) {
                try? protocolHandle.write(contentsOf: fallbackData)
            }
        }
    }
}
