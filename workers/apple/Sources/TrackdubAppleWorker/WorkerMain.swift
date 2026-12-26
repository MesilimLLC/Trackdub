import Foundation
import Darwin

@main
struct TrackdubAppleWorkerMain {
    static func main() async {
        let service = SpeechAnalyzerService()
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        let decoder = JSONDecoder()

        let args = Array(CommandLine.arguments.dropFirst())
        if let reqJsonIndex = args.firstIndex(of: "--request-json"), reqJsonIndex + 1 < args.count {
            let raw = args[reqJsonIndex + 1]
            _ = await processSingleLine(raw, service: service, decoder: decoder, encoder: encoder)
            return
        }

        if let cmdIndex = args.firstIndex(of: "--command"), cmdIndex + 1 < args.count {
            let command = args[cmdIndex + 1]
            let locale = valueAfter("--locale", in: args)
            let audioPath = valueAfter("--audio-path", in: args)
            let req = WorkerRequest(
                id: "cli",
                command: command,
                engineFamily: AppleWorkerConstants.speechAnalyzerEngineFamily,
                locale: locale,
                audioPath: audioPath,
                timeoutSeconds: nil,
                maxCacheGb: nil,
                requestedAcceleration: valueAfter("--acceleration", in: args),
                includeVolatileResults: true,
                failOnEmptyFinal: true
            )
            let resp = await service.handle(req)
            emit(resp, encoder: encoder)
            exit(resp.ok ? 0 : 1)
        }

        // Line-delimited JSON stdin/stdout protocol loop.
        while let line = readLine(strippingNewline: true) {
            let trimmed = line.trimmingCharacters(in: .whitespacesAndNewlines)
            if trimmed.isEmpty {
                continue
            }
            let shouldContinue = await processSingleLine(trimmed, service: service, decoder: decoder, encoder: encoder)
            if !shouldContinue {
                break
            }
        }
    }

    private static func valueAfter(_ flag: String, in args: [String]) -> String? {
        guard let idx = args.firstIndex(of: flag), idx + 1 < args.count else { return nil }
        return args[idx + 1]
    }

    private static func processSingleLine(
        _ raw: String,
        service: SpeechAnalyzerService,
        decoder: JSONDecoder,
        encoder: JSONEncoder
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
                memory: nil,
                acceleration: nil
            )
            emit(invalid, encoder: encoder)
            return true
        }

        let cmd = request.command.lowercased()
        if cmd == "shutdown" {
            return false
        }

        if cmd == "cancel" {
            await service.requestCancel()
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
                memory: nil,
                acceleration: nil
            )
            emit(ack, encoder: encoder)
            return true
        }

        let response = await service.handle(request)
        emit(response, encoder: encoder)
        return true
    }

    private static func emit(_ response: WorkerResponse, encoder: JSONEncoder) {
        do {
            let data = try encoder.encode(response)
            guard let json = String(data: data, encoding: .utf8) else {
                throw NSError(domain: "TrackdubAppleWorker", code: 1, userInfo: [NSLocalizedDescriptionKey: "Failed to convert encoded response to UTF-8."])
            }
            print(json)
            fflush(stdout)
        } catch {
            let detail = error.localizedDescription.replacingOccurrences(of: "\"", with: "'")
            fputs("trackdub-apple-worker: failed to encode WorkerResponse: \(error)\n", stderr)
            fflush(stderr)
            let fallback = "{\"backendId\":\"\(AppleWorkerConstants.backendId)\",\"error\":{\"code\":\"serialization_failed\",\"detail\":\"\(detail)\",\"message\":\"Failed to serialize WorkerResponse JSON.\",\"retryable\":false},\"ok\":false,\"protocolVersion\":\"\(AppleWorkerConstants.protocolVersion)\",\"workerVersion\":\"\(AppleWorkerConstants.workerVersion)\"}"
            print(fallback)
            fflush(stdout)
        }
    }
}
