# Trackdub Apple Native Worker (`trackdub-apple-worker`)

Versioned native Swift worker for Apple on-device inference backends (`backendId = "apple-native"`).

## Capabilities

- **PR 4 (`speech-analyzer`)**: `probe`, `acquire`, and `transcribe` using Apple's official `Speech` framework (`SpeechAnalyzer`, `SpeechTranscriber`, `AssetInventory`, macOS 26+).
- **No ONNX or Python dependencies**: builds with standard Apple CommandLineTools / SwiftPM only.

## Protocol

Line-delimited JSON over `stdin`/`stdout` (or single-shot `--request-json <json>` / `--command probe`).
Every response includes:

- `protocolVersion` (`"1.0"`)
- `workerVersion` (`"0.1.0"`)
- `backendId` (`"apple-native"`)
- `ok` (`true` / `false`) and structured `error` (`code`, `message`, `retryable`)
- `memory` (`clientRssBytes`, `clientPhysicalFootprintBytes`, `systemUmaTotalBytes`, `systemUmaAvailableBytes`, `unavailableTelemetry: ["localspeechrecognition.xpc"]`)
- `acceleration` (`requested`, `planned`, `verified` — always `null` without runtime proof, `verificationLevel`)

## Build

```bash
cd workers/apple
swift build -c release
```

Hosted CI runners on macOS 15 compile cleanly with the macOS 26+ SpeechAnalyzer code path guarded by `#if compiler(>=6.2) && canImport(Speech)` and `@available(macOS 26.0, *)`.
