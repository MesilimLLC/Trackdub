# Trackdub Apple Native Worker (`trackdub-apple-worker`)

Standalone macOS Swift worker (`workerVersion: 0.3.0`, line-delimited JSON stdin/stdout `protocolVersion: 1.0`) powering Trackdub's Apple Silicon (`apple-native`) inference backends across Core ML / ANE and Metal / MLX:

| Engine Family (`engineFamily`) | Stage | Upstream Model / Asset | Commands | Acceleration & Memory Notes |
| --- | --- | --- | --- | --- |
| `speech-analyzer` | ASR | Apple `SpeechAnalyzer` OS asset | `probe`, `acquire`, `transcribe` | Runs in `localspeechrecognition.xpc` (`Unverified` runtime dispatch) |
| `fluid-audio` | Diarization | `FluidInference/speaker-diarization-coreml` | `probe`, `acquire`, `diarize` | `CompilePlanOnly` (`MLComputePlan`); excludes `campplus` |
| `fluid-audio-parakeet` | ASR | `FluidInference/parakeet-tdt-0.6b-v3-coreml` | `probe`, `acquire`, `transcribe` | `CompilePlanOnly` (`MLComputePlan`); ANE weights reside in `aned` (`83.2 ms` P50 on M1) |
| `fluid-audio-kokoro` | TTS | `FluidInference/kokoro-82m-coreml-v3` | `probe`, `acquire`, `synthesize` | OS-safe Core ML compute routing (`326.2 ms` P50 / `0.063` RTF on M1) |
| `whisperkit` | ASR | `argmaxinc/whisperkit-coreml` | `probe`, `acquire`, `transcribe` | Defaults to palettized `openai_whisper-large-v3-v20240930_turbo_632MB` (`925.7 ms` P50 on M1) instead of `3.05 GB` FP16 |
| `mlx-qwen3-translation` | Translation | `mlx-community/Qwen3-4B-Instruct-2507-4bit` | `probe`, `acquire`, `translate` | SHA-256-verified snapshot on Metal GPU (`1.61 s` P50 on M1; flushes MLX Metal cache post-request) |
| `mlx-qwen3-tts` | TTS | `mlx-community/Qwen3-TTS-12Hz-0.6B-CustomVoice-8bit` | `probe`, `acquire`, `synthesize` | SHA-256-verified snapshot on Metal GPU (`0.73` RTF on 16 GiB M1; flushes MLX Metal cache post-request) |

## Building on macOS (Apple Silicon)

```bash
cd workers/apple
# Full build including MLX Metal shader bundle (mlx.metallib):
xcodebuild build -scheme trackdub-apple-worker -destination 'platform=OS X' -configuration Release -derivedDataPath .xcodebuild CODE_SIGNING_ALLOWED=NO

# SwiftPM CLI fallback (requires mlx.metallib colocated with the binary or MLX_METALLIB set for MLX engines):
swift build -c release
```

Hosted CI runners on macOS 15 compile cleanly with the macOS 26+ SpeechAnalyzer code path guarded by `#if compiler(>=6.2) && canImport(Speech)` and `@available(macOS 26.0, *)`.

## Select SpeechAnalyzer in Trackdub

Place the worker beside the CLI, use the worker bundled in the macOS benchmark kit, or set
`TRACKDUB_APPLE_WORKER_PATH` to its absolute path. On macOS 26 or later, select
`speech-analyzer` or `apple/speech-analyzer` explicitly for ASR.

```bash
trackdub dub --media ./video.mp4 --source-language en-US --target-language es \
  --model asr:speech-analyzer --model separation:sam-audio-small-onnx
```

This ASR selection uses the macOS speech asset and acquires it through the worker when needed.
An ONNX provider preference still applies to the ONNX stages. Leave off
`--require-execution-provider` when using a native Apple stage.

FluidAudio's diarization aliases resolve to the Apple worker model. Product runs report a
license block until the Core ML bundles' commercial terms are verified.
