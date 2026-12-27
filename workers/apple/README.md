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

`TrackdubAppleWorkerMain` duplicates original `STDOUT_FILENO` before redirecting `fd 1` to `STDERR_FILENO` so third-party Swift library `print(...)` calls never corrupt the line-delimited JSON protocol stream.
