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

## Engine family routing status (next-wave families)

The five next-wave families below are registered as adapters in
`CompositionRoot.Inference.AddEngineAdapters` and are directly constructible (tests,
benchmark runners, the standalone worker), but they are **not reachable through explicit
model selection** in product runs yet:

| Engine family | Adapter registered | Bundled manifest entry | Plan / route contributor | Reachable via explicit selection |
| --- | --- | --- | --- | --- |
| `fluid-audio-parakeet` | yes (`FluidAudioParakeetTranscriptionEngine`) | no | no | no |
| `fluid-audio-kokoro` | yes (`FluidAudioKokoroTtsEngine`) | no | no | no |
| `whisperkit` | yes (`WhisperKitTranscriptionEngine`) | no | no | no |
| `mlx-qwen3-translation` | yes (`MlxQwen3TranslationEngine`) | no | no | no |
| `mlx-qwen3-tts` | yes (`MlxQwen3TtsEngine`) | no | no | no |

Why: the pipeline chooses a model before it chooses an adapter.
`RuntimePlannerRankingStrategy` ranks bundled manifest entries, and
`InferenceEngineAdapterSelector.SelectForPlan` matches the adapter by the planned engine
family. `AppleNativeRuntimePlanContributor` currently contributes plans only for
`speech-analyzer` (ASR) and `fluid-audio` (diarization). With no manifest entry for a
family, an explicit model alias cannot resolve: with `RequirePreferredModelAlias=true` the
alias is rejected as unregistered; without it the preference falls back to the ONNX
default. Registration alone never marks an engine ready (provider registered != model
downloaded != stage ran != stage succeeded).

### License and artifact evidence (verified 2026-12-27 via the Hugging Face API)

No manifest entries were added for these families because Model Governance requires
verified artifacts and commercial-use licenses, and the evidence is incomplete:

| Family | Pinned source | License (HF API) | Artifact hash | Verdict |
| --- | --- | --- | --- | --- |
| `fluid-audio-parakeet` | `FluidInference/parakeet-tdt-0.6b-v3-coreml` @ `v3` | `cc-by-4.0` | none (`WeightsSha256` null; `v3` is not a git ref: branches `[main]`, tags `[]`) | not verifiable |
| `fluid-audio-kokoro` | `FluidInference/kokoro-82m-coreml-v3` | repo returns HTTP 401 (inaccessible) | none | license unverifiable |
| `whisperkit` | `argmaxinc/whisperkit-coreml` @ variant `openai_whisper-large-v3-v20240930_turbo_632MB` | `mit` | none (variant name is not a git ref; `WeightsSha256` null) | not verifiable |
| `mlx-qwen3-translation` | `mlx-community/Qwen3-4B-Instruct-2507-4bit` @ `50d427756c6b1b2fe0c0a10f67fbda1fc8e82c1b` | `apache-2.0` | pinned SHA matches repo HEAD; `WeightsSha256` present | license OK; per-file artifact hashes still require download verification on macOS |
| `mlx-qwen3-tts` | `mlx-community/Qwen3-TTS-12Hz-0.6B-CustomVoice-8bit` @ `049ef77fe8816b536193c0c25f9a214d17921282` | `apache-2.0` | pinned SHA matches repo HEAD; `WeightsSha256` present | license OK; per-file artifact hashes still require download verification on macOS |

Note: the worker's Kokoro metadata constant names `FluidInference/kokoro-82m-coreml-v3`,
but the pinned FluidAudio SDK downloads Kokoro v3 assets from
`FluidInference/kokoro-82m-coreml` (apache-2.0). The `-v3` repo name returns HTTP 401 and
should be corrected when manifest entries are added.

### Remaining work to make the families selectable

1. Verify each model's exact artifacts (download + SHA-256 on macOS) and commercial-use
   license, then add bundled manifest entries with `commercial_use_verified: true` — only
   for entries whose evidence is complete. Do not invent model metadata.
2. Extend `AppleNativeRuntimePlanContributor` (and add a translation route contributor for
   `mlx-qwen3-translation`) to cover the five families through the existing policy seams.
3. Add production-composition tests that exercise explicit selection through the planner
   and routed engines, and verify automatic ONNX defaults stay unchanged.
