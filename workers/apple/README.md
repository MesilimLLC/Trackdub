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
# List the auto-generated schemes (SwiftPM names them after the package/target,
# not the product), then build with one of them — the package scheme builds
# everything including the MLX Metal shader bundle (mlx.metallib):
xcodebuild -list
xcodebuild build -scheme TrackdubAppleWorker-Package -destination 'platform=OS X' -configuration Release -derivedDataPath .xcodebuild CODE_SIGNING_ALLOWED=NO

# SwiftPM CLI fallback (cannot compile MLX Metal shaders — requires mlx.metallib
# colocated with the binary or MLX_METALLIB set for MLX engines):
swift build -c release
```

`scripts/benchmark-kit/build-apple-worker.sh` automates this: it discovers the
schemes via `xcodebuild -list`, tries them in preference order, and fails loudly
when no mlx.metallib can be produced or supplied.

Hosted CI runners on macOS 15 compile cleanly with the macOS 26+ SpeechAnalyzer code path guarded by `#if compiler(>=6.2) && canImport(Speech)` and `@available(macOS 26.0, *)`.

## SpeechAnalyzer and FluidAudio product eligibility

On macOS 26 or later, SpeechAnalyzer is a documented OS-provided service. Trackdub
invokes Apple's Speech and AssetInventory APIs, which manage and update the local
assets; Trackdub does not copy, mirror, redistribute or claim a hash for them.
Commercial application use was reviewed against the [Apple Developer Program
License Agreement](https://developer.apple.com/support/terms/apple-developer-program-license-agreement/)
and [AssetInventory documentation](https://developer.apple.com/documentation/speech/assetinventory).

The bundled catalog makes `speech-analyzer` and `apple/speech-analyzer` explicit
ASR selections. The source language must be declared in the manifest and the
worker must confirm the locale and asset status before the plan is runnable.

FluidAudio diarization is limited to the two exact legacy Core ML bundles
(`pyannote_segmentation.mlmodelc`, `wespeaker_v2.mlmodelc`) under MIT and
CC-BY-4.0 respectively. The pinned downloader and planner verify every byte-bearing
file against the ten expected SHA-256 digests; no floating revision or alternate
bundle is accepted. See [license and attribution evidence](../../docs/legal/APPLE_NATIVE_MODEL_CLEARANCE.md).
The worker does not select CampPlus or Sortformer. The manifest's commercial-safe,
capability, and locale gates remain mandatory; a benchmark pass is not a license grant.

## Engine family routing status (next-wave families)

The five next-wave families below are registered as adapters in
`CompositionRoot.Inference.AddEngineAdapters` and are directly constructible (tests,
benchmark runners, the standalone worker). Two are now reachable through explicit model
selection; three remain blocked by upstream artifact-pinning gaps:

| Engine family | Adapter registered | Bundled manifest entry | Plan / route contributor | Reachable via explicit selection |
| --- | --- | --- | --- | --- |
| `fluid-audio-parakeet` | yes (`FluidAudioParakeetTranscriptionEngine`) | no | no | no |
| `fluid-audio-kokoro` | yes (`FluidAudioKokoroTtsEngine`) | no | no | no |
| `whisperkit` | yes (`WhisperKitTranscriptionEngine`) | no | no | no |
| `mlx-qwen3-translation` | yes (`MlxQwen3TranslationEngine`) | yes | yes (plan gate + `AppleNativeTranslationRouteContributor`) | yes |
| `mlx-qwen3-tts` | yes (`MlxQwen3TtsEngine`) | yes | yes (plan gate; execution is planner-driven via `RoutedTtsEngine`) | yes |

How selection works for the enabled families: the pipeline chooses a model before it
chooses an adapter. `AppleNativeRuntimePlanContributor` claims explicit aliases that
resolve to the family's manifest entry for the matching stage (`Translation` ->
`mlx-qwen3-translation`, `Tts` -> `mlx-qwen3-tts`), gated by the entry's license metadata.
TTS execution is planner-driven (`RoutedTtsEngine` -> `InferenceEngineAdapterSelector`
matches the planned engine family). Translation execution is router-driven, so
`AppleNativeTranslationRouteContributor` (registered as an `ITranslationRouteContributor`
in the `CompositeTranslationLanguageRouter`) claims the same explicit aliases, probes the
worker for asset status, and emits a route whose engine family selects
`MlxQwen3TranslationEngine`. Both entries are `explicit_selection_only` with no ONNX
download files and no language-pair coverage, so automatic ONNX routing, the ONNX
translation provisioner, and the manifest planner never select them; an explicit alias
that no contributor claims still fails with an explicit unavailable error rather than
silently falling back to a different model. Registration alone never marks an engine
ready (provider registered != model downloaded != stage ran != stage succeeded): readiness
comes from a live worker probe, and acquisition runs through the existing
`RuntimeModelBootstrapService.AcquireAppleAssetAsync` path.

### License and artifact evidence (verified 2026-12-27 via the Hugging Face API)

| Family | Pinned source | License (HF API) | Artifact hash | Verdict |
| --- | --- | --- | --- | --- |
| `mlx-qwen3-translation` | `mlx-community/Qwen3-4B-Instruct-2507-4bit` @ `50d427756c6b1b2fe0c0a10f67fbda1fc8e82c1b` | `apache-2.0` | HF LFS sha256 of `model.safetensors` at the pinned revision equals `AppleWorkerConstants.MlxQwen3TranslationWeightsSha256` | verified; manifest entry added |
| `mlx-qwen3-tts` | `mlx-community/Qwen3-TTS-12Hz-0.6B-CustomVoice-8bit` @ `049ef77fe8816b536193c0c25f9a214d17921282` | `apache-2.0` | HF LFS sha256 of `model.safetensors` at the pinned revision equals `AppleWorkerConstants.MlxQwen3TtsWeightsSha256` | verified; manifest entry added |
| `fluid-audio-parakeet` | SDK `Repo.revision` returns `main` for `.parakeetV3` (only `.diarizer`/`.phonon25` are SHA-pinned) | `cc-by-4.0` (repo card) | none — no pinned revision exists upstream | blocked: artifacts track mutable `main`; pinning would be invented metadata |
| `fluid-audio-kokoro` | SDK pins v3 assets at `FluidInference/kokoro-82m-coreml` @ `8707eee7982d47e7d8010b20af482dff78ef3ca4` (revision exists), plus base `006395f6...` and vocoder `89102029...` revisions | `apache-2.0` | per-file hashes live in the SDK's v3 manifest | blocked in this PR: the asset set spans three pinned revisions the single-revision manifest schema cannot represent, and the worker metadata constant names the inaccessible `FluidInference/kokoro-82m-coreml-v3` (HTTP 401) instead of the real repo |
| `whisperkit` | `argmaxinc/whisperkit-coreml` @ variant folder names; the download passes no revision to `WhisperKitConfig` (`WhisperKitPackageRevision` is reported metadata only) | `mit` | none — variant contents track mutable `main` | blocked: no pinned revision exists upstream |

### Remaining work for the blocked families

1. `fluid-audio-parakeet` / `whisperkit`: upstream must pin model revisions (SDK change or
   worker-side pinned download); only then can exact artifacts be verified and manifest
   entries added. Do not invent model metadata in the meantime.
2. `fluid-audio-kokoro`: correct the worker metadata constant to
   `FluidInference/kokoro-82m-coreml`, decide how the manifest represents a three-revision
   asset set (schema extension or per-file `download_files` with the SDK v3 manifest
   hashes), verify the files, then add the entry and extend the Tts plan gate.
3. All Swift changes are compile- and behavior-verified by CI on macOS runners only; this
   host is Windows with no Swift toolchain.
