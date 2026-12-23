# Windows TensorRT-RTX and CUDA smoke placement — 2026-12-22

**Follow-up:** [All six missing bundles were downloaded and retested cold/warm](windows-provider-smoke-missing-models-2026-12-22.md). That report supersedes the six missing-model skip results below and adds their graph placement evidence.

Trackdub revision `60d24d7d746fca7c3f7586066459e4270c59cfbc` on Windows, NVIDIA GeForce RTX 5070, driver 621.47. TensorRT-RTX EP ABI **0.5.1 cu13**, runtime **1.8.1.40**, installed at `D:\Trackdub\Providers\trt-rtx\0.5.1\cu13\win-x64`. The application process used Windows ML ORT **1.30.1**; the CUDA worker traces identify ORT **1.32.0**.

**LinML NuGet status:** latest published `LinML.Catalog` on nuget.org was **0.7.5** when checked on 2026-12-22, matching the existing `Directory.Packages.props` pin. `LinML.Contracts` also had latest **0.7.5**; it has no direct pin in `Directory.Packages.props`. `LinML.Runtime.Onnx` is not a published NuGet package. The Windows TensorRT-RTX route uses the manifest-pinned NVIDIA plugin with Windows ML, so the latest LinML catalog package was not substituted into the Windows run. [NuGet LinML.Catalog 0.7.5](https://www.nuget.org/packages/LinML.Catalog/0.7.5)

**Corrections after further review:**

- **Pass count:** 14 of 45 targets passed both phases, but only 11 did so in the original sweep. Nemotron, Parakeet and MADLAD `trt-fp16` passed on short-path retries.
- **SCRFD:** its sweep pass used a 1×1-pixel input. A [later retest](windows-fp16-conversion-2026-12-23.md#scrfd-with-the-default-allocator) of this original graph passed at 640×640 with the default allocator and no memcheck errors. The FP16 copy is blocked.
- **Silero:** the access violation came from the diagnostic profiler, not from the model or provider. The model still fails to run on TensorRT-RTX.

## Method

- The manifest installer `tools/dev/Fetch-TrtRtxEp.ps1 -InstallRoot D:/Trackdub -RuntimeIdentifier win-x64 -CudaVariant cu13` verified the manifest archive size/SHA-256 and installed the 0.5.1 bundle. `providers trt-rtx status` then reported `ready=true`, provider id `tensorrt-rtx-plugin-ep-abi`, registered from the 0.5.1 path. The user-level `TRACKDUB_TRT_RTX_EP_DIR` initially pointed at 0.5.0; it was updated to 0.5.1 after installation. Every audit process explicitly set the 0.5.1 override.
- Instrumentation was applied only in detached scratch worktree `D:\Dev\td-win-ep-placement-60d24d7d` at the audited revision. It sets ORT profiling on every session created by `OnnxExecutionSessionFactory`, flushes `EndProfiling()` before session eviction, and writes one metadata record per session with graph path, load path, requested provider, process id and ORT version. The temporary patch is [diagnostic-only.patch](evidence/windows-provider-smoke-placement-2026-12-22/diagnostic-only.patch). No routing, allow-list, admission or fallback policy was changed.
- Each cold case used a fresh model workspace with no `.epc` files and an empty per-case `TRACKDUB_ENGINE_CACHE_ROOT`. Each warm case launched a new process and reused that same workspace and cache. Source model files were hardlinked; generated EP-context files remained per-case. Elapsed times include CLI startup, profiling, smoke execution and teardown. They are single observations, not latency benchmarks.
- `Node` events were read from ORT JSON profiles. A TensorRT-RTX engine/region appears as a fused `NvTensorRTRTXExecutionProvider` event, so an event count proves actual provider execution for that graph/session; it is not a count of original ONNX nodes and does not prove every arithmetic op stayed off CPU. `0 events` means no executed node event was captured (init-only or failed before inference).
- The first sweep was interrupted by the environment at 12:47 while Chatterbox ONNX was starting. Its partial traces were preserved under `ort-interrupted` and excluded from the final result; the affected cold/warm cases were rerun and filtered by start time. [run-placement-audit.py](evidence/windows-provider-smoke-placement-2026-12-22/run-placement-audit.py) and [graph-placement.csv](evidence/windows-provider-smoke-placement-2026-12-22/graph-placement.csv) are the reproducible harness and machine-readable summary.

## Per-target summary

| Target | Model / variant | Cold | Warm |
|---|---|---|---|
| `diarization` | `cgus/diar_streaming_sortformer_4spk-v2.1-onnx` | passed 86.1s | passed 24.2s |
| `asr-whisper-small` | `openai/whisper-small` | failed 2.6s | failed 2.1s |
| `asr-whisper-medium` | `openai/whisper-medium` | failed 2.6s | failed 2.1s |
| `asr-qwen-0.6b` | `tonythethompson/qwen3-asr-0.6b-onnx` | failed 181.0s | failed 138.2s |
| `asr-qwen-1.7b` | `tonythethompson/qwen3-asr-1.7b-onnx` | failed 46.0s | failed 60.2s |
| `translation-phi` | `microsoft/Phi-4-mini-instruct-onnx @ gpu-int4` | skipped 2.6s | skipped 2.1s |
| `translation-madlad` | `google/madlad400-3b-mt @ quantized` | failed 2.7s | failed 2.1s |
| `tts-chatterbox` | `ResembleAI/chatterbox-turbo-ONNX @ fp16` | failed 16.0s | failed 14.2s |
| `asr-whisper-tiny` | `openai/whisper-tiny` | failed 2.6s | failed 2.1s |
| `asr-whisper-base` | `openai/whisper-base` | failed 2.6s | failed 2.1s |
| `asr-whisper-large-v3` | `openai/whisper-large-v3` | skipped 2.6s | skipped 2.1s |
| `asr-whisper-tiny-onnx` | `onnx-community/whisper-tiny` | passed 32.4s | passed 22.1s |
| `asr-whisper-base-onnx` | `onnx-community/whisper-base` | passed 31.6s | passed 18.0s |
| `asr-whisper-small-onnx` | `onnx-community/whisper-small` | passed 69.4s | passed 37.6s |
| `asr-whisper-medium-onnx` | `Xenova/whisper-medium` | passed 170.1s | passed 97.4s |
| `asr-whisper-large-v3-onnx` | `Xenova/whisper-large-v3` | skipped 2.1s | skipped 1.9s |
| `asr-nemotron-0.6b` | `tonythethompson/nemotron-3.5-asr-streaming-0.6b-onnx` | passed 91.6s (short-path retry; original failed) | passed 41.3s (short-path retry; original failed) |
| `asr-parakeet-tdt-0.6b-v3` | `tonythethompson/parakeet-tdt-0.6b-v3-onnx` | passed 75.9s (short-path retry; original failed) | passed 18.8s (short-path retry; original failed) |
| `text-refinement-qwen` | `tonythethompson/Qwen2.5-1.5B-Instruct` | failed 2.6s | failed 2.1s |
| `translation-madlad-trt-fp16` | `google/madlad400-3b-mt @ trt-fp16` | passed 212.0s (short-path retry; original failed) | passed 26.2s (short-path retry; original failed) |
| `translation-opus-en-es` | `onnx-community/opus-mt-en-es @ merged-decoder` | failed 2.6s | failed 2.1s |
| `translation-opus-es-en` | `onnx-community/opus-mt-es-en @ merged-decoder` | failed 2.6s | failed 2.1s |
| `translation-opus-en-fr` | `onnx-community/opus-mt-en-fr @ merged-decoder` | failed 2.6s | failed 2.1s |
| `translation-opus-en-de` | `onnx-community/opus-mt-en-de @ merged-decoder` | failed 2.6s | failed 2.1s |
| `translation-opus-en-it` | `onnx-community/opus-mt-en-it @ merged-decoder` | failed 2.6s | failed 2.1s |
| `translation-opus-en-romance` | `onnx-community/opus-mt-en-ROMANCE @ merged-decoder` | failed 2.6s | failed 2.1s |
| `translation-opus-es-fr` | `Xenova/opus-mt-es-fr @ merged-decoder` | failed 2.6s | failed 2.1s |
| `translation-opus-es-de` | `Xenova/opus-mt-es-de @ merged-decoder` | failed 2.6s | failed 2.1s |
| `translation-opus-es-it` | `Xenova/opus-mt-es-it @ merged-decoder` | failed 2.6s | failed 2.1s |
| `tts-chatterbox-onnx` | `onnx-community/chatterbox-ONNX` | failed 303.6s | failed 352.6s |
| `tts-chatterbox-multilingual` | `onnx-community/chatterbox-multilingual-ONNX` | skipped 2.8s | skipped 2.1s |
| `tts-cosyvoice` | `tonythethompson/CosyVoice-300M-ONNX` | failed 276.7s (long-timeout retry; original timed out) | failed 121.4s (long-timeout retry; original timed out) |
| `tts-qwen-0.6b-custom` | `tonythethompson/Qwen3-TTS-12Hz-0.6B-CustomVoice-ONNX` | passed 64.3s | passed 16.2s |
| `tts-qwen-1.7b-custom` | `tonythethompson/Qwen3-TTS-12Hz-1.7B-CustomVoice-ONNX` | skipped 2.3s | skipped 2.4s |
| `tts-qwen-0.6b-base` | `tonythethompson/Qwen3-TTS-12Hz-0.6B-Base-ONNX` | passed 121.7s | passed 33.5s |
| `tts-qwen-1.7b-base` | `tonythethompson/Qwen3-TTS-12Hz-1.7B-Base-ONNX` | skipped 3.3s | skipped 2.2s |
| `separation-spleeter` | `csukuangfj/sherpa-onnx-spleeter-2stems` | passed 17.1s | passed 6.7s |
| `enhancement-deepfilternet3` | `Rikorose/DeepFilterNet3` | passed 11.3s | passed 3.5s |
| `vad-silero` | `onnx-community/silero-vad` | crash 0xC0000005 (4.1s) | crash 0xC0000005 (3.2s) |
| `overlap-sepformer` | `tonythethompson/sepformer-whamr16k-onnx` | failed 9.3s | failed 9.1s |
| `align-wav2vec2` | `wav2vec2-lv60-espeak-cv-ft-onnx` | failed 28.7s | failed 23.7s |
| `align-qwen` | `qwen3-forced-aligner-0.6b-q4-onnx` | failed 71.3s | failed 58.6s |
| `lip-latentsync` | `ByteDance/LatentSync-1.6 @ fp16` | failed 2.6s | failed 2.1s |
| `face-scrfd` | `InsightFace/scrfd-500m` | passed 14.9s | passed 4.9s |
| `face-2d106` | `InsightFace/2d106det` | passed 13.4s | passed 4.2s |

## Actual per-graph node events

Only passed primary runs are listed. `EPC` in the warm graph column means the warm process loaded a generated `.epc.onnx` artifact; a source filename means it loaded the original graph. The CUDA Kokoro graph includes both CUDA and CPU events.

| Target | Graph | Cold provider events | Warm provider events | Warm loaded artifact |
|---|---|---|---|---|
| `diarization` | `model.onnx` | TRT-RTX 1 | TRT-RTX 1 | `model.epc.onnx [EPC]` |
| `asr-whisper-tiny-onnx` | `decoder_model.onnx` | TRT-RTX 1 | TRT-RTX 1 | `decoder_model.onnx` |
| `asr-whisper-tiny-onnx` | `encoder_model.onnx` | TRT-RTX 1 | TRT-RTX 1 | `encoder_model.onnx` |
| `asr-whisper-base-onnx` | `decoder_model.onnx` | TRT-RTX 1 | TRT-RTX 1 | `decoder_model.onnx` |
| `asr-whisper-base-onnx` | `encoder_model.onnx` | TRT-RTX 1 | TRT-RTX 1 | `encoder_model.onnx` |
| `asr-whisper-small-onnx` | `decoder_model.onnx` | TRT-RTX 1 | TRT-RTX 1 | `decoder_model.epc.onnx [EPC]` |
| `asr-whisper-small-onnx` | `encoder_model.onnx` | TRT-RTX 1 | TRT-RTX 1 | `encoder_model.epc.onnx [EPC]` |
| `asr-whisper-medium-onnx` | `decoder_model.onnx` | TRT-RTX 1 | TRT-RTX 1 | `decoder_model.epc.onnx [EPC]` |
| `asr-whisper-medium-onnx` | `encoder_model.onnx` | TRT-RTX 1 | TRT-RTX 1 | `encoder_model.epc.onnx [EPC]` |
| `asr-nemotron-0.6b` | `decoder_joint.onnx` | TRT-RTX 1 | TRT-RTX 1 | `decoder_joint.onnx` |
| `asr-nemotron-0.6b` | `encoder.onnx` | TRT-RTX 1 | TRT-RTX 1 | `encoder.epc.onnx [EPC]` |
| `asr-parakeet-tdt-0.6b-v3` | `decoder_joint-model.onnx` | TRT-RTX 1 | TRT-RTX 1 | `decoder_joint-model.onnx` |
| `asr-parakeet-tdt-0.6b-v3` | `encoder-model.onnx` | TRT-RTX 1 | TRT-RTX 1 | `encoder-model.epc.onnx [EPC]` |
| `asr-parakeet-tdt-0.6b-v3` | `nemo128.onnx` | 0 (no executed node event) | 0 (no executed node event) | `nemo128.onnx` |
| `translation-madlad-trt-fp16` | `decoder_model.onnx` | TRT-RTX 2 | TRT-RTX 2 | `decoder_model.epc.onnx [EPC]` |
| `translation-madlad-trt-fp16` | `encoder_model.onnx` | TRT-RTX 1 | TRT-RTX 1 | `encoder_model.epc.onnx [EPC]` |
| `tts-qwen-0.6b-custom` | `talker_prefill.onnx` | TRT-RTX 1 | TRT-RTX 1 | `talker_prefill.epc.onnx [EPC]` |
| `tts-qwen-0.6b-base` | `talker_prefill.onnx` | TRT-RTX 1 | TRT-RTX 1 | `talker_prefill.epc.onnx [EPC]` |
| `separation-spleeter` | `vocals.onnx` | TRT-RTX 1 | TRT-RTX 1 | `vocals.onnx` |
| `enhancement-deepfilternet3` | `enc.onnx` | TRT-RTX 1 | TRT-RTX 1 | `enc.onnx` |
| `face-scrfd` | `scrfd_500m.onnx` | TRT-RTX 1 | TRT-RTX 1 | `scrfd_500m.onnx` |
| `face-2d106` | `2d106det.onnx` | TRT-RTX 1 | TRT-RTX 1 | `2d106det.onnx` |
| `tts-kokoro` (CUDA) | `model.onnx` | CPU 182, CUDA 1895 | CPU 182, CUDA 1895 | `model.onnx` |

Failed run with partial execution:

| Target | Result | Cold | Warm |
|---|---|---|---|
| `tts-cosyvoice` | failed: effective provider CPU | text_encoder.onnx: TRT-RTX 1; 8 side graphs initialized with 0 executed node events | text_encoder.onnx: TRT-RTX 1; 8 side graphs initialized with 0 executed node events |

## Artifact reuse and cache observations

The table below distinguishes actual EP-context reuse from mere cache-file presence. `EPC files before warm` counts all files under the per-case model tree matching `*.epc.*`; Trackdub writes three files per graph (`.epc.onnx`, `.publish.lock`, `.stamp.json`), so three files means one graph artifact set. Runtime cache files are counted under the per-case `TRACKDUB_ENGINE_CACHE_ROOT`. A warm run with files present does not by itself prove a kernel-cache hit; the loaded graph path is the direct EP-context evidence.

| Target | Cold runtime cache files | Warm runtime cache files before | Warm EPC file count | Warm EPC-loaded graphs |
|---|---:|---:|---:|---|
| `diarization` | 1 | 1 | 3 | model.epc.onnx |
| `asr-whisper-small` | 0 | 0 | 0 | none |
| `asr-whisper-medium` | 0 | 0 | 0 | none |
| `asr-qwen-0.6b` | 2 | 2 | 0 | none |
| `asr-qwen-1.7b` | 0 | 0 | 0 | none |
| `translation-phi` | 0 | 0 | 0 | none |
| `translation-madlad` | 0 | 0 | 0 | none |
| `tts-chatterbox` | 0 | 0 | 0 | none |
| `asr-whisper-tiny` | 0 | 0 | 0 | none |
| `asr-whisper-base` | 0 | 0 | 0 | none |
| `asr-whisper-large-v3` | 0 | 0 | 0 | none |
| `asr-whisper-tiny-onnx` | 2 | 2 | 0 | none |
| `asr-whisper-base-onnx` | 2 | 2 | 0 | none |
| `asr-whisper-small-onnx` | 2 | 2 | 6 | decoder_model.epc.onnx, encoder_model.epc.onnx |
| `asr-whisper-medium-onnx` | 2 | 2 | 6 | encoder_model.epc.onnx, decoder_model.epc.onnx |
| `asr-whisper-large-v3-onnx` | 0 | 0 | 0 | none |
| `asr-nemotron-0.6b` | 2 | 2 | 3 | encoder.epc.onnx |
| `asr-parakeet-tdt-0.6b-v3` | 2 | 2 | 3 | encoder-model.epc.onnx |
| `text-refinement-qwen` | 0 | 0 | 0 | none |
| `translation-madlad-trt-fp16` | 2 | 2 | 6 | decoder_model.epc.onnx, encoder_model.epc.onnx |
| `translation-opus-en-es` | 0 | 0 | 0 | none |
| `translation-opus-es-en` | 0 | 0 | 0 | none |
| `translation-opus-en-fr` | 0 | 0 | 0 | none |
| `translation-opus-en-de` | 0 | 0 | 0 | none |
| `translation-opus-en-it` | 0 | 0 | 0 | none |
| `translation-opus-en-romance` | 0 | 0 | 0 | none |
| `translation-opus-es-fr` | 0 | 0 | 0 | none |
| `translation-opus-es-de` | 0 | 0 | 0 | none |
| `translation-opus-es-it` | 0 | 0 | 0 | none |
| `tts-chatterbox-onnx` | 0 | 0 | 0 | none |
| `tts-chatterbox-multilingual` | 0 | 0 | 0 | none |
| `tts-cosyvoice` | 8 | 8 | 12 | flow.decoder.estimator.fp32.epc.onnx, token_generator.epc.onnx, speech_tokenizer_v1.epc.onnx, text_encoder.epc.onnx |
| `tts-qwen-0.6b-custom` | 1 | 1 | 3 | talker_prefill.epc.onnx |
| `tts-qwen-1.7b-custom` | 0 | 0 | 0 | none |
| `tts-qwen-0.6b-base` | 1 | 1 | 3 | talker_prefill.epc.onnx |
| `tts-qwen-1.7b-base` | 0 | 0 | 0 | none |
| `separation-spleeter` | 1 | 1 | 0 | none |
| `enhancement-deepfilternet3` | 1 | 1 | 0 | none |
| `vad-silero` | 0 | 0 | 0 | none |
| `overlap-sepformer` | 0 | 0 | 0 | none |
| `align-wav2vec2` | 0 | 0 | 0 | none |
| `align-qwen` | 0 | 0 | 0 | none |
| `lip-latentsync` | 0 | 0 | 0 | none |
| `face-scrfd` | 1 | 1 | 0 | none |
| `face-2d106` | 1 | 1 | 0 | none |

## Failed, skipped, and blocked cases

| Targets | Cold / warm result | Reason |
|---|---|---|
| `asr-whisper-small`, `asr-whisper-medium`, `asr-whisper-tiny`, `asr-whisper-base`, `text-refinement-qwen` | failed 2.6s/failed 2.1s | Bundled GenAI exports are excluded from NvTensorRtRtx: the NvTensorRtRtx device terminated the host process in isolated retests (GenAI 0.17.1, ORT 1.31). This is an approved-export guard, not a provider-wide ban. Use cpu or cuda until a TensorRT-targeted GenAI export is retested. |
| `asr-qwen-0.6b` | failed 181.0s/failed 138.2s | Smoke test requested provider 'tensorrt-rtx' but session creation selected effective provider 'cpu'. |
| `asr-qwen-1.7b` | failed 46.0s/failed 60.2s | Session bundle needs ~21271 MB across 3 graph(s) on accelerator device 0, which exceeds its admission budget of 8957 MB. |
| `translation-phi` | skipped 2.6s/skipped 2.1s | Model alias 'microsoft/Phi-4-mini-instruct-onnx' is declared in the bundled manifest, but no ONNX entry point exists on disk. |
| `translation-madlad` | failed 2.7s/failed 2.1s | Export for engine family 'madlad' is not TensorRT-qualified: InferenceSession construction for an unqualified encoder-decoder export terminates the host process (native stack overflow). Qualify a TensorRT-built export via an isolated-process retest, or use dml or cpu. |
| `tts-chatterbox` | failed 16.0s/failed 14.2s | Smoke test requested provider 'tensorrt-rtx' but session creation selected effective provider 'dml'. |
| `asr-whisper-large-v3` | skipped 2.6s/skipped 2.1s | Model alias 'openai/whisper-large-v3' is declared in the bundled manifest, but no ONNX entry point exists on disk. |
| `asr-whisper-large-v3-onnx` | skipped 2.1s/skipped 1.9s | Model alias 'Xenova/whisper-large-v3' is declared in the bundled manifest, but no ONNX entry point exists on disk. |
| `translation-opus-en-es`, `translation-opus-es-en`, `translation-opus-en-fr`, `translation-opus-en-de`, `translation-opus-en-it`, `translation-opus-en-romance`, `translation-opus-es-fr`, `translation-opus-es-de`, `translation-opus-es-it` | failed 2.6s/failed 2.1s | Export for engine family 'opus-mt' is not TensorRT-qualified: InferenceSession construction for an unqualified encoder-decoder export terminates the host process (native stack overflow). Qualify a TensorRT-built export via an isolated-process retest, or use dml or cpu. |
| `tts-chatterbox-onnx` | failed 303.6s/failed 352.6s | Smoke test requested provider 'tensorrt-rtx' but session creation selected effective provider 'dml'. |
| `tts-chatterbox-multilingual` | skipped 2.8s/skipped 2.1s | Model alias 'onnx-community/chatterbox-multilingual-ONNX' is declared in the bundled manifest, but no ONNX entry point exists on disk. |
| `tts-cosyvoice` | failed 276.7s/failed 121.4s | Smoke test requested provider 'tensorrt-rtx' but session creation selected effective provider 'cpu'. |
| `tts-qwen-1.7b-custom` | skipped 2.3s/skipped 2.4s | Model alias 'tonythethompson/Qwen3-TTS-12Hz-1.7B-CustomVoice-ONNX' is declared in the bundled manifest, but no ONNX entry point exists on disk. |
| `tts-qwen-1.7b-base` | skipped 3.3s/skipped 2.2s | Model alias 'tonythethompson/Qwen3-TTS-12Hz-1.7B-Base-ONNX' is declared in the bundled manifest, but no ONNX entry point exists on disk. |
| `vad-silero` | crash | Diagnostic profiler fault, 0xC0000005; no report and no node trace. With the profiler fixed, the smoke fails because TensorRT-RTX session creation falls back to `dml`. |
| `overlap-sepformer` | failed 9.3s/failed 9.1s | Smoke test requested provider 'tensorrt-rtx' but session creation selected effective provider 'dml'. |
| `align-wav2vec2` | failed 28.7s/failed 23.7s | Smoke test requested provider 'tensorrt-rtx' but session creation selected effective provider 'dml'. |
| `align-qwen` | failed 71.3s/failed 58.6s | Smoke test requested provider 'tensorrt-rtx' but session creation selected effective provider 'cpu'. |
| `lip-latentsync` | failed 2.6s/failed 2.1s | 'latentsync-diffusion' needs ~9806 MB, which exceeds the accelerator device 0 admission budget of 8957 MB. |

Additional process-level observations:

- `vad-silero` crashed in both phases with exit code `3221225477` (`0xC0000005`). The stderr begins with TensorRT-RTX rejecting `Squeeze` inside the `If` branches (`squeeze index (1) must be less than length (0)`), then the process exits without a managed report. No node trace exists. The crash stack is in `InferenceSession.EndProfiling()`, called by the audit's own profiler after the session was disposed. With that lifetime fixed, cold and warm runs exit 2 without crashing: TensorRT-RTX engine creation fails and the session falls back to DML. Raw results are in `D:\Temp\td-sanitizer-others-60d24d7d\vad-silero-lifetime-fixed`.
- `align-qwen` fell back to CPU after TensorRT-RTX rejected `MatMulNBits` with `input tensor A must be FP16`. The UINT8 zero-point error appears only after FP16 conversion; see [the FP16 audit](windows-fp16-conversion-2026-12-23.md#qwen-forced-aligner).
- `overlap-sepformer` and `align-wav2vec2` failed during engine creation because the assumed optimization length was too short for the first convolution. They need explicit shape profiles before provider support can be judged.
- `tts-chatterbox-onnx` returned an effective DML provider after TRT engine construction failed with `IConditionalOutputLayer /If_2_OutputLayer: Must have inputs with equal ranks ... [80] and [batch_size,80]`. The smoke reported `failed` rather than a GPU pass; cold and warm had no executed node events.
- `tts-cosyvoice` first ran under a long model path and timed out at 240 s in both phases. It wrote EP-context artifacts for the text encoder, speech tokenizer and token generator before timing out, but no executed node events were flushed. The 1,200 s short-workspace retry completed cold in 276.7 s and warm in 121.4 s. Both reports rejected the bundle as effective CPU, while the text encoder alone executed a TensorRT-RTX event; the other eight graphs initialized with zero executed node events. Warm loaded EP-context artifacts for four graphs: text encoder, speech tokenizer, token generator and flow decoder estimator.

## Long-path retry evidence

Three targets failed with `Serialized engine stream was empty or could not be read` when their model workspaces were under the long results path. Identical cold/warm runs under the short `D:\Temp\tdp-60d24d7d\<hash>\models` workspace passed and produced node events. This is strong evidence that the long workspace path was the trigger; the exact path-length threshold was not isolated.

| Target | Long-path cold | Long-path warm | Short-path cold | Short-path warm |
|---|---|---|---|---|
| `asr-nemotron-0.6b` | failed 62.3s | failed 37.8s | passed 91.6s | passed 41.3s |
| `asr-parakeet-tdt-0.6b-v3` | failed 50.4s | failed 41.7s | passed 75.9s | passed 18.8s |
| `translation-madlad-trt-fp16` | failed 68.0s | failed 69.9s | passed 212.0s | passed 26.2s |

## Findings

1. **Actual TensorRT-RTX execution is now recorded for the passing graphs.** Successful profiles show `NvTensorRTRTXExecutionProvider` node events for Whisper ONNX tiny/base/small/medium, Sortformer, DeepFilterNet `enc.onnx`, SCRFD, 2D106, Spleeter `vocals.onnx`, MADLAD `trt-fp16`, Nemotron encoder/decoder-joint, Parakeet encoder/decoder-joint, and Qwen3-TTS 0.6B `talker_prefill.onnx` when run through the standalone smoke. CosyVoice also shows one TensorRT-RTX event on `text_encoder.onnx`, but its overall smoke failed because the eight side graphs left the bundle on effective CPU. These are execution-provider events for the graph/session, not proof of complete production quality or every original node. Several inputs were minimal: SCRFD used `1x3x1x1`, DeepFilterNet used one frame, and the Whisper decoders, Qwen3-TTS prefill and CosyVoice text encoder used one token.
2. **The CUDA label hides real CPU execution.** Kokoro CUDA smoke recorded 1,895 `CUDAExecutionProvider` events and 182 `CPUExecutionProvider` events in both cold and warm profiles. CPU ops include `STFT`, `Atan`, `Cast`, `Concat`, `Div`, `Equal`, `Gather`, `Slice`, `Sqrt`, `Squeeze`, `Unsqueeze` and `Where`. A provenance label of `cuda` therefore does not mean every op ran on CUDA.
3. **Smoke passes remain narrower than production.** Qwen3-TTS 0.6B Base and CustomVoice passed only `talker_prefill.onnx`; decode, code predictor and vocoder were not in these profiles. DeepFilterNet profiles contain only `enc.onnx`; Spleeter contains only `vocals.onnx`; Parakeet's `nemo128.onnx` is initialized but has no executed node event. CosyVoice's text encoder is the only graph the smoke runs, while the other graphs are session-init probes.
4. **Standalone smoke can bypass production routing.** SCRFD and 2D106 pass the TRT-RTX smoke while the production face paths are CPU or unspecified. Only 2D106 ran at its production size (192×192) in this sweep. A [later retest](windows-fp16-conversion-2026-12-23.md#2d106-with-the-default-allocator) of its original and FP16 graphs was clean under memcheck, but the original graph differed from CPU by up to 1.41 crop pixels on one face, and neither graph showed a latency benefit. SCRFD later [passed at 640×640 with the default allocator](windows-fp16-conversion-2026-12-23.md#scrfd-with-the-default-allocator), but showed no latency benefit for one frame per call. Its FP16 copy must not be routed to TensorRT-RTX. Chatterbox ONNX and Turbo, SepFormer, Wav2Vec2 alignment and Qwen forced alignment fail the TRT provider check because their effective provider is DML or CPU. Qwen3-ASR 0.6B initializes three graphs but is rejected as effective CPU; 1.7B and LatentSync fail admission. These are not allow-list flips and no routing was changed.
5. **Workspace path length is a real qualification confounder.** The long-path/short-path retry table shows three models flipping from a serialized-engine-stream error to a passing TRT-RTX run with actual events. Qualification commands should use short workspaces and record the model path, plugin path, ORT version and cache root.
6. **Kokoro cold/warm timing:** 14.0 s cold and 9.4 s warm in the profiled CUDA worker run. The other elapsed values are in the summary table; they are single observations and the warm Chatterbox run overlapped an unrelated Trackdub pipeline for part of its duration.

## Evidence index

- [Installed plugin status](evidence/windows-provider-smoke-placement-2026-12-22/installed-plugin-status.json) and [installed DLL versions/SHA-256](evidence/windows-provider-smoke-placement-2026-12-22/installed-dlls.json)
- [GPU inventory](evidence/windows-provider-smoke-placement-2026-12-22/gpu.csv), [observed process modules](evidence/windows-provider-smoke-placement-2026-12-22/observed-process-modules.json), [per-graph CSV](evidence/windows-provider-smoke-placement-2026-12-22/graph-placement.csv)
- [Diagnostic patch](evidence/windows-provider-smoke-placement-2026-12-22/diagnostic-only.patch) and [runner](evidence/windows-provider-smoke-placement-2026-12-22/run-placement-audit.py)
- Raw per-run verdicts, logs, ORT profile JSON and cache snapshots remain under `D:\Temp\td-ep-placement-results-60d24d7d`; this Markdown report is the readable summary in `docs/audits`.


