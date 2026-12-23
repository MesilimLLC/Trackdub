# Previously missing models: Windows TensorRT-RTX smoke follow-up

Subsequent work: [Chatterbox shape/profile candidate and Whisper cold/warm retest](windows-provider-smoke-fixes-2026-12-23.md). The original results below remain historical observations.

Run date: 2026-12-22 local time (2026-12-23 UTC). Follow-up to [the original placement audit](windows-provider-smoke-placement-2026-12-22.md).

Installed both requested NVIDIA skills under `C:\Users\tonyt\.agents\skills`: `compute-sanitizer-diagnose-cuda-bugs` and `cudnn-install`. These are skill instructions; this does not claim that Compute Sanitizer or a separate cuDNN runtime was installed or run.

Downloaded all six previously missing bundles into `D:\Trackdub\model-cache`. Each download log reports Installed; no `.partial` file remains in these bundles. The inventory below counts files on disk; the CLI performed download verification.

| Target | Model / variant | Files | Bytes |
|---|---|---:|---:|
| `translation-phi` | `microsoft/Phi-4-mini-instruct-onnx @ gpu-int4` | 11 | 3,435,352,938 |
| `asr-whisper-large-v3` | `openai/whisper-large-v3` | 8 | 6,444,470,301 |
| `asr-whisper-large-v3-onnx` | `Xenova/whisper-large-v3` | 9 | 6,177,652,148 |
| `tts-chatterbox-multilingual` | `onnx-community/chatterbox-multilingual-ONNX` | 13 | 3,284,695,787 |
| `tts-qwen-1.7b-custom` | `tonythethompson/Qwen3-TTS-12Hz-1.7B-CustomVoice-ONNX` | 36 | 13,821,593,149 |
| `tts-qwen-1.7b-base` | `tonythethompson/Qwen3-TTS-12Hz-1.7B-Base-ONNX` | 40 | 14,066,610,220 |

## Cold and warm results

Same diagnostic build at `60d24d7d746fca7c3f7586066459e4270c59cfbc`, RTX 5070, manifest-pinned TensorRT-RTX plugin 0.5.1 cu13 and Windows ML ORT 1.30.1. Production routing, guards, admission and fallback policy were unchanged. Cold used fresh per-case contexts/cache; warm reused them in a new process. Models were hardlinked into short isolated workspaces under `D:\Temp\tdp-miss-60d24d7d`. Runs were serial. Times include process startup, compilation, smoke and teardown.

| Target | Cold | Warm |
|---|---|---|
| `translation-phi` | failed 1.7s | failed 1.7s |
| `asr-whisper-large-v3` | failed 116.1s | failed 47.0s |
| `asr-whisper-large-v3-onnx` | failed 116.1s | passed 47.0s |
| `tts-chatterbox-multilingual` | failed 235.9s | failed 214.3s |
| `tts-qwen-1.7b-custom` | failed 1.6s | failed 1.5s |
| `tts-qwen-1.7b-base` | failed 1.5s | failed 1.5s |

The Whisper filter matched both GenAI and ONNX targets. Its process exits 2 even when the ONNX warm target passes, because the GenAI target fails its guard. Whisper timings describe that shared process.

## Per-graph execution evidence

Counts are executed ORT provider events. TensorRT-RTX events represent fused regions, not counts of original ONNX nodes. Zero events provides no evidence of execution. The CSV and raw profile JSON preserve node names and provider assignments.

| Case | Phase | Graph | Requested session provider | Executed providers | Load |
|---|---|---|---|---|---|
| `asr-whisper-large-v3` | cold | `encoder_model.onnx` | TensorRTRtx | NvTensorRTRTXExecutionProvider: 1 | source |
| `asr-whisper-large-v3` | cold | `decoder_model.onnx` | TensorRTRtx | 0 events | source |
| `asr-whisper-large-v3` | warm | `decoder_model.onnx` | TensorRTRtx | NvTensorRTRTXExecutionProvider: 1 | EP context |
| `asr-whisper-large-v3` | warm | `encoder_model.onnx` | TensorRTRtx | NvTensorRTRTXExecutionProvider: 1 | EP context |
| `tts-chatterbox-multilingual` | cold | `conditional_decoder.onnx` | TensorRTRtx | 0 events | source |
| `tts-chatterbox-multilingual` | cold | `conditional_decoder.onnx` | DirectMl | 0 events | source |
| `tts-chatterbox-multilingual` | warm | `conditional_decoder.onnx` | DirectMl | 0 events | source |
| `tts-chatterbox-multilingual` | warm | `conditional_decoder.onnx` | TensorRTRtx | 0 events | source |

## Failure details

- `translation-phi` cold: Bundled GenAI exports are excluded from NvTensorRtRtx: the NvTensorRtRtx device terminated the host process in isolated retests (GenAI 0.17.1, ORT 1.31). This is an approved-export guard, not a provider-wide ban. Use cpu or cuda until a TensorRT-targeted GenAI export is retested.
- `translation-phi` warm: Bundled GenAI exports are excluded from NvTensorRtRtx: the NvTensorRtRtx device terminated the host process in isolated retests (GenAI 0.17.1, ORT 1.31). This is an approved-export guard, not a provider-wide ban. Use cpu or cuda until a TensorRT-targeted GenAI export is retested.
- `asr-whisper-large-v3` cold: Bundled GenAI exports are excluded from NvTensorRtRtx: the NvTensorRtRtx device terminated the host process in isolated retests (GenAI 0.17.1, ORT 1.31). This is an approved-export guard, not a provider-wide ban. Use cpu or cuda until a TensorRT-targeted GenAI export is retested.
- `asr-whisper-large-v3` warm: Bundled GenAI exports are excluded from NvTensorRtRtx: the NvTensorRtRtx device terminated the host process in isolated retests (GenAI 0.17.1, ORT 1.31). This is an approved-export guard, not a provider-wide ban. Use cpu or cuda until a TensorRT-targeted GenAI export is retested.
- `asr-whisper-large-v3-onnx` cold: [ErrorCode:RuntimeException] Non-zero status code returned while running NvTensorRTRTXExecutionProvider_7858266447224861056_0 node. Name:'NvTensorRTRTXExecutionProvider_NvTensorRTRTXExecutionProvider_7858266447224861056_0_0' Status Message: CUDA failure 2: out of memory ; GPU=0 ; hostname=? ; file=U:\AI-Assistant\release-related\1D-Release\TensorRT-RTX-EP-ABI\src\tensorrt_rtx_allocator.cc ; line=198 ; expr=cudaMalloc((void**)&p, size);
- `tts-chatterbox-multilingual` cold: Smoke test requested provider 'tensorrt-rtx' but session creation selected effective provider 'dml'.
- `tts-chatterbox-multilingual` warm: Smoke test requested provider 'tensorrt-rtx' but session creation selected effective provider 'dml'.
- `tts-qwen-1.7b-custom` cold: 'qwen3-tts' needs ~10934 MB, which exceeds the accelerator device 0 admission budget of 8957 MB.
- `tts-qwen-1.7b-custom` warm: 'qwen3-tts' needs ~10934 MB, which exceeds the accelerator device 0 admission budget of 8957 MB.
- `tts-qwen-1.7b-base` cold: 'qwen3-tts' needs ~10938 MB, which exceeds the accelerator device 0 admission budget of 8957 MB.
- `tts-qwen-1.7b-base` warm: 'qwen3-tts' needs ~10938 MB, which exceeds the accelerator device 0 admission budget of 8957 MB.

## Limits and evidence

- Phi and GenAI Whisper were blocked before graph construction by the existing approved-export guard.
- ONNX Whisper cold ran an encoder TRT region before failing with CUDA out-of-memory. Warm loaded encoder and decoder EP contexts and executed one TRT region each. A warm pass does not establish reliable cold startup.
- Chatterbox multilingual failed TensorRT engine construction in both phases: `IConditionalOutputLayer /If_2_OutputLayer` has unequal ranks `[80]` and `[batch_size,80]`. The smoke rejected effective DML; neither requested session recorded executed nodes.
- Both Qwen 1.7B variants failed memory admission before any session or graph was created. Their warm attempts therefore had no generated cache to reuse.
- These are standalone provider smokes, not complete synthesis/transcription quality checks.
- No Compute Sanitizer verdict was collected. Profile evidence identifies execution placement and does not diagnose GPU memory correctness.

- [Per-graph CSV](evidence/windows-provider-smoke-missing-models-2026-12-22/graph-placement.csv)
- [Download inventory](evidence/windows-provider-smoke-missing-models-2026-12-22/download-inventory.json)
- [Runner](evidence/windows-provider-smoke-missing-models-2026-12-22/run-placement-audit.py)
- [Report generator](evidence/windows-provider-smoke-missing-models-2026-12-22/build-followup-report.py)

Raw verdicts, stdout/stderr and ORT profile JSON are preserved in `evidence/windows-provider-smoke-missing-models-2026-12-22/runs/`; download logs are in `evidence/windows-provider-smoke-missing-models-2026-12-22/downloads/`. Original scratch evidence remains under `D:\Temp\td-ep-placement-missing-60d24d7d`.
