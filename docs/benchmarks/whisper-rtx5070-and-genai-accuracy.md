# Whisper Medium GenAI Accuracy Investigation & RTX 5070 Benchmarks

Date: 2026-12-24  
Host: `AMD Ryzen 7 5700X3D 8-Core Processor` (16 logical processors, 65,438 MiB RAM), `NVIDIA GeForce RTX 5070` (12,227 MiB VRAM total, driver `621.47`), Windows 11 (`10.0.26300`, `x64`), .NET `11.0.1`  
Runtime packages: `Microsoft.ML.OnnxRuntime 1.32.0`, `Microsoft.ML.OnnxRuntimeGenAI 0.20.0`, CUDA `13.5` / cuDNN `13.4` (`cudnn64_9.dll`)  
Evidence directory: [`evidence/rtx5070-2026-12-24/`](evidence/rtx5070-2026-12-24/) (22 RTX 5070 raw JSON reports + combined 36-report [`compatibility-matrix.md`](evidence/rtx5070-2026-12-24/compatibility-matrix.md))

> **Shipping defaults were NOT changed.** `whisper-medium` (ONNX) remains the quality-first default, `WhisperGenAiAudioTranscriptionEngine` decoding constants remain untouched, and `StudioSettings.AllowNativeCudaTensorRtOnWindows` remains `false` by default.

---

## 1. Root Cause: Whisper Medium GenAI vs ONNX Accuracy Gap

In the CPU baseline ([`whisper-cpu-onnx-vs-genai.md`](whisper-cpu-onnx-vs-genai.md)), `whisper-medium-genai` produced substantially worse WER than `whisper-medium` ONNX on the exact same model family and fixtures (`14.14%` vs `4.04%` on full Spanish Cosmonaut).

### Finding

`src/Trackdub.Inference.Onnx/Whisper/WhisperGenAiAudioTranscriptionEngine.cs` (lines 35–36, 530–532) hardcodes:

```csharp
private const double GenAiBeamCount = 5d;
private const double GenAiRepetitionPenalty = 1.2d;
```

This overrides the model's `genai_config.json` defaults (`num_beams: 1`, `repetition_penalty: 1.0`). Both `WhisperOnnxAudioTranscriptionEngine` and `WhisperGenAiAudioTranscriptionEngine` use identical non-overlapping 28-second chunking (`MaxChunkDurationSeconds = 28`), so chunking alone does not explain the gap—even the unchunked 6.3 s `source.wav` dropped the second `"the"`.

### Exact Word-Level Diff Breakdown (CPU Shipping Baseline)

| Fixture | Words (ref) | Engine | Hyp words | Substitutions | Deletions | Insertions | Edits | WER | Representative GenAI Errors |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `source.wav` (`en`, 6.3 s) | 16 | ONNX | 16 | 0 | 0 | 0 | 0 | `0.0000` | — |
| `source.wav` (`en`, 6.3 s) | 16 | GenAI | 15 | 0 | 1 | 0 | 1 | `0.0625` | `DEL @14: 'the'` (`"near station"`) |
| `multi-speaker-clip` (`es`, 24.5 s) | 76 | ONNX | 76 | 1 | 0 | 0 | 1 | `0.0132` | `'licenciada' -> 'dissenzada'` |
| `multi-speaker-clip` (`es`, 24.5 s) | 76 | GenAI | 75 | 5 | 1 | 0 | 6 | `0.0789` | `'y'->'e'`, `'y'->'o'`, `'la'->'lo'`, `'tú'->'tu'`, `DEL 'el'` |
| `cosmonaut-full` (`es`, 101.1 s) | 297 | ONNX | 298 | 9 | 3 | 0 | 12 | `0.0404` | proper nouns, `'2'->'dos'`, `'merchandising'` |
| `cosmonaut-full` (`es`, 101.1 s) | 297 | GenAI | 282 | 23 | 19 | 0 | 42 | `0.1414` | dropped repeated `'de'`, `'a'`, `'y'`, `'que'`, `'otro'`, `'el'`, `'todo'`, `'en internet'`, and punctuation |

Every added error is a classic `repetition_penalty = 1.2` artifact: once a common function word (`the`, `y`, `de`, `a`, `el`, `la`, `otro`) or punctuation mark appears inside a chunk, the penalty suppresses reusing it.

### Controlled Decoding Ablation (CPU Smoke, Temporary Local Test Only)

`WhisperGenAiAudioTranscriptionEngine.cs` was temporarily tested under two settings and immediately reverted (`git diff -- src/Trackdub.Inference.Onnx/Whisper/` is empty):

| Engine / Decoding Config | `source.wav` (`en`) WER / CER | `multi-speaker-clip` (`es`) WER / CER | `cosmonaut-full` (`es`) WER / CER | `cosmonaut-full` Cold CPU | Speedup vs ONNX |
| --- | :---: | :---: | :---: | ---: | ---: |
| `whisper-medium` ONNX (shipping) | `0.0000` / `0.0000` | `0.0132` / `0.0115` | `0.0404` / `0.0184` | `272,090 ms` | `1.00×` |
| `whisper-medium-genai` (shipping: `beams=5, rep_pen=1.2`) | `0.0625` / `0.0500` | `0.0789` / `0.0276` | `0.1414` / `0.0588` | `133,390 ms` | `2.04×` |
| Config B (`beams=5, rep_pen=1.0`) | `0.0000` / `0.0000` | `0.0132` / `0.0046` | `0.0471` / `0.0178` | `139,908 ms` | `1.94×` |
| **Config A (`beams=1, rep_pen=1.0` = `genai_config.json`)** | **`0.0000` / `0.0000`** | **`0.0132` / `0.0115`** | **`0.0404` / `0.0184`** | **`53,144 ms`** | **`5.12×`** |

**Takeaway:** Setting `repetition_penalty = 1.0` eliminates the accuracy regression completely, and `num_beams = 1, repetition_penalty = 1.0` (matching `genai_config.json`) achieves **exact ONNX parity** (`0.0000` / `0.0132` / `0.0404` WER) at **`5.12×` faster than ONNX on CPU** (`RTF 0.526`, nearly 2× real-time) with zero hallucination loops on these three fixtures. Before changing the shipping default in a follow-up PR, evaluate `repetition_penalty = 1.0` on a broader noisy/silent/multilingual corpus to verify loop protection still holds (or pair greedy decoding with the existing degenerate-chunk repetition guard).

---

## 2. RTX 5070 Benchmarks (DirectML, TensorRT-RTX, CUDA vs Same-Host CPU Baseline)

All runs used the standalone portable kit (`win-x64-winml` for DirectML/TRT-RTX, `win-x64-cuda` for native CUDA) with strict actual-provider verification (`--provider` honored, zero silent CPU fallback). All `quick` runs use 1 cold + 3 warm repetitions (`p95Ms` is `null` per screening-evidence policy).

> **Telemetry update:** `WindowsProcessGpuMemoryReader` (pure `pdh.dll` P/Invoke) is now registered on `net11.0` Windows as well as `net11.0-windows10.0.19041.0`, so every passing RTX 5070 CUDA, DirectML, and TensorRT-RTX JSON report records sampled `peakGpuDedicatedBytes` at 25 ms intervals. Two failed CUDA runs have no sample (`null`): the default-policy refusal and `whisper-medium-genai`.
>
> **Apples-to-apples speedup rule:** Every speedup below compares **cold GPU vs cold CPU** or **warm GPU vs warm CPU** on the same Ryzen 7 5700X3D host. For `whisper-medium` on `cosmonaut-full`, only a cold CPU baseline (`272,090 ms`) was retained (the 20+ minute 3-warm CPU run was stopped early to avoid blocking), so those speedups compare **cold-to-cold**. `whisper-tiny` has three warm CPU runs and compares warm to warm.

### `whisper-medium` (ONNX, FP32 — Quality-First Production Candidate)

| Fixture | Provider (`req -> actual`) | Outcome | Cold (ms) | Warm Median (ms, n) | RTF | Speedup vs CPU (apples-to-apples) | Peak RAM (MiB) | Peak GPU VRAM (MiB) | WER / CER |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `source.wav` (`en`, 6.3 s) | `cpu -> cpu` | Pass | 35,435.2 | n/a (0) | 5.592 | 1.00× cold | 7,285 | n/a | `0.0000` / `0.0000` |
| `source.wav` (`en`, 6.3 s) | `directml -> none` | **OOM** (`0x8007000E`) | — | — | — | — | 5,874 | 6,789 | — |
| `source.wav` (`en`, 6.3 s) | `trt-rtx -> tensorrt-rtx` | Pass | 175,697.6 | n/a (0) | 27.725 | 0.20× cold | 11,573 | 7,770 | `0.0000` / `0.0000` |
| `source.wav` (`en`, 6.3 s) | `cuda -> cuda` | Pass | **24,875.3** | n/a (0) | **3.925** | **1.42× cold** | 7,725 | **7,583.8** | `0.0000` / `0.0000` |
| `multi-speaker-clip` (`es`, 24.5 s) | `cpu -> cpu` | Pass | 80,613.8 | 91,636.1 (3) | 3.742 | 1.00× | 7,849 | n/a | `0.0132` / `0.0115` |
| `multi-speaker-clip` (`es`, 24.5 s) | `directml -> none` | **OOM** (`0x8007000E`) | — | — | — | — | 4,526 | 7,770 | — |
| `multi-speaker-clip` (`es`, 24.5 s) | `trt-rtx -> tensorrt-rtx` | Pass | 139,739.7 | 27,376.3 (3) | 1.118 | **3.35× warm** (0.58× cold) | 9,666 | 7,772 | `0.0132` / `0.0115` |
| `multi-speaker-clip` (`es`, 24.5 s) | `cuda -> cuda` | Pass | **22,293.8** | **14,205.2 (3)** | **0.580** | **6.45× warm** (3.62× cold) | 8,017 | **7,583.8** | `0.0132` / `0.0115` |
| `cosmonaut-full` (`es`, 101.1 s) | `cpu -> cpu` | Pass | 272,090.0 | n/a (0) | 2.691 | 1.00× cold | 7,884 | n/a | `0.0404` / `0.0184` |
| `cosmonaut-full` (`es`, 101.1 s) | `directml -> none` | **OOM** (`0x8007000E`) | — | — | — | — | 3,970 | 7,760 | — |
| `cosmonaut-full` (`es`, 101.1 s) | `trt-rtx -> tensorrt-rtx` | Pass | 192,294.2 | 109,798.5 (3) | 1.086 | **1.42× cold** (warm CPU pending) | 10,440 | 7,772 | `0.0404` / `0.0184` |
| `cosmonaut-full` (`es`, 101.1 s) | `cuda -> cuda` | Pass | **53,817.6** | 76,637.5 (3)* | 0.758 | **5.06× cold** (warm CPU pending) | 7,620 | **8,733.6** | `0.0404` / `0.0184` |

*\*With real VRAM sampling enabled (`8,733.6 MiB` peak dedicated GPU memory on a 12,227 MiB desktop RTX 5070), `cosmonaut-full` warm CUDA runs showed VRAM pressure variability (`76.6 s` median vs `40.6 s` in an earlier run with more free desktop VRAM).*

### `whisper-tiny` (ONNX, FP32 — Smoke / Low-Resource Model)

| Fixture | Provider (`req -> actual`) | Outcome | Cold (ms) | Warm Median (ms, n) | RTF | Speedup vs CPU (apples-to-apples) | Peak RAM (MiB) | Peak GPU VRAM (MiB) | WER / CER |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `source.wav` (`en`, 6.3 s) | `cpu -> cpu` | Pass | 2,398.5 | n/a (0) | 0.378 | 1.00× cold | 524 | n/a | `0.1250` / `0.0500` |
| `source.wav` (`en`, 6.3 s) | `directml -> dml` | Pass | 9,693.8 | n/a (0) | 1.530 | 0.25× cold | 583 | 499 | `0.1250` / `0.0500` |
| `source.wav` (`en`, 6.3 s) | `trt-rtx -> none` | Failed (selected CPU) | — | — | — | — | 551 | 180 | — |
| `source.wav` (`en`, 6.3 s) | `cuda -> cuda` | Pass | 9,075.3 | n/a (0) | 1.432 | 0.26× cold | 1,037 | **1,239.5** | `0.1250` / `0.0500` |
| `multi-speaker-clip` (`es`, 24.5 s) | `cpu -> cpu` | Pass | 7,740.1 | 3,778.2 (3) | 0.154 | 1.00× | 741 | n/a | `0.3816` / `0.1517` |
| `multi-speaker-clip` (`es`, 24.5 s) | `directml -> dml` | Pass | 15,542.0 | 8,667.2 (3) | 0.354 | 0.44× warm | 670 | 578 | `0.3816` / `0.1517` |
| `multi-speaker-clip` (`es`, 24.5 s) | `trt-rtx -> tensorrt-rtx` | Pass | 26,156.8 | 3,180.2 (3) | 0.130 | 1.19× warm | 1,134 | 664 | `0.3816` / `0.1517` |
| `multi-speaker-clip` (`es`, 24.5 s) | `cuda -> cuda` | Pass | **6,349.7** | **2,150.6 (3)** | **0.088** | **1.76× warm** (1.22× cold) | 1,100 | **1,239.5** | `0.3816` / `0.1517` |
| `cosmonaut-full` (`es`, 101.1 s) | `cpu -> cpu` | Pass | 17,665.7 | 15,726.8 (3) | 0.156 | 1.00× | 787 | n/a | `0.3872` / `0.1757` |
| `cosmonaut-full` (`es`, 101.1 s) | `directml -> dml` | Pass | 45,637.7 | 34,224.7 (3) | 0.339 | 0.46× warm | 666 | 578 | `0.3872` / `0.1757` |
| `cosmonaut-full` (`es`, 101.1 s) | `trt-rtx -> tensorrt-rtx` | Pass | 31,206.7 | 12,491.5 (3) | 0.124 | 1.26× warm | 975 | 664 | `0.3872` / `0.1757` |
| `cosmonaut-full` (`es`, 101.1 s) | `cuda -> cuda` | Pass | **12,250.6** | **7,336.8 (3)** | **0.073** | **2.14× warm** (1.44× cold) | 1,140 | **1,307.5** | `0.3872` / `0.1757` |

### Deferred to Higher-VRAM Hosts

FP32 `whisper-large-v3` (ONNX `5.75 GiB` / GenAI `6.00 GiB` on disk, `10.9 GiB` peak CPU RAM at `beams=5` / `7.1 GiB` at `beams=1`) and any other model exports exceeding the local RTX 5070's 12 GB VRAM budget are intentionally deferred to **NVIDIA L4 (24 GB)** and larger-VRAM hosts. See also:
- [`investigation-genai-cuda-windows-crash.md`](investigation-genai-cuda-windows-crash.md) — `whisper-*-genai` remains **Incompatible** on Windows native CUDA (`0xC0000005` host access violation).
- [`trt-rtx-verification.md`](trt-rtx-verification.md) — 3-tier verification of TensorRT-RTX (`winml analyze` static diagnostics kept strictly separate from real-inference execution compatibility).

### Policy & Family-Restriction Evidence (Honest Failures Preserved)

- **Default Windows CUDA policy:** `cuda-default-policy-refusal-whisper-medium-onnx.json` — refused as expected (`The host policy disabled native CUDA discovery`) when `--allow-native-cuda-windows` is not passed. Product default `StudioSettings.AllowNativeCudaTensorRtOnWindows = false` is unchanged.
- **`whisper-medium-genai` on DirectML / TensorRT-RTX:** cleanly refused by planner family restrictions (`DirectMl` / `TensorRTRtx` not allowed for `whisper-genai` in stage `Asr`).
- **`whisper-medium-genai` & `whisper-tiny-genai` on Windows CUDA (`onnxruntime-genai-cuda.dll 0.20.0`):** process crashes with host-side `0xC0000005` (`EXIT=-1073741819`) right after `VerifyEachNodeIsAssignedToAnEp` session creation. (Pre-budget-override refusal `4096 MB` is also preserved in `cuda-t1-source-en-whisper-medium-genai.json`.)

---

## 3. NVIDIA Compute Sanitizer (`memcheck`) Diagnostics

Tool: `compute-sanitizer` `Version 2026.4.0.0` (CUDA Toolkit `v13.5`)  
Flags: `--tool memcheck --error-exitcode 1 --target-processes all --track-stream-ordered-races all`

| Workload | Exit Code | `ERROR SUMMARY` | Interpretation |
| --- | ---: | --- | --- |
| `whisper-tiny-genai` (`cuda`, `source.wav` smoke) | `-1073741819` (`0xC0000005`) | `0 errors` | Zero GPU device memory errors; crash is a **host-side access violation** inside `onnxruntime-genai-cuda.dll 0.20.0` before completion. |
| `whisper-tiny` ONNX (`cuda`, `source.wav` smoke) | `1` | `3 errors` | **Zero GPU device memory errors, OOB/misaligned accesses, or stream-ordered alloc races.** All 3 entries are CUDA API `Duplicate entry kernels` notices inside upstream `onnxruntime_providers_cuda.dll 1.32.0` (`_BinaryElementWise` / `_BinaryElementWiseSimple` for `OP_Add<float,float,float>`). |

**Scope caveat:** A clean `memcheck` result proves memory-error / stream-ordered-alloc cleanliness for `memcheck` on that specific workload only—it does not rule out shared-memory races (`racecheck`), uninitialized reads (`initcheck`), or barrier/synchronization errors (`synccheck`).

---

## 4. Packaging & Platform Notes

- **`win-x64-cuda` bootstrapper fix included in this commit:**
  - `PortableExecutionProviderBootstrapper` now supports opt-in native Windows CUDA/TensorRT discovery via `CudaOrtProbe` / `NativeTensorRtLibraryProbe` / `TensorRtRtxOrtProbe` (compiles cleanly on both `net11.0` and `net11.0-windows10.0.19041.0`).
  - `PortableAsrBenchmarkRunner` now resolves `IExecutionProviderBootstrapper` immediately after scope creation so `OnnxExecutionSessionFactory` receives the host's opt-in `--allow-native-cuda-windows` policy instead of its lazy static default.
- **`win-arm64` status:** Built and checksummed in CI (`windows-latest`), **not yet execution-tested on native Windows ARM64 hardware**.
- **Permanent release:** Tagged as `benchmark-kit-v1.0.0` to publish non-expiring GitHub Release assets (`win-x64`, `win-arm64`, `linux-x64`, `linux-arm64`, `SHA256SUMS.txt`) alongside the multi-arch `ghcr.io/mesilimllc/trackdub-bench-cpu` container image.
