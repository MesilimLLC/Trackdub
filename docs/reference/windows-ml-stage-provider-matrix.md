# Windows ML stage provider matrix (Phase 2)

Internal audit companion for [ADR-0002](../decisions/ADR-0002-windows-ml-provider-strategy.md) stage catalog alignment.

## Planner intersection

`RuntimePlanFactory.GetOrderedProviders` orders providers as:

`Milestone5PlanningPolicy.SupportedProvidersThisMilestone` ∩ `AllowedProvidersThisMilestone` (or engine-family override).

Phase 2+ sets default stage allow-lists to `StageRuntimeRequirementsCatalog.DefaultOnnxStageAllowedProviders` (same sequence as milestone probe order) for ONNX spine stages. **`kokoro` engine-family override is CUDA-or-CPU** (DirectML `ConvTranspose` block, TensorRT RTX shape-inference block; Windows CUDA runs in the inference worker, ADR-0017).

Milestone probe order (2026-12-17): `TensorRTRtx` → `AmdGpu` (Windows AMD auto route) → `Migraphx` (Linux auto route; explicit legacy pin on Windows) → `OpenVinoCatalog` → `Qnn` → `VitisAi` → `TensorRt` → `Cuda` → `OpenVino` → `CoreMl` → `DirectMl` → `Dnnl` → `Cpu`. Catalog EPs are in the intersection list; discovery + smoke-test gating still determine whether a route becomes `Verified`.

## Stage defaults (current)

|Stage|Default allow-list|Engine-family overrides|
|-|-|-|
|VAD|No TensorRT (stage-level rule)|`silero-vad`: If/else subgraph fails TensorRT engine building; other providers keep the milestone order|
|ASR|Milestone default|`whisper-genai` → no TensorRT/DirectML (GenAI); `qwen3-asr` → DirectML first, no classic TensorRT; `whisper-onnx`, `parakeet-tdt` → TensorRT RTX allowed|
|Translation|Milestone default|`opus-mt` → no TensorRT RTX; `phi-genai`, `qwen-genai` → no TensorRT, DirectML, AMDGPU or MIGraphX (CUDA, CPU and the other default providers stay allowed; Windows CUDA runs in the inference worker, ADR-0017, and `phi-genai` takes its `gpu-int4` export there, see [Phi translation on Windows CUDA](#phi-translation-on-windows-cuda)); `madlad` → TensorRT RTX, then classic TensorRT, then CPU and the other default providers (the smoke guard refuses non-`trt-fp16` exports on either TensorRT provider)|
|Diarization|Milestone default|—|
|Separation|Milestone default|`sam-audio` → CUDA or CPU (NVIDIA ≥ 6144 MB for automatic selection; not worker-hosted, so Windows executes CPU unless `AllowNativeCudaTensorRtOnWindows` is enabled); `sam-audio-vulkan` → Vulkan only, used only when a request names it; `spleeter` → milestone default|
|OverlapRescue|Milestone default|`sepformer` (family allow-list)|
|SpeechEnhancement|Milestone default|`deepfilternet3` (family allow-list)|
|LipSync|Milestone default|`onnx-ctc-phoneme-aligner` (family allow-list)|
|LipSynthesis|Milestone default|`latentsync-diffusion` → no TensorRT|
|TextRefinement|Milestone default|`qwen-instruct`, `phi-genai` → no TensorRT (ORT GenAI `NvTensorRtRtx` terminates the process)|
|TTS|Milestone default|**`kokoro` → CUDA (worker) or CPU** (ConvTranspose / DirectML incompatible); `chatterbox`, `qwen3-tts` → no TensorRT; `cosyvoice` → TensorRT allowed (per-graph scanner + session-init fallback)|

## Phi translation on Windows CUDA

The desktop process loads the Windows ML GenAI build, which has no CUDA provider, so `phi-genai` runs
CUDA in the inference worker (ADR-0017). Planning does not load the model and a stage has no CPU retry,
so only Phi-4-mini's `gpu-int4` export is eligible, on a GPU with at least 9216 MB. Its reservation is
about 6.8 GB against an admission budget of about 9 GB on a 12 GB card. The CPU export does not fit
that budget, and Phi-3.5 and phi-4 stay on CPU.

`gpu-int4` has to be downloaded separately from the `default` export:

```
trackdub models download microsoft/Phi-4-mini-instruct-onnx --variant gpu-int4
```

Measured with a direct ONNX Runtime GenAI probe, not through the application: RTX 5070 (12 GB),
3 strings into 4 languages, repetition penalty 1.1.

| Export | Provider | Load | Translate | GPU memory, baseline to peak |
|---|---|---|---|---|
| `gpu-int4` | CUDA | 4.9 s | 2.5 s | 2629 to 7729 MiB |
| `gpu-int4` | CPU | 5.7 s | 70.3 s | not used |

## Windows manual smoke checklist

Run on a machine with the relevant catalog EP installed before claiming GPU readiness in release notes. Record pass/fail in the PR or issue; planner must fall through on smoke failure (no fake readiness).

|Stage|Representative model|Catalog EP to exercise|Kokoro guard|
|-|-|-|-|
|VAD|`silero-vad`|DirectML (Windows) or AMDGPU (AMD, Windows) / MIGraphX (AMD, Linux); no TensorRT|—|
|Diarization|Sortformer 4spk v2.1|TensorRT RTX (NVIDIA) or AMDGPU (AMD, Windows) / MIGraphX (AMD, Linux)|—|
|Translation|Any bundled `opus-*` ONNX pair|DirectML or AMDGPU (Windows) / MIGraphX (AMD, Linux); no TensorRT RTX|—|
|TTS|`chatterbox-*`|DirectML or AMDGPU (Windows) / MIGraphX (AMD, Linux); no TensorRT|**Kokoro plan must stay CUDA (worker) or CPU**|
|ASR|`whisper-tiny-onnx`|CUDA / DirectML / catalog per discovery|GenAI path separate|

### Windows smoke (Tony PC, RTX 5080, 2026-05-23)

|Stage|Result|Actual EP|
|-|-|-|
|VAD|pass|tensorrt-rtx (prior smoke); benchmark `dml` pass 2026-05-23|
|Diarization|pass|tensorrt-rtx|
|Translation|N/A|opus ONNX pair not present under `models/` on benchmark host (manifest aliases only)|
|TTS chatterbox|pass|tensorrt-rtx|
|Kokoro CPU guard|pass|cpu|
|ASR|pass|directml|

Suggested commands:

```powershell
dotnet build Trackdub.slnx -m:1
dotnet test tests/Trackdub.Inference.Tests --filter "FullyQualifiedName~RuntimePlanner"
dotnet run --project src/Trackdub.Benchmarks.DevHost -f net11.0-windows10.0.19041.0 -- --help
```

## Manifest `expected_runtime` (Phase 2)

Bundled ONNX models use canonical token:

`windows-ml|onnxruntime-migraphx|onnxruntime-directml`

Legacy token `onnxruntime-directml|onnxruntime-migraphx` remains parseable in `ModelExpectedRuntimeFormatter` for older manifests.

This field is **governance / Model Manager hints only**; the runtime planner does not read `expected_runtime`.

## Device policy mode smoke (Phase 3)

Set **Settings → Windows ML device policy** to each non-default value, **restart Trackdub**, then run one stage per policy. Harness shortcut: `Trackdub.Benchmarks.DevHost --model silero-vad --provider dml --windows-ml-device-policy <name>` (catalog GPU; policy mode uses `SetEpSelectionPolicy`).

| Policy | Stage exercised | Pass/fail | Actual EP | Notes |
|--------|-----------------|-----------|-----------|-------|
| Explicit | silero-vad (benchmark) | pass | dml | Explicit append path |
| MaxPerformance | silero-vad (benchmark) | pending | dml/migraphx catalog route only | TRT RTX is no longer selected by Windows ML device policy; use the TRT RTX plugin smoke commands in `tensorrt-rtx-ep-abi-plugin.md`. |
| PreferNpu | silero-vad (benchmark) | pass | dml | No NPU on host; ORT fell back to DML |
| MaxEfficiency | silero-vad (benchmark) | pass | dml | |
| MinOverallPower | silero-vad (benchmark) | pass | dml | |

See [windows-ml-phase-3-device-policies.md](windows-ml-phase-3-device-policies.md).

## TensorRT RTX EP ABI plugin smoke (separate from Windows ML policy)

TRT RTX is **not** a Windows ML catalog EP and is **not** selected by `WindowsMlExecutionDevicePolicy` (including `MaxPerformance`). Validate it with the standalone plugin route only.

| Stage | Representative model | Command / surface | Pass/fail | Actual EP | Notes |
|-------|---------------------|-------------------|-----------|-----------|-------|
| VAD | `onnx-community/silero-vad` | `Trackdub.Benchmarks.DevHost --provider trt-rtx` | pending | *pending local GPU run* | Requires NVIDIA GPU + plugin bundle |
| Headless status | — | `trackdub providers trt-rtx status` | pass | `tensorrt-rtx-plugin-ep-abi` | ready=true on net10.0 + net10.0-windows (RTX 5070 host) |
| Headless install | — | `trackdub providers trt-rtx install --accept-license` | pass | `tensorrt-rtx-plugin-ep-abi` | 2026-10-07: bundle already installed at 0.4.2 cu13, re-registered cleanly |
| DubBench | same as benchmark | DubBench ONNX run after shared bootstrap | pending | — | Uses `BenchmarkOnnxExecutionBootstrap` |

`trackdub providers trt-rtx smoke` (net10.0, RTX 5070, plugin 0.3.0 cu12) per-target results:

| Target family | Result | Notes |
|---------------|--------|-------|
| whisper-onnx (tiny/base/small/medium/large-v3) | pass | `Profile kMAX not self-consistent ... 1500 != 16384` warnings on `/Add_2` are non-fatal TRT-RTX auto-profile noise from the models' dynamic dims; sessions still run |
| whisper-genai (openai/whisper-*) | fail (refused) | ORT GenAI `NvTensorRtRtx` load terminates the process; guard refuses before native call |
| nemotron | shape fixes applied | encoder `processed_signal` is `[B,128,T]` mel-major; decoder `encoder_outputs` is `[B,H,T]`; layout now resolved via `NemotronAsrEncodedTensorLayout` |
| qwen-instruct (Qwen2.5-1.5B) | fail (refused) | Same GenAI fatal-crash guard |
| phi-genai (`microsoft/Phi-4-mini-instruct-onnx` gpu-int4) | fail (refused) | Same GenAI fatal-crash guard |
| opus-mt (9 pairs) | fail (refused) | InferenceSession ctor stack overflow under TRT; guard refuses before native call |
| madlad (`trt-fp16`) | pass | Encoder + plain decoder construct and run under the EP ABI plugin (ORT 1.24 Windows ML root and ORT 1.30) |
| chatterbox (onnx-community) | model-dependent | stage exclusion stands for real runs; smoke probe subgraphs may still pass |
| cosyvoice | pass on smoke probe | family exclusion lifted; smoke creates every graph session (TRT-pinned) and runs the primary probe |
| qwen3-tts | pass on smoke probe | stage exclusion remains; probe coverage is partial |

### 0.4.2 cu13 re-verification (2026-10-07, RTX 5070, ORT 1.30)

`trackdub providers trt-rtx status` → ready, plugin registered from `Providers/trt-rtx/0.4.2/cu13/win-x64`.
`verify` on staged SortFormer fp16 → passed. Full `RemainingOnnxGpu` smoke: 35/35 targets completed,
15 passed / 20 failed / 0 skipped, zero native crashes. All 20 failures are the strict-harness kind —
"requested tensorrt-rtx but session selected cpu" on shape-dynamic graphs the planner routes around
(Oct 2026 triage pattern); production runs of those models fall back to DirectML/CPU by design.
Unit suite: 59/59 TensorRtRtx tests green. The 0.3.0 cu12 table above is retained as history.

Prerequisites: [tensorrt-rtx-ep-abi-plugin.md](tensorrt-rtx-ep-abi-plugin.md) (Model Manager, `Fetch-TrtRtxEp.ps1`, or license-accepted auto-download). Optional CI: `.github/workflows/trt-rtx-smoke.yml` when repository variable `TRACKDUB_TRT_RTX_SMOKE=true`.

Suggested smoke:

```powershell
.\tools\dev\Fetch-TrtRtxEp.ps1
$env:TRACKDUB_TRT_RTX_EP_DIR = "$env:LOCALAPPDATA\Trackdub\Providers\trt-rtx\0.4.2\cu13\win-x64"
dotnet run --project src/Trackdub.Benchmarks.DevHost -f net11.0-windows10.0.19041.0 -- --model onnx-community/silero-vad --provider trt-rtx --runs 1 --format console
trackdub providers trt-rtx status
```

## Phase 4 verification (2026-05-23)

Automated closeout: ORT native resolver prefers managed-package `runtimes/win-*/native` before app base; benchmark CLI `--windows-ml-device-policy`; pool eviction on settings save. See [windows-ml-phase-4-closeout.md](windows-ml-phase-4-closeout.md).

## Phase 5 catalog EP stubs (2026-05-23)

OpenVINO catalog + QNN + VitisAI documented in ADR-0002 Phase 5 and [windows-ml-phase-5-catalog-eps.md](windows-ml-phase-5-catalog-eps.md). They are included in `Milestone5PlanningPolicy.SupportedProvidersThisMilestone`; discovery may still report unavailable until installed, and smoke failure falls through to the next provider.
