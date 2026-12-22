# Trackdub observations

Tier 3. These are things seen on Trackdub machines. None is a platform fact: some may come from Trackdub's own configuration, export choices or bugs. Treat each as a lead to re-test. Before code relies on one, reproduce it under the current versions and update its entry.

## Entry format

Every entry records:
- **Observed:** date, and the agent or person.
- **Setup:** OS, GPU and driver, package versions, model or export, how it was run.
- **Result:** what was seen, quoting the decisive line.
- **Reproduced:** how many times, under which variations.
- **Cause confidence:**
  - *confirmed*: cause found and fix verified;
  - *suspected*: plausible cause, not isolated;
  - *unknown*: not investigated;
  - *contradicted*: a higher tier disagrees;
  - *not applicable*: the entry records a state, not a failure.
- **Status:**
  - *current*: still relied on;
  - *needs re-test*: cause not settled, or versions moved on;
  - *misconfiguration*: Trackdub's own setup caused it;
  - *superseded*: no longer applies.
- **Acted on in:** files or PRs that encode a decision based on it, or "nothing".

Every field is required; write "unknown" or "nothing" rather than leaving one out. Add entries; do not rewrite history. When re-testing, append a dated result to the entry.

---

### O-1. A foreign `onnxruntime.dll` removed DirectML from the desktop

- **Observed:** 2026-10-07, Claude Code session.
- **Setup:**
  - OS and GPU: Windows 11 Pro 10.0.26200; NVIDIA GeForce RTX 5070, driver 617.42 as read on 2026-10-10 (the driver at observation time was not recorded).
  - Packages: the Windows App SDK 1.8-era Windows ML packages (exact version unknown) plus stock ORT 1.30 from the desktop build.
  - Model or export: every DirectML stage, not model-specific.
  - How run: Desktop app (Trackdub-gated). A build target, `AlignOnnxRuntimeNativeForGenAi`, copied stock ORT 1.30 over Windows ML's `onnxruntime.dll`.
- **Result:** Every DirectML stage silently ran on CPU. `GetEpDevices()` listed no `DmlExecutionProvider`.
- **Reproduced:** Yes. The fix (moving GenAI to `.WinML` and deleting the target) restored DirectML, measured end to end.
- **Cause confidence:** confirmed.
- **Status:** misconfiguration (Trackdub build step), now fixed.
- **Acted on in:** #419; Trackdub-gated branch `feat/winml-2.4-desktop`.
- **Lesson worth keeping:** any build step that copies `onnxruntime*.dll` into an output folder can replace Windows ML's runtime. Learn's warning against mixing GenAI flavors (Tier 1) points the same way.

### O-2. GenAI Whisper and Qwen2.5 failed on DirectML

- **Observed:** 2026-10-07, Claude Code session.
- **Setup:**
  - OS and GPU: Windows 11 Pro 10.0.26200; NVIDIA GeForce RTX 5070, driver 617.42 as read on 2026-10-10 (the driver at observation time was not recorded).
  - Packages: Windows ML 2.4.89 (ORT 1.27.1), GenAI.WinML 0.17.1.
  - Model or export: Trackdub's bundled Whisper and Qwen2.5 GenAI exports, which were built for CPU/CUDA, not DirectML.
  - How run: a standalone probe in `D:\tdhost\gp` that loads the model and generates.
- **Result:**
  - Whisper ended the host process inside `Generator.SetInputs`.
  - Qwen2.5 failed its first DirectML kernel with `DmlFusedNode` 0x80070057.
- **Reproduced:** On one machine, one export each. Not tried with DirectML-targeted exports or other drivers.
- **Cause confidence:** suspected. The exports were never built for DirectML, so this may say more about the exports than about GenAI on DirectML.
- **Status:** needs re-test before relaxing the exclusion.
- **Acted on in:** `GenAiProviders` in `StageRuntimeRequirements.cs`; the DirectML refusal in `OnnxExecutionProviderSmokeTester.cs`.

### O-3. Only the uppercase `DML` provider spelling took effect in GenAI

- **Observed:** 2026-10-07, Claude Code session.
- **Setup:** Same probe as O-2. `config.SetProviderOption("DML", "enable_graph_capture", "0")` versus lower-case `dml`.
- **Result:** The option appeared to take effect only with `DML`.
- **Reproduced:** Once.
- **Cause confidence:** unknown. GenAI main normalizes provider names case-insensitively ([upstream](../upstream/ort-and-genai-source.md)); 0.17.1's behaviour is unverified. The difference may have come from another variable in the probe.
- **Status:** needs re-test. Do not encode casing rules from this.
- **Acted on in:** nothing in code.

### O-4. GenAI on NvTensorRtRtx ended the host process

- **Observed:** before 2026-10-09 (recorded in the smoke tester's message), observer not recorded.
- **Setup:**
  - OS and GPU: unknown.
  - Packages: unknown.
  - Model or export: Trackdub's bundled GenAI models.
  - How run: GenAI model load on the TRT-RTX EP; the exact route is unknown.
- **Result:** A native stack overflow ended the host process.
- **Reproduced:** Unknown.
- **Cause confidence:** unknown.
- **Status:** needs re-test.
- **Acted on in:** `WithoutTensorRtFamilies` for GenAI in `StageRuntimeRequirements.cs`; the TRT refusal in `OnnxExecutionProviderSmokeTester.cs`.

### O-5. Full pipeline completed on Windows ML 2.4

- **Observed:** 2026-10-07, Claude Code session. Evidence lives in a local run folder, not in the repository.
- **Setup:**
  - OS and GPU: Windows 11 Pro 10.0.26200; NVIDIA GeForce RTX 5070, driver 617.42 as read on 2026-10-10 (the driver at observation time was not recorded).
  - Packages: Windows ML 2.4.89 (ORT 1.27.1), GenAI.WinML 0.17.1, after the DirectML VRAM factor change (#418).
  - Model or export: Trackdub's default per-stage models as planned at the time.
  - How run: a full dubbing pipeline run on a test clip, with no provider overrides.
- **Result:**

  | Stage | Provider |
  | --- | --- |
  | VAD | DirectML |
  | Diarization | TRT-RTX |
  | ASR (qwen3) | DirectML |
  | GenAI | CPU |
  | Translation | CPU |
  | TTS | CPU |

  The run completed with no overrides.
- **Reproduced:** Once.
- **Cause confidence:** not applicable.
- **Status:** needs re-test. It goes stale as soon as pins, the planner or exports change, so re-run before quoting it.
- **Acted on in:** nothing; it was used as evidence in #419's description.

### O-6. Managed ORT 1.30 runs against native ORT 1.27.1 on Windows

- **Observed:** 2026-10-09, from the build configuration, not from a failure.
- **Setup:** On the Windows TFM, `Microsoft.ML.OnnxRuntime.Gpu` is referenced managed-only, with `ExcludeAssets="native"`; the native ORT is Windows ML's.
- **Result:** The pipeline works (O-5). No crash has been attributed to the version gap.
- **Reproduced:** not applicable; this is a configuration fact.
- **Cause confidence:** not applicable. The risk is explained in [upstream](../upstream/ort-and-genai-source.md). Nobody has inspected the output folder to confirm which managed copy ships ([upstream/packages.md](../upstream/packages.md)).
- **Status:** superseded on 2026-10-10. The Windows host project no longer references stock managed ORT. Its output `Microsoft.ML.OnnxRuntime.dll` matched the Windows ML 2.4.89 package copy, and its `onnxruntime.dll` matched that package's win-x64 native. The CUDA worker output matched stock managed ORT 1.30 and `Microsoft.ML.OnnxRuntime.Gpu.Windows` 1.30 win-x64 native, under `inference-worker\` only. This was a file-hash check of a Debug build, not a model run.
- **Acted on in:** `src/Trackdub.Inference.Onnx/Trackdub.Inference.Onnx.csproj` (Windows ML managed binding on the host; stock managed ORT only for the worker host compile) and `src/Trackdub.InferenceWorker/Trackdub.InferenceWorker.csproj`.

### O-7. Deep scratch paths broke native DLL loading

- **Observed:** 2026-10-07, Claude Code session.
- **Setup:**
  - OS and GPU: Windows 11 Pro 10.0.26200; NVIDIA GeForce RTX 5070, driver 617.42 as read on 2026-10-10 (the driver at observation time was not recorded).
  - Packages: Windows ML 2.4.89, GenAI.WinML 0.17.1.
  - Model or export: not model-specific.
  - How run: probe executables built and run under a long temp path.
- **Result:** The native DLL loader failed. The same probe moved to `D:\tdhost\...` worked.
- **Reproduced:** Once.
- **Cause confidence:** suspected (path length).
- **Status:** current, as a practical tip only.
- **Acted on in:** nothing in code; probes since then have lived under `D:\tdhost\`.

### O-8. ResNet dynamic-batch rejection on the standalone sample

- **Observed:** 2026-10-10, Codex agent.
- **Setup:**
  - OS and GPU: Windows 11 Pro, build 26200; NVIDIA GeForce RTX 5070, driver 32.0.16.1742.
  - Packages: Windows ML 2.4.89; System.Drawing.Common 8.0.31; .NET SDK 10.0.401 / runtime 8.0.31.
  - Model or export: `resnet50-v2-7.onnx` (SHA-256 `79102261eb6e5fd7af5d27f41316293e388c5cb691e5d25bfb035c4f64fefe31`, 102 MB) from the Microsoft Learn walkthrough.
  - How run: standalone ResNetWalkthrough sample, `.agents/skills/windows-ml/samples/ResNetWalkthrough/`.
- **Result:** The sample's shape guard rejected the model because it declared a dynamic batch dimension (`[-1,3,224,224]` and `[-1,1000]`). The guard previously required the batch dimension to be exactly `1`.
- **Reproduced:** Once. The fix was verified by the same agent on the same machine.
- **Cause confidence:** confirmed. Guard fixed to accept `1` or `-1` for the batch position while rejecting any other value and preserving strict rank, spatial and output-shape checks. Binding a fixed batch-1 tensor against a model that declares dynamic batch is valid ONNX semantics.
- **Status:** current.
- **Acted on in:** `MatchesSingleImageShape` in `Program.cs` (PR #484).

### O-9. ResNet CPU inference, three executions

- **Observed:** 2026-10-10, Codex agent.
- **Setup:** Same as O-8. Explicit `CPUExecutionProvider`, CPU device 0.
- **Result:** Exit 0. Inference returned 1000 finite scores and top-five output:
  ```
  Class index 644: 28.9243%
  Class index 604: 11.6401%
  Class index 499: 5.8384%
  Class index 714: 4.7572%
  Class index 111: 2.7703%
  ```
- **Reproduced:** Once with this model/image combination. No labeled accuracy evaluation.
- **Cause confidence:** not applicable.
- **Status:** current, as a baseline for comparison only.
- **Acted on in:** nothing.

### O-10. ResNet DirectML inference

- **Observed:** 2026-10-10, Codex agent.
- **Setup:** Same as O-8. Explicit `DmlExecutionProvider`, GPU device 0.
- **Result:** Exit 0. Top-five output matched CPU scores to four decimal places (same values as O-9). No per-node placement trace was captured.
- **Reproduced:** Once.
- **Cause confidence:** not applicable.
- **Status:** current.
- **Acted on in:** nothing.

### O-11. ResNet DirectML with --cache selected the original model

- **Observed:** 2026-10-10, Codex agent.
- **Setup:** Same as O-8. `DmlExecutionProvider`, `--cache`.
- **Result:** Exit 0. Logged `Using original model; no unvalidated compiled artifact was selected.` Compiled-artifact promotion and reuse were not exercised on this path.
- **Reproduced:** Once.
- **Cause confidence:** not applicable.
- **Status:** current.
- **Acted on in:** nothing.

### O-12. TensorRT RTX catalog state during acquisition

- **Observed:** 2026-10-10, Codex agent.
- **Setup:** Same as O-8. `NvTensorRtRtxExecutionProvider` without `--download`.
- **Result:** Exit 3; catalog reported `NotPresent`. A concurrent process run during an active download by another process also reported `NotPresent`, even though `Get-AppxPackage` already listed the EP package. The sample stopped without silently substituting another provider.
- **Reproduced:** Once per variant.
- **Cause confidence:** not applicable (behaviour matches documented install states). The intermediate `NotPresent` during download is unexpected but not investigated.
- **Status:** needs re-test if the catalog readiness API changes.
- **Acted on in:** nothing.

### O-13. TensorRT RTX catalog preparation and original-model inference

- **Observed:** 2026-10-10, Codex agent.
- **Setup:** Same as O-8. `NvTensorRtRtxExecutionProvider`, `--download`, after `Get-AppxPackage` confirmed both `Microsoft.WinML.NVIDIA.TRT-RTX.EP.2` and `Microsoft.WinML.NVIDIA.TRT-RTX.EP.Framework.2` version `2.30.49.0`.
- **Result:** Exit 0 after acquisition (~4 min). Dynamic-shape profile warnings appeared in native diagnostics; no undocumented options were added. Uncached run top-five class indices matched O-9/O-10; highest score was 29.0548%.
- **Reproduced:** Once.
- **Cause confidence:** not applicable.
- **Status:** current.
- **Acted on in:** nothing.

### O-14. TensorRT RTX canonical EP name for cache lookup

- **Observed:** 2026-10-10, Codex agent.
- **Setup:** Same as O-8. `NvTensorRtRtxExecutionProvider`, `--download`, `--cache`.
- **Result:** The device reported `NvTensorRTRTXExecutionProvider` (different casing from the CLI argument). Using the CLI spelling in compatibility metadata returned no usable metadata. Switching to the device's `EpName` property caused compilation to report `EP_SUPPORTED_OPTIMAL`.
- **Reproduced:** Once.
- **Cause confidence:** confirmed for this provider/version. Not generalised to every provider.
- **Status:** current.
- **Acted on in:** `GetValidatedModelPath` and `IsOptimal` in `Program.cs` (PR #484). The `epName` parameter now uses `selected[0].EpName` rather than the command-line selection string.

### O-15. TensorRT RTX cache reuse across processes

- **Observed:** 2026-10-10, Codex agent. Subsequent to O-14 (compilation published the cache index).
- **Setup:** Same as O-8. New process, `NvTensorRtRtxExecutionProvider`, `--cache` (no `--download`).
- **Result:** Exit 0. Logged `Reusing source-matched, EP-validated compiled model.` Top-five output:
  ```
  Class index 644: 29.2965%
  Class index 604: 11.6305%
  Class index 499: 5.7555%
  Class index 714: 4.6999%
  Class index 111: 2.7831%
  ```
  Scores differed from O-9/O-10 and from the O-13 uncached run; top-five indices were the same across all.
- **Reproduced:** Once.
- **Cause confidence:** not applicable. Score variation across EP backends and engine builds is expected.
- **Status:** current.
- **Acted on in:** nothing.

### O-16. PR #484 Release build, zero warnings

- **Observed:** 2026-10-15, Codex agent.
- **Setup:** Same as O-8 (OS/GPU/packages). Rebuilt the isolated sample from `main` at the PR #484 commit, Release, warnings-as-errors.
- **Result:** Zero warnings, zero errors. Eight shape-guard cases passed: fixed and dynamic input batch accepted; batch 2, a dynamic spatial dimension and wrong rank rejected; fixed and dynamic output batch accepted; batch 0 rejected. No-argument usage returned exit code 2.
- **Reproduced:** Once.
- **Cause confidence:** not applicable.
- **Status:** current.
- **Acted on in:** nothing (verification pass, not a code change).

### O-17. QNN HTP options and static dimension overrides on Snapdragon X2 Elite

- **Observed:** 2026-12-14, Antigravity session (verified live on QDC `sa1109938` and `sa1110251`).
- **Setup:**
  - OS and GPU/NPU: Windows 11 `10.0.28000` ARM64; Snapdragon X2 Elite `X2E88100`, Hexagon NPU driver `30.0.225.0`, Adreno X2-90 GPU driver `32.0.157.0`.
  - Packages: Windows ML `Microsoft.WinML.Qualcomm.QNN.EP.Framework.2` `2.2510.57.0`, self-contained `win-arm64` `Trackdub.Benchmarks.DevHost.exe` and `QnnDiag` probe.
  - Model or export: `2d106det_qdq_int8`, `scrfd_500m_qdq_int8`, `latentsync_vae_enc`, `cosyvoice_flow_fp32`, `kokoro`, `silero_vad`.
  - How run: Live A/B benchmarks and ORT JSON profiling over SSH on QDC.
- **Result:**
  - Passing `"htp_performance_mode": "burst"` and `"htp_graph_finalization_optimization_mode": "3"` sped up `2d106det_qdq_int8` from `1.08 ms` to `0.143 ms` avg (`7.55x`) and `scrfd_500m_qdq_int8` from `1.43 ms` to `0.459 ms` avg (`3.11x`).
  - Dynamic symbolic dimensions forced `latentsync_vae_enc` (`0.2%` QNN, `1656.25 ms`) and `cosyvoice_flow_fp32` (`11.9%` QNN, `18.58 ms`) onto CPU; pinning them via `AddFreeDimensionOverrideByName` flipped both to `100.0%` QNN (`87.43 ms` and `1.28 ms`).
  - Adreno `DmlExecutionProvider` was slower than Oryon CPU on small vision/audio models (`scrfd_500m_qdq_int8` `31.25 ms` vs `5.92–8.11 ms`; `sepformer_osd` `64.83 ms` vs `2.91 ms`) and failed `ConvTranspose`/`AveragePool`/QDQ ops.
- **Reproduced:** Yes, across Waves 1–3 and `QnnDiag` A/B runs on `sa1109938` and `sa1110251`.
- **Cause confidence:** confirmed (corroborated by Tier-2 ORT `qnn_execution_provider.cc:422-440` and `winml-cli` `ep_device.py:377-389`).
- **Status:** current.
- **Acted on in:** `WinMlCatalogSessionOptionsExtensions.cs`, `QualcommAdrenoProviderOrdering.cs`, `RuntimePlanFactory.cs`, `OnnxModelBenchmarkRunner.cs`, and `docs/reference/qualcomm-qnn-arm64-findings.md`.

### O-18. Input-boundary `QuantizeLinear` hides QNN execution from `GetEpDeviceForInputs()`

- **Observed:** 2026-12-14, Antigravity session (verified live on QDC `sa1110251`).
- **Setup:** Same as O-17; static INT8 QDQ `2d106det_qdq_int8.onnx` and `scrfd_500m_qdq_int8.onnx` under `QNNExecutionProvider`.
- **Result:** `QnnModel::ComposeGraph` compiled and ran the entire QDQ body on Hexagon HTP (`93.7%` and `76.8%` of profiled node time), but ORT placed the single input `QuantizeLinear` node on `CPUExecutionProvider`, causing `session.GetEpDeviceForInputs()` to report `CPUExecutionProvider` and `Trackdub.Benchmarks.DevHost` to throw `"Explicit qnn benchmark resolved to 'cpu'; refusing to report it as qnn."`
- **Reproduced:** Yes, on both QDQ face models on `sa1109938` and `sa1110251`.
- **Cause confidence:** confirmed via ORT verbose `VerifyEachNodeIsAssignedToAnEp` logs and ORT JSON profiling.
- **Status:** current.
- **Acted on in:** `AnalyzeProfileExecutionProviderCoverage` in `OnnxModelBenchmarkRunner.cs`.

### O-19. ResNet sample Release build and CPU/DirectML inference on Windows ML 2.6.93

- **Observed:** 2026-12-16, Freebuff (Buffy) session.
- **Setup:**
  - OS and GPU: Windows 11 Pro 10.0.26300; NVIDIA GeForce RTX 5070, driver 32.0.16.2147.
  - Packages: Windows ML 2.6.93 (ORT 1.30.1); System.Drawing.Common 8.0.31; .NET SDK 11.0.101 / runtime 8.0.34.
  - Model or export: `resnet50-v2-7.onnx` (SHA-256 `79102261eb6e5fd7af5d27f41316293e388c5cb691e5d25bfb035c4f64fefe31`, 102 MB) from the Microsoft Learn walkthrough; synthetic 320×240 PNG generated for this run.
  - How run: standalone ResNetWalkthrough sample, `.agents/skills/windows-ml/samples/ResNetWalkthrough/`, after updating the package pin to 2.6.93 and re-evaluating `packages.lock.json`.
- **Result:**
  - `dotnet build -c Release -m:1`: 0 warnings, 0 errors. No-argument run returned exit code 2.
  - CPU (`CPUExecutionProvider`, CPU device 0): exit 0, 1000 finite scores, top five:
    ```
    Class index 722: 67.7443%
    Class index 417: 2.9315%
    Class index 107: 1.9186%
    Class index 818: 1.6706%
    Class index 950: 1.2624%
    ```
  - DirectML (`DmlExecutionProvider`, GPU device 0): exit 0, same top-five indices; scores matched CPU to within 0.0001 percentage point (highest score 67.7444%).
- **Reproduced:** Once per path. No labeled accuracy evaluation; synthetic image; no per-node placement trace.
- **Cause confidence:** not applicable.
- **Status:** current, as a baseline for comparison only.
- **Acted on in:** sample pin in `ResNetWalkthrough.csproj` (2.6.93), `packages.lock.json`, sample `README.md` and `runtime-validation.md`.

### O-20. ResNet TensorRT RTX and cache paths on Windows ML 2.6.93

- **Observed:** 2026-12-16, Freebuff (Buffy) session.
- **Setup:**
  - OS and GPU: Windows 11 Pro 10.0.26300; NVIDIA GeForce RTX 5070, driver 32.0.16.2147.
  - Packages: Windows ML 2.6.93 (ORT 1.30.1); System.Drawing.Common 8.0.31; .NET SDK 11.0.101 / runtime 8.0.34. Installed TRT-RTX EP packages: `Microsoft.WinML.NVIDIA.TRT-RTX.EP.2` and `Microsoft.WinML.NVIDIA.TRT-RTX.EP.Framework.2` 2.50.53.0 (newer than 2.30.49.0 in O-13).
  - Model or export: `resnet50-v2-7.onnx` (SHA-256 `79102261eb6e5fd7af5d27f41316293e388c5cb691e5d25bfb035c4f64fefe31`, 102 MB) from the Microsoft Learn walkthrough; a new synthetic 320×240 PNG (SHA-256 `ff8ec99fa8e154d95a0111e6a7963d48afd8fd9cef1a60443d93dfd07d3a1479`) different from the O-19 image.
  - How run: standalone ResNetWalkthrough sample, `.agents/skills/windows-ml/samples/ResNetWalkthrough/`, rebuilt in Release against the 2.6.93 pin (locked restore; 0 warnings, 0 errors); sample cache absent before the runs.
- **Result:**
  - DirectML `--cache` (`DmlExecutionProvider`, GPU device 0): exit 0. Logged `Using original model; no unvalidated compiled artifact was selected.` Top five: `722: 65.6405%`, `417: 5.6838%`, `818: 2.4922%`, `950: 2.4372%`, `951: 1.7220%`. The cache held an unpublished generation directory (compiled `model.onnx`, 102,443,906 bytes) and no `validated.txt` at the cache-key root.
  - TensorRT RTX uncached (`NvTensorRtRtxExecutionProvider`, GPU device 0, no `--download`): exit 0. Catalog reported `NvTensorRTRTXExecutionProvider: NotReady`; preparation and registration succeeded. Dynamic-shape profile warnings appeared in native diagnostics; top five: `722: 65.5129%`, `417: 5.6971%`, `818: 2.4940%`, `950: 2.4286%`, `951: 1.7428%`.
  - TensorRT RTX `--cache`, first run: exit 0. Logged `Compiled-model compatibility: EP_SUPPORTED_OPTIMAL` and `Compiled artifact validated; published cache index.` The cache-key root holds `validated.txt` (32 bytes) with the published generation GUID; that generation directory holds `model.onnx` (1,202 bytes) and an `.engine` sidecar (103,471,356 bytes); top five: `722: 65.5782%`, `417: 5.6902%`, `818: 2.5020%`, `950: 2.4409%`, `951: 1.7179%`.
  - TensorRT RTX `--cache`, new process (no `--download`): exit 0. Logged `Compiled-model compatibility: EP_SUPPORTED_OPTIMAL` and `Reusing source-matched, EP-validated compiled model.` Printed top-five scores matched the first cached run; cache file times were unchanged.
  - All four runs returned the same top-five class indices (722, 417, 818, 950, 951); scores differed across backends and engine builds.
- **Reproduced:** Once per path (four runs) with the same model and image. No labeled accuracy evaluation; no per-node placement trace.
- **Cause confidence:** not applicable.
- **Status:** current, as a validation baseline for Windows ML 2.6.93.
- **Acted on in:** `samples/ResNetWalkthrough/runtime-validation.md` and sample `README.md`.

### O-21. ResNet WebGPU inference on Windows ML 2.6.93

- **Observed:** 2026-12-16, Freebuff (Buffy) session.
- **Setup:**
  - OS and GPU: Windows 11 Pro 10.0.26300; NVIDIA GeForce RTX 5070, driver 32.0.16.2147.
  - Packages: Windows ML 2.6.93 (ORT 1.30.1); System.Drawing.Common 8.0.31; .NET SDK 11.0.101 / runtime 8.0.34. Installed WebGPU EP package: `Microsoft.WinML.ONNX.WebGPU.EP.2` 0.6.0.0.
  - Model or export: `resnet50-v2-7.onnx` (SHA-256 `79102261eb6e5fd7af5d27f41316293e388c5cb691e5d25bfb035c4f64fefe31`, 102 MB) from the Microsoft Learn walkthrough; synthetic 320×240 PNG (SHA-256 `ff8ec99fa8e154d95a0111e6a7963d48afd8fd9cef1a60443d93dfd07d3a1479`, the same image as O-20).
  - How run: standalone ResNetWalkthrough sample, `.agents/skills/windows-ml/samples/ResNetWalkthrough/`, rebuilt in Release against the 2.6.93 pin (locked restore; 0 warnings, 0 errors). From `D:\Temp\winml-run` using the sample Release executable (`$exe`, path in `runtime-validation.md`): `& $exe resnet50-v2-7.onnx photo.png WebGpuExecutionProvider GPU 0`, without `--download` or `--cache`. The sample used its explicit WebGPU sequence: prepare and register, create and run one session, then call `UnregisterExecutionProviderLibrary("WebGpuExecutionProvider")` in `finally` after session disposal.
- **Result:**
  - Exit 0. Catalog reported `WebGpuExecutionProvider: NotReady`; enumeration reported `Matching device 0: WebGpuExecutionProvider, Microsoft, GPU`. Preparation and registration succeeded, and the sample required and received 1000 finite logits. Top five:
    ```
    Class index 722: 65.6405%
    Class index 417: 5.6838%
    Class index 818: 2.4921%
    Class index 950: 2.4371%
    Class index 951: 1.7220%
    ```
  - Top-five indices matched O-20; scores were within 0.0001 percentage point of the O-20 DirectML run (`722: 65.6405%`, `417: 5.6838%`, `818: 2.4922%`, `950: 2.4372%`, `951: 1.7220%`). Exit 0 means the `finally` cleanup, including the WebGPU unregister call, completed without an unhandled exception.
- **Reproduced:** Once. No labeled accuracy evaluation; no per-node placement trace, so full WebGPU graph coverage is not established.
- **Cause confidence:** not applicable.
- **Status:** current, as a validation baseline for Windows ML 2.6.93.
- **Acted on in:** `samples/ResNetWalkthrough/runtime-validation.md` and sample `README.md`.

### O-22. ResNet WebGPU and TensorRT RTX placement and latency on Windows ML 2.6.93

- **Observed:** 2026-12-16, Freebuff (Buffy) session.
- **Setup:**
  - OS and GPU: Windows 11 Pro 10.0.26300; NVIDIA GeForce RTX 5070, driver 32.0.16.2147.
  - Packages: Windows ML 2.6.93 (ORT 1.30.1); System.Drawing.Common 8.0.31; .NET SDK 11.0.101 / runtime 8.0.34. Installed WebGPU EP package `Microsoft.WinML.ONNX.WebGPU.EP.2` 0.6.0.0; TensorRT RTX packages `Microsoft.WinML.NVIDIA.TRT-RTX.EP.2` and `Microsoft.WinML.NVIDIA.TRT-RTX.EP.Framework.2` 2.50.53.0. ETW `EpDeviceUsage` records logged `epVersion` 0.6.0 for WebGPU and 0.5.0 for TensorRT RTX.
  - Model or export: `resnet50-v2-7.onnx` (SHA-256 `79102261eb6e5fd7af5d27f41316293e388c5cb691e5d25bfb035c4f64fefe31`, 102 MB) from the Microsoft Learn walkthrough; a new synthetic 320×240 PNG with SHA-256 `2998cffb5fd5fbfda547951774b6378eaf1e10fa8d37340b1745342514cc3cbc` (different from the O-19/O-20/O-21 images).
  - How run: standalone Release sample (`--profile <dir> --runs 10`, 2 warmups excluded) under `Invoke-ResNetProviderValidation.ps1`, run from elevated PowerShell with Microsoft's `WinML.wprp` profile and WPR; each provider used explicit GPU 0 and no `--download` or `--cache`. The wrapper decoded the ETL with built-in `tracerpt.exe` and checked the Task=EpDeviceUsage fields and ORT `All nodes placed on` log messages.
- **Result:**
  - Both providers exited 0, and the sample ORT event-trace placement checks passed. The contemporaneous run notes also record passing Windows ML ETW checks, but raw ETL/XML/result artifacts are not committed and those ETW results cannot be independently audited here.
  - WebGPU: 110 unique nodes and 1,320 profiled Node events (12 runs including warmups), all attributed to `WebGpuExecutionProvider` in the ORT profile. The historical ETW record lists `executionProviderType=WebGpuExecutionProvider`, `hardwareDeviceType=GPU`, `assignedNodeCount=110`; `CPUExecutionProvider` had `assignedNodeCount=0` and CPU fallback was recorded as `NONE - all 110 nodes ran on GPU`. These ETW values are not independently auditable from committed artifacts. The ORT log line reported `All nodes placed on [WebGpuExecutionProvider]. Number of nodes: 110`. Measured `session.Run` latency: min 13.26 ms, median 17.07 ms, mean 16.74 ms, max 19.21 ms (samples: 13.2554, 17.1453, 17.3537, 16.8417, 16.9949, 17.7045, 17.2066, 19.2149, 14.823, 16.8514; decisive line: `Latency (session.Run, 2 warmup runs excluded): runs=10, min=13.26 ms, median=17.07 ms, mean=16.74 ms, max=19.21 ms`). Top five indices: 852, 722, 902, 488, 714.
  - TensorRT RTX: 1 unique fused node (`NvTensorRTRTXExecutionProvider_..._kernel_time`) and 12 profiled Node events, all attributed to `NvTensorRTRTXExecutionProvider` in the ORT profile. The historical ETW record lists `executionProviderType=NvTensorRTRTXExecutionProvider`, `hardwareDeviceType=GPU`, `assignedNodeCount=1`; `CPUExecutionProvider` had `assignedNodeCount=0` and CPU fallback was recorded as `NONE - all 1 nodes ran on GPU`. These ETW values are not independently auditable from committed artifacts. The ORT log line reported `All nodes placed on [NvTensorRTRTXExecutionProvider]. Number of nodes: 1`. Measured `session.Run` latency: min 1.32 ms, median 1.42 ms, mean 1.44 ms, max 1.62 ms (samples: 1.616, 1.4862, 1.3981, 1.4408, 1.3806, 1.4459, 1.5532, 1.3902, 1.361, 1.3212; decisive line: `Latency (session.Run, 2 warmup runs excluded): runs=10, min=1.32 ms, median=1.42 ms, mean=1.44 ms, max=1.62 ms`). Top five indices matched WebGPU (852, 722, 902, 488, 714); scores differed as expected.
  - Windows ML's ORT wrote the profile JSON in the process working directory and `EndProfiling()` returned only its file name; the sample now sets the working directory to the `--profile` directory before session creation, moves the file if ORT reports it elsewhere, and records that path in the validation report. Microsoft's `Get-WinMLRundown.ps1`/`wpaexporter.exe` path was not used; the wrapper reads the same `EpDeviceUsage` ETW events directly.
- **Reproduced:** The notes report one ETW-captured run per provider (10 measured runs, 2 warmups each); the raw ETW artifacts are not committed for independent audit. Direct non-ETW `--profile` runs with 5 measured runs per provider also passed earlier in the session. No second host, driver or image was tested.
- **Cause confidence:** not applicable (validation state).
- **Status:** ORT-profile placement and latency baseline on Windows ML 2.6.93 for WebGPU and uncached TensorRT RTX on this host, model and image. The historical ETW assigned-node/fallback results were reported as passing but are not independently auditable from committed evidence because the raw ETL/XML/result artifacts are absent. [Microsoft documents `tracerpt -l` as optional](https://learn.microsoft.com/en-us/windows-server/administration/windows-commands/tracerpt), so the historical positional ETL argument alone does not establish a conversion failure; the wrapper now supplies `-l` explicitly, and an elevated rerun can reproduce the evidence. This does not close O-20's no-per-node-trace gaps for DirectML `--cache` or TensorRT RTX `--cache` (different image, so scores are not directly comparable).
- **Acted on in:** `samples/ResNetWalkthrough/Program.cs` (`--profile`, `--runs`), `samples/ResNetWalkthrough/Invoke-ResNetProviderValidation.ps1`, sample `README.md` and `runtime-validation.md`.

### O-23. ResNet placement validation failure paths on Windows ML 2.6.93

- **Observed:** 2026-12-16, Freebuff (Buffy) session.
- **Setup:**
  - Same host as O-22 (Windows 11 Pro 10.0.26300, NVIDIA GeForce RTX 5070, Windows ML 2.6.93 / ORT 1.30.1, WebGPU EP 0.6.0.0).
  - How run: elevated `Test-ResNetValidationFailurePaths.ps1` with the built Release sample. The sample failure case used an embedded synthetic 1,048-byte ONNX model (SHA-256 `f48522f7fab166fbabfcc3ee4cf88f66dc0c8902fce482c16f85f34e91126858`; float32 input `[1,3,224,224]`, float32 output `[1,1000]`, opset 13) with CPU-only `NonMaxSuppression` and `Cast`, `WebGpuExecutionProvider`, `--profile --runs 1` (2 warmups excluded). ETW wrapper cases ran the real `Invoke-ResNetProviderValidation.ps1` with temporary stub `wpr.exe`, `tracerpt.exe` and sample executables plus synthetic `EpDeviceUsage` XML fixtures; no real WPR/ETW trace, model download or Store call was used.
- **Result:**
  - Mixed CPU fallback: sample exited 4. ORT profile had 11 unique WebGPU nodes / 33 Node events and 2 unique CPU nodes / 6 Node events (`Cast`, `NonMaxSuppression`); 6 of 39 Node events ran outside `WebGpuExecutionProvider`. The validation report had `placement.passed=false` and its failure reason named `CPUExecutionProvider`.
  - ETW wrapper control (10 assigned GPU nodes, 0 assigned CPU nodes, valid 3-sample report): exited 0; CPU fallback `NONE - all 10 nodes ran on GPU`; sample report schema/provider and latency samples valid; ETW passed.
  - ETW wrapper non-NONE fallback (10 assigned GPU nodes, 2 assigned CPU nodes, valid report): exited 1; CPU fallback `PARTIAL - 2 of 12 nodes ran on CPU`; sample exit code 0, ORT placement/report and latency valid, ETW placement failed with the non-NONE fallback failure recorded.
  - ETW wrapper missing latency samples (report omitted `latencyMs.samples`): exited 1; ETW passed, sample exit code 0, report schema/provider valid, latency report invalid, and failure recorded `Sample validation report did not contain 3 finite measured latency samples.`
- **Reproduced:** Three times for each of the four cases in separate elevated runs on 2026-12-16 (once before and twice after tightening the check assertions).
- **Cause confidence:** not applicable (validation failure-path behavior).
- **Status:** historical regression check for sample placement and wrapper result logic on Windows ML 2.6.93. Its tracerpt stub checked only `-o`, not `-l`, so the ETL input syntax was not validated; the corrected stub needs an elevated rerun.
- **Acted on in:** `samples/ResNetWalkthrough/Test-ResNetValidationFailurePaths.ps1`, sample `README.md` and `runtime-validation.md`.

### O-24. Repeatable ResNet validation matrix script on Windows ML 2.6.93

- **Observed:** 2026-12-16, Freebuff (Buffy) session.
- **Setup:**
  - Same host and runtime as O-22 (Windows 11 Pro 10.0.26300, NVIDIA GeForce RTX 5070, Windows ML 2.6.93 / ORT 1.30.1, WebGPU EP 0.6.0.0, TensorRT RTX 2.50.53.0).
  - How run: Windows PowerShell `Invoke-ResNetValidationMatrix.ps1` with the built Release sample (SHA-256 `B51DCFDD15FFE6957EBE44901723C2E417D4170823A6F7431AA8345D220710C1`), `resnet50-v2-7.onnx` (SHA-256 `79102261eb6e5fd7af5d27f41316293e388c5cb691e5d25bfb035c4f64fefe31`), and a 32×32 white PNG (SHA-256 `e10c13f4f388d6b5f1a1c6a30f06f84e29069686f0c02115c4f33c690a5395c2`, the script's default hash; recipe in sample README). Each matrix row used `--profile --runs 1` (2 warmups excluded); no `--download`, no `--cache`, no WPR/ETW capture, no administrator rights.
  - Cases: invalid `-Runs` values (0, 101, abc); hash mismatch with explicit O-22 image hash `2998cffb5fd5fbfda547951774b6378eaf1e10fa8d37340b1745342514cc3cbc`; non-empty output folder reuse; full default 12-row matrix using the default image hash; four-row host-supported subset; single CPU row with default output folder creation; non-executable `-SamplePath` `.exe` file; temporary `csc.exe` stub with dummy hashed model/image files for valid, missing/multiple/malformed report, field-mismatch, exit-3 and exit-4 cases.
- **Result:**
  - Invalid `-Runs`: values 0, 101 and abc each exited 2 with `Preflight failed: Runs must be an integer from 1 to 100.` before file checks.
  - Hash mismatch (explicit O-22 hash against the white PNG): exit 2; `Preflight failed: Image SHA-256 mismatch`; no output folder was created.
  - Non-empty output folder: reusing `full-matrix` exited 2 with `Preflight failed: OutputDirectory must be new or empty to keep runs separate`.
  - Full default matrix: exit 0. All 12 row folders contained `run.log`, `exit-code.txt` and `command.txt`; `matrix-summary.json` and `matrix-summary.txt` were written at the folder root. CPU (76 unique nodes, median 39.1982 ms), DirectML (91, 8.0308 ms), WebGPU (110, 9.5704 ms) and TensorRT RTX (1, 1.3846 ms) exited 0; each validation report had `schemaVersion=1`, matching requested/selected provider (TensorRT RTX selected `NvTensorRTRTXExecutionProvider`, equal case-insensitively), device type and index, matching model/image hashes, boolean `placement.passed=true` with `targetNodeExecutions=totalNodeExecutions`, `warmupRuns=2`, `measuredRuns=1`, a finite latency summary and one finite latency sample, and all four reports passed the strict recheck. AMDGPU; OpenVINO CPU/GPU/NPU; QNN GPU/NPU; VitisAI NPU; and MIGraphX GPU exited 3 with `not offered on this device/package combination`, had no report, and were classified `Unavailable`. Summary JSON recorded `hashesVerified=true`, `rowCount=12`, `passedCount=4`, `unavailableCount=8`, `failedCount=0`, `overallExitCode=0`, `validationReportVerified=true` for all four passing rows, and empty `error` and `validationReportError` for all rows. It also recorded Windows ML `2.6.93.61995`, ORT `1.30.1.20261030.2.1ef9e54`, DirectML `1.15.4+241025-1615.1.dml-1.15.fac7597`, installed `Microsoft.WinML.NVIDIA.TRT-RTX.EP.2` and `Microsoft.WinML.NVIDIA.TRT-RTX.EP.Framework.2` 2.50.53.0, `Microsoft.WinML.ONNX.WebGPU.EP.2` 0.6.0.0, and GPU `NVIDIA GeForce RTX 5070` with driver `32.0.16.2147`.
  - Four-row subset (CPU, DirectML, WebGPU, TensorRT RTX): exit 0; all 4 rows passed and all 4 reports were verified; `overallExitCode=0`.
  - Single CPU row with default output folder: exit 0; auto-created `ResNetValidationMatrix-<timestamp>-<suffix>` folder; one verified passing row; `rows` was a one-element JSON array.
  - Stub-backed failure/report checks: a temporary `csc.exe` stub with dummy hashed model/image files gave `Passed` (exit 0) for a valid report. Missing report, multiple reports, empty or invalid JSON, wrong requested or selected provider, device type, device index, model hash, image hash, warmup runs or measured runs, string `placement.passed`, wrong placement target provider or node counts, and missing, scalar, wrong-count or non-finite latency data each gave `Failed` (exit 1) with `validationReportVerified=false` and a specific `validationReportError`. Exit 3 with not-offered text gave `Unavailable` (exit 0); other exit 3 and exit 4 gave `Failed` (exit 1).
  - Row error handling: with `-SamplePath` set to a non-executable `.exe` file, exit 1; the row was `Failed` with exit code -1 and error text in `matrix-summary.json`; `run.log` (with `Matrix script error`), `exit-code.txt` and `command.txt` existed and both summaries were written.
  - Output and test artifacts in `D:\Temp\resnet-matrix-test` were deleted after recording.
- **Reproduced:** Once for each case on 2026-12-16 after the script added strict latency and report checks, per-row error handling, `Unavailable` classification, environment metadata and the default white-PNG image hash.
- **Cause confidence:** not applicable (validation harness result). Exit-3 rows reflect provider availability on this host, not an assertion about other hardware.
- **Status:** current repeatable matrix runner and single-host baseline; provider availability rows are host-specific.
- **Acted on in:** `samples/ResNetWalkthrough/Invoke-ResNetValidationMatrix.ps1`, sample `README.md` and `runtime-validation.md`.

### O-25. Repeatable non-elevated ResNet validation matrix test

- **Observed:** 2026-12-16, Freebuff (Buffy) session.
- **Setup:**
  - Windows PowerShell 5.1, non-elevated, no built sample, downloaded model or network access; `Test-ResNetValidationMatrix.ps1` compiles a temporary C# stub sample with `%WINDIR%\Microsoft.NET\Framework64\v4.0.30319\csc.exe`, writes dummy model/image files under the system temp folder, runs `Invoke-ResNetValidationMatrix.ps1` through Windows PowerShell 5.1, and removes temporary files in `finally`. `Invoke-ResNetValidationMatrix.ps1` and `Invoke-ResNetProviderValidation.ps1` now dot-source `ResNetValidationReportChecks.ps1` for report discovery, SHA-256 hashing and the strict report checks.
  - The elevated `Test-ResNetValidationFailurePaths.ps1` wrapper run was not repeated because this session was not elevated; O-26/O-27 record those elevated checks.
- **Result:**
  - PowerShell parser check passed for all five sample scripts.
  - Valid report run (`CPUExecutionProvider:CPU:1`, to exercise a non-zero device index): exit 0; `matrix-summary.json` recorded `hashesVerified=true`, `rowCount=1`, `passedCount=1`, `unavailableCount=0`, `failedCount=0`, `overallExitCode=0`, `rows` as a one-element JSON array, `status=Passed`, `validationReportVerified=true`, and empty `validationReportError` and `error`; `run.log`, `exit-code.txt`, `command.txt`, `matrix-summary.txt` and the verified report existed.
  - Stub-backed negative/classification run (26 rows, `--runs 3`): exit 1; 1 `Passed` (`CaseValid`, GPU device type), 1 `Unavailable` (`CaseExit3Unavailable`, exit 3), 24 `Failed` (`CaseExit3Other`, `CaseExit4`, and 22 report failures). Each failed report row exited 0 with `validationReportVerified=false` and exact expected `validationReportError`: missing report, multiple reports, empty report, invalid JSON (parse error prefix), wrong schema (2), wrong requested/selected provider, device type, device index, model hash, image hash, warmup runs (1) and measured runs (4), string `placement.passed`, wrong `placement.targetProvider`, wrong node executions (`9/10`), missing `latencyMs`, non-finite `latencyMs.max`, missing samples, scalar samples, wrong sample count (`2` vs `3`) and non-finite sample (`finite=2 count=3 expected=3`). Every row had `run.log`, `command.txt` and `exit-code.txt` with the expected exit code.
  - All-Unavailable run (`CaseExit3Unavailable:CPU:0`, 1 row): exit 0; `overallExitCode=0`, `rowCount=1`, `passedCount=0`, `unavailableCount=1`, `failedCount=0`; row `status=Unavailable`, `exitCode=3`, `validationReportVerified=false`, empty report and row errors, `exit-code.txt` `3`, and both summaries written.
  - Row launch error (non-executable `.exe`, 2 rows): exit 1; both rows `Failed` with exit code -1, non-empty `error`, `validationReportVerified=false`, `run.log` containing `Matrix script error`, `exit-code.txt` `-1`, and both summaries written.
  - Preflight: `-Runs` 0, 101 and abc each exited 2 with `Preflight failed: Runs must be an integer from 1 to 100.`; model and image hash mismatches exited 2 with their mismatch errors; invalid `-EpMatrix` device type exited 2 with `Preflight failed: Invalid device type`; a non-empty output folder exited 2 with `Preflight failed: OutputDirectory must be new or empty to keep runs separate:` and kept its existing file. None of the failing preflight cases created an output folder or summary.
  - Temporary test folders were deleted after the checks; `git diff --check` passed.
- **Reproduced:** Once for each case on 2026-12-16 with `Test-ResNetValidationMatrix.ps1`.
- **Cause confidence:** not applicable (validation harness and refactor check).
- **Status:** current repeatable non-elevated regression check for the matrix script and the shared strict report checks exercised through that matrix; the elevated ETW wrapper failure-path run was covered separately in O-26/O-27.
- **Acted on in:** `samples/ResNetWalkthrough/Test-ResNetValidationMatrix.ps1`, `ResNetValidationReportChecks.ps1`, `Invoke-ResNetValidationMatrix.ps1`, `Invoke-ResNetProviderValidation.ps1`, `Test-ResNetValidationFailurePaths.ps1`, sample `README.md` and `runtime-validation.md`.

### O-26. Elevated failure-path rerun with shared report checks and new wrapper report cases

- **Observed:** 2026-12-16, Freebuff (Buffy) session.
- **Setup:**
  - Same host and runtime as O-22 (Windows ML 2.6.93 / ORT 1.30.1, WebGPU EP 0.6.0.0), built Release sample, elevated Windows PowerShell running `Test-ResNetValidationFailurePaths.ps1` after `Invoke-ResNetProviderValidation.ps1` switched to the shared `ResNetValidationReportChecks.ps1` checks.
  - New stub-backed wrapper cases: `multiple-reports` (stub writes both `WebGpuExecutionProvider-validation.json` and `ZExtra-validation.json`) and `wrong-report-field` (stub writes `imageSha256` as 64 zeros). The script's C# stub was also extended so its baseline report passes the strict checks (`selectedExecutionProvider`, `deviceType`, `deviceIndex`, `modelSha256`, `imageSha256`, `warmupRuns`, `measuredRuns`, placement target provider and node execution counts).
- **Result:**
  - Script exited 0 with all six checks passing: mixed CPU fallback, ETW wrapper control, `PARTIAL` CPU fallback, missing latency samples, multiple reports, and wrong report field.
  - Mixed CPU fallback: real sample exited 4; 11 unique WebGPU nodes (33 Node events) and 2 unique CPU nodes (6 events); 6 of 39 Node events ran outside `WebGpuExecutionProvider`.
  - Wrapper control: exit 0; CPU fallback `NONE - all 10 nodes ran on GPU`; `SampleReportValid=true`, `LatencyReportValid=true`, `OrtProfilePlacementPassed=true`, schema version 1, measured runs 3, `SampleValidationReportError` empty, 0 failures.
  - `PARTIAL` fallback: exit 1; CPU fallback `PARTIAL - 2 of 12 nodes ran on CPU`; sample exit 0, ORT placement/report and latency valid, ETW failed, 1 failure.
  - Missing latency samples: exit 1; ETW passed; `SampleReportValid=true` (strict base checks), `LatencyReportValid=false`, `OrtProfilePlacementPassed=true`, schema version 1, measured runs 3, `SampleValidationReportError = Validation report check failed: latencyMs.samples missing.`; failure recorded `Sample validation report did not contain 3 finite measured latency samples.`.
  - Multiple reports: exit 1; `SampleReportValid=false`, `LatencyReportValid=false`, `OrtProfilePlacementPassed=false`, schema version 0, measured runs 0, `SampleValidationReportError = Sample wrote multiple validation reports: WebGpuExecutionProvider-validation.json, ZExtra-validation.json.`; failures in order: `ORT event-trace node placement check did not pass.`, `Sample wrote multiple validation reports: WebGpuExecutionProvider-validation.json, ZExtra-validation.json.`, `Sample validation report did not contain 3 finite measured latency samples.`. (O-27 later reduced this to one root-cause failure.)
  - Wrong report field (`imageSha256`): exit 1; `SampleReportValid=false`, `LatencyReportValid=true`, `OrtProfilePlacementPassed=true`, schema version 1, measured runs 3, `SampleValidationReportError = Validation report check failed: imageSha256 mismatch.`; one failure recorded: `Sample validation report check failed: imageSha256 mismatch.`.
  - Temporary files were removed in `finally`.
- **Reproduced:** Once elevated on 2026-12-16 after the stub and shared report check changes.
- **Cause confidence:** not applicable (validation failure-path behavior).
- **Status:** historical elevated regression check for sample placement and wrapper report/result logic. Its tracerpt stub did not enforce `-l`, so it does not validate ETL input syntax; the corrected stub needs an elevated rerun.
- **Acted on in:** `samples/ResNetWalkthrough/Test-ResNetValidationFailurePaths.ps1`, sample `README.md` and `runtime-validation.md`.

### O-27. Single root-cause failure for missing, unreadable or multiple sample reports

- **Observed:** 2026-12-16, Freebuff (Buffy) session.
- **Setup:**
  - Same host and runtime as O-22 (Windows ML 2.6.93 / ORT 1.30.1, WebGPU EP 0.6.0.0), built Release sample, elevated Windows PowerShell running `Test-ResNetValidationFailurePaths.ps1` after `Invoke-ResNetProviderValidation.ps1` changed to report missing, multiple or unreadable sample reports as one root-cause failure.
  - `ResNetValidationReportChecks.ps1` now returns `ReportReadable`; the wrapper skips the ORT placement and latency report failure entries when the report is missing, multiple or unreadable (parse error or empty) and records only `SampleValidationReportError`. The failure-path stub gained `missing-report` (no report written), `unreadable-report` (zero-byte report) and `malformed-report` (invalid JSON) modes, and the `multiple-reports` case now expects one failure instead of three. A `missing-report-partial-fallback` case verifies that an independent ETW failure is still recorded alongside the report root cause.
- **Result:**
  - Script exited 0 with all ten checks passing: mixed CPU fallback, ETW wrapper control, `PARTIAL` CPU fallback, missing latency samples, missing report, unreadable report, malformed report, missing report with `PARTIAL` fallback, multiple reports and wrong report field.
  - Missing report: exit 1; `SampleReportValid=false`, `LatencyReportValid=false`, `OrtProfilePlacementPassed=false`, schema version 0, measured runs 0, `SampleValidationReportError = Sample wrote no validation report.`; one failure: `Sample wrote no validation report.`.
  - Unreadable (zero-byte) report: exit 1; `SampleReportValid=false`, `LatencyReportValid=false`, `OrtProfilePlacementPassed=false`, schema version 0, measured runs 0, `SampleValidationReportError = Validation report is empty.`; one failure: `Validation report is empty.`.
  - Malformed report: exit 1; `SampleReportValid=false`, `LatencyReportValid=false`, `OrtProfilePlacementPassed=false`, schema version 0, measured runs 0; `SampleValidationReportError` and the single failure start with `Could not parse validation report:` (Windows PowerShell 5.1 text: `Could not parse validation report: Invalid object passed in, ':' or '}' expected. (8): { this is not valid json`).
  - Missing report with `PARTIAL` fallback: exit 1; `WindowsMlEtw.Passed=false`, CPU fallback `PARTIAL - 2 of 12 nodes ran on CPU`, `SampleReportValid=false`, `LatencyReportValid=false`, `OrtProfilePlacementPassed=false`, schema version 0, measured runs 0, `SampleValidationReportError = Sample wrote no validation report.`; two failures in order: `Sample wrote no validation report.` and `Windows ML ETW placement check failed: ETW CPU Fallback is not NONE: PARTIAL - 2 of 12 nodes ran on CPU.`.
  - Multiple reports: exit 1; `SampleReportValid=false`, `LatencyReportValid=false`, `OrtProfilePlacementPassed=false`, schema version 0, measured runs 0, `SampleValidationReportError = Sample wrote multiple validation reports: WebGpuExecutionProvider-validation.json, ZExtra-validation.json.`; one failure: `Sample wrote multiple validation reports: WebGpuExecutionProvider-validation.json, ZExtra-validation.json.` (previously three failures in O-26).
  - Wrong report field (`imageSha256`): unchanged exit 1; `SampleReportValid=false`, `LatencyReportValid=true`, `OrtProfilePlacementPassed=true`, schema version 1, measured runs 3, one failure: `Sample validation report check failed: imageSha256 mismatch.`.
  - Control, `PARTIAL` fallback and missing-latency cases were unchanged; `Test-ResNetValidationMatrix.ps1` passed all checks and the PowerShell parser check passed for all five sample scripts.
  - Temporary files were removed in `finally`.
- **Reproduced:** Twice elevated on 2026-12-16 after the root-cause failure change: first with the missing, empty and multiple report cases, then after adding the malformed-report and missing-report-with-PARTIAL-fallback cases.
- **Cause confidence:** not applicable (validation failure-path behavior).
- **Status:** historical elevated regression check for single root-cause reporting of missing, unreadable and multiple sample reports. Its tracerpt stub did not enforce `-l`, so it does not validate ETL input syntax; the corrected stub needs an elevated rerun.
- **Acted on in:** `samples/ResNetWalkthrough/Invoke-ResNetProviderValidation.ps1`, `ResNetValidationReportChecks.ps1`, `Test-ResNetValidationFailurePaths.ps1`, sample `README.md` and `runtime-validation.md`.

### O-28. Windows ML validation review repairs

- **Observed:** 2026-12-16, Codex desktop review session.
- **Setup:**
  - Windows 11 build 26300, non-elevated PowerShell 7.7.0; .NET SDK 11.0.101. The matrix regression harness compiled its C# stub with .NET Framework `csc.exe` and ran matrix invocations in Windows PowerShell 5.1.
  - The Release sample was built with `dotnet build ResNetWalkthrough.csproj -c Release -m:1 --no-restore`.
- **Result:**
  - Release build passed with 0 warnings and 0 errors. PowerShell parser checks passed for all five sample scripts.
  - `Test-ResNetValidationMatrix.ps1` exited 0. The report matrix had 40 rows (1 Passed, 1 Unavailable, 38 Failed); the expected malformed array/root shapes were rejected, and the nonzero-exit diagnostic was recorded.
  - Separate checks passed for relative model/image/sample/output paths from the caller's PowerShell location, replayable literal quoting with `$`, `;`, `&` and embedded single quotes, locked model/image/sample preflight failures (exit 2 before output creation), pre-run/post-run EP package inventory fields, and direct rejection of numeric NaN and both infinities.
  - The provider wrapper now invokes `tracerpt.exe -l <etl>` and the failure-path stub requires `-l`; the elevated ETW failure-path harness was not run because this session was not elevated. O-22's historical ETW values remain unauditable from committed artifacts; O-23/O-26/O-27 document stub-backed downstream checks, not real WPR captures.
- **Reproduced:** Once non-elevated on 2026-12-16 with the current `Test-ResNetValidationMatrix.ps1`.
- **Cause confidence:** not applicable (validation harness and code-review repair).
- **Status:** current non-elevated matrix regression evidence; no real WPR/ETW trace or elevated wrapper run was performed.
- **Acted on in:** `samples/ResNetWalkthrough/Program.cs`, `Invoke-ResNetProviderValidation.ps1`, `Invoke-ResNetValidationMatrix.ps1`, `ResNetValidationReportChecks.ps1`, both ResNet test scripts, `canon/deployment-and-lifecycle.md`, sample `README.md`, sample `runtime-validation.md` and this observation log.

### O-29. CG EP spike on Windows ML 2.9.42-experimental

- **Observed:** 2026-12-17, Claude Code session.
- **Setup:** Windows 11 Pro 10.0.26300, NVIDIA GeForce RTX 5070, driver 621.47, standalone `samples/CgEpSpike` pinned to `Microsoft.Windows.AI.MachineLearning` `2.9.42-experimental` (Trackdub stays on 2.6.93). The package deployed `WinMLCGEp.dll`, `dxcgc.dll`, `cgc_ir.dll`, `cgc_ref.dll`, `DirectML.dll` and `D3D12/` beside the app; `RegisterExecutionProviderLibrary("WinMLCGExecutionProvider", ...)` exposed one GPU device. The host CPU was at 100% load from unrelated processes.
- **Result:**
  - whisper-tiny GenAI-builder `encoder.onnx`: session creation failed, also with `--opt none`. CGC could not lower the source graph's packed-QKV `com.microsoft:Attention`, and the EP claimed the node anyway, with no CPU fallback. Microsoft's validated standard-op Whisper exports were not tested.
  - opus-mt-en-es `encoder_model.onnx`: failed with dynamic dims ("input must have a static shape"); ran with `AddFreeDimensionOverrideByName`. Output maxAbs vs CPU ~2e-6, same as DirectML.
  - Session creation 42–58 s per process; EPContext dump (1 KB stub + 418 MB `.mlir`) reloaded in 19 s with identical output. Steady-state latency overlapped DirectML under host load, and DirectML had the lower min latency in most rounds (see sample README).
- **Reproduced:** Compile cost and EPContext reload, 4 and 1 times respectively; latencies are not reliable on this host.
- **Cause confidence:** high for op/shape failures (compiler messages); latency inconclusive.
- **Status:** experimental evaluation only; not adopted.
- **Acted on in:** `samples/CgEpSpike/README.md`.

### O-30. Aion Instruct int4 spike on ORT GenAI 0.20.0 (CPU + CUDA)

- **Observed:** 2026-12-17, Vibe Desktop session.
- **Setup:** Windows 11 10.0.26300, NVIDIA GeForce RTX 5070 driver 621.47, Ryzen 7 5700X3D; standalone `samples/AionInstructSpike` pinned to GenAI 0.20.0 / ORT 1.32.0 (Trackdub's pins), model `warlockzero/Aion-1.0-Instruct-2.3B-int4` (community MatMulNBits block-32 int4 of `microsoft/Aion-1.0-Instruct-2.3B`, ~1.29 GB weights, MIT). Host under variable load: identical model loads ranged 5.5–27 s.
- **Result:**
  - The int4 export runs on both the CPU and CUDA EPs with byte-identical greedy outputs (5 probe cases + 2 run prompts). No op-support failure or CPU fallback on either EP.
  - Warm long-form (~230 new tokens): decode 13.9 t/s CPU vs 82.3 t/s CUDA; TTFT 561 ms vs 21 ms. First CUDA round in a fresh process had a 34 s TTFT (context + kernel JIT), absorbed by one warmup round.
  - Process peak working set after load: 2450 MiB CPU, 757 MiB CUDA (VRAM not in working set).
  - Probe quality: strong condensation instruction-following; one faithfulness miss (dropped a name under an explicit keep-names instruction); Spanish condensation passed; one unwanted addition (quotation marks).
  - GenAI 0.20.0 API behaviors: prefill completes eagerly inside `Generator.AppendTokenSequences` (the first `GenerateNextToken` returns in ~0 ms, so TTFT timing must start before the append); the managed assembly stamps `0.0.0.0` in every version field (package version only recoverable from `.deps.json`).
- **Reproduced:** CPU/CUDA output identity across all probe cases; latency as ranges over 3–5 rounds per configuration on a loaded host.
- **Cause confidence:** high for the API behaviors and output identity (direct measurement); latency figures are ranges, not rankings.
- **Status:** experimental evaluation only; not adopted. Community quantization — bundling would need a Trackdub-verified export with manifest hashes.
- **Acted on in:** `samples/AionInstructSpike/README.md`.
- **Correction (2026-12-17, see O-32):** the model benchmarked here is byte-identical to Microsoft's official export `microsoft/Aion-1.0-Instruct-2.3B-ONNX-WebGPU`, not a community quantization as this entry originally stated. The "community quantization" status line above is superseded.

### O-31. GenAI native pair conflict in Trackdub.Benchmarks.Micro (CPU flavor wins)

- **Observed:** 2026-12-17, Vibe Desktop session.
- **Setup:** `src/Trackdub.Benchmarks.Micro` Release output on Windows 11, GenAI 0.20.0 / ORT 1.32.0. The project flows both `Microsoft.ML.OnnxRuntimeGenAI` and `.Cuda` transitively through `Trackdub.Inference.Onnx`.
- **Result:** NuGet deploys one same-named `onnxruntime.dll`/`onnxruntime-genai.dll` pair under `runtimes/win-x64/native` and the CPU flavor wins (sha256 348c3d29…/70b19213… vs the CUDA flavor's 482ef0ce…/f200f247…). `Config.AppendProvider("cuda")` then fails in `Model..ctor` with "CUDA execution provider is not enabled in this build". Swapping the CUDA-flavor pair (from a CUDA-only build) into the output directory makes the CUDA EP work; the CPU pair was restored afterwards. This is the same conflict class `GenAiNativeRuntimeSelection` handles in production.
- **Reproduced:** Once; hash comparison plus failed-then-successful CUDA runs.
- **Cause confidence:** high (direct hash and error-message evidence).
- **Status:** current; documented in `GenAiModelBenchmarks` and the Benchmarks.Micro README rather than fixed (micro benchmarks stay CPU-default; production path already has native pair selection).
- **Acted on in:** `src/Trackdub.Benchmarks.Micro/GenAiModelBenchmarks.cs`, `src/Trackdub.Benchmarks.Micro/README.md`.

### O-32. Aion side-by-side vs Phi-3.5-mini, official-export identity, DirectML package ceiling

- **Observed:** 2026-12-17, Vibe Desktop session.
- **Setup:** Same host as O-30 (RTX 5070 driver 621.47, Ryzen 7 5700X3D, GenAI 0.20.0 / ORT 1.32.0). Spike extended with `--prompt-format aion|phi|raw` and an append-only 10-case probe set; comparison model `microsoft/Phi-3.5-mini-instruct-onnx` gpu-int4-awq-block-128 (a bundled `phi-genai` model, 2.29 GB).
- **Result:**
  - Side-by-side probe (10 cases, CUDA): Aion followed "output only" and word caps on all 10 cases; Phi-3.5-mini broke constraints on four (meta-commentary "(9 palabras)", a double output with an "Output:" prefix, a 19-word answer to a 15-word cap, and dropping 2024/3 continents/the name under a keep-facts instruction). Latency a wash: Aion TTFT 21 ms / decode 72–82 t/s / load 1.1–2.2 s vs Phi-3.5 TTFT 44 ms / 76 t/s / load 3.7 s. Aion's own residual weaknesses: one word substitution under a no-additions instruction, added quotation marks once, one 2-word cap overrun.
  - Model identity: the O-30 benchmark model (from the warlockzero mirror) is byte-identical to Microsoft's official `microsoft/Aion-1.0-Instruct-2.3B-ONNX-WebGPU` revision 1677687f0a7ff7d635dbaf2d00e82f5fa5d42c7b (MIT): model.onnx.data sha256 685d5d02… and model.onnx sha256 3a3f5c67… match the official LFS oids; genai_config.json content-identical. Corrects O-30's "community quantization" framing.
  - DirectML ceiling: newest `Microsoft.ML.OnnxRuntime.DirectML` is 1.24.4 and newest `Microsoft.ML.OnnxRuntimeGenAI.DirectML` is 0.14.1 (NuGet flat-container, 2026-12-17); neither pairs with GenAI 0.20.0 (needs ORT 1.32.0). The DirectML-class route at Trackdub's pins is the WinML flavor (production `WindowsMlExecutionProviderBootstrapper`); a WinML-flavor DML spike run is scoped follow-up, not done here.
- **Reproduced:** Probe outputs deterministic across the earlier 5-case runs (identical outputs repeated); hash identity verified against HF LFS oids and a fresh download diff.
- **Cause confidence:** high for hash identity and package version lists (direct evidence); probe quality judgments are single-run qualitative reads, not a statistical eval.
- **Status:** current; side-by-side evidence supports Aion as the stronger condensation candidate vs the bundled Phi-3.5-mini, gated on a larger real-data eval. No manifest entry added (engine family unwired; readiness rule).
- **Acted on in:** `samples/AionInstructSpike/README.md`, `samples/AionInstructSpike/Program.cs`.

### O-33. WinML-flavor GenAI spike: Aion and Phi-3.5 on DirectML both fail

- **Observed:** 2026-12-17/18, Vibe Desktop session.
- **Setup:** Same host as O-30 (RTX 5070 driver 621.47 — DirectML runs on NVIDIA, so this exercises the DML code path; AMD/Intel hardware not tested). Spike extended with a third build flavor `-p:GenAiFlavor=WinML` (`Microsoft.ML.OnnxRuntimeGenAI.WinML` 0.20.0 + `Microsoft.Windows.AI.MachineLearning` 2.6.93 explicit pin, windows TFM net11.0-windows10.0.19041.0) plus `--ep dml` and repeatable `--ep-option name=value`. The WinML GenAI native carries no onnxruntime.dll; it uses Windows ML's (ORT 1.30.1). No EP-catalog registration was needed for the built-in DirectML EP.
- **Result:**
  - Aion official export on `--ep dml` with default settings: session creation fails — GenAI defaults DML graph capture ON (src/config.cpp) and "all compute graph nodes have not been partitioned to the DmlExecutionProvider".
  - Aion on `--ep dml --ep-option enable_graph_capture=0`: session creates and generates but output is garbage ("I'm ** The ** …") at ~1.2 decode tokens/s, load 23.8 s — wrong logits, a correctness failure.
  - Aion on `--ep cpu` via the same WinML flavor (ORT 1.30.1): clean output identical to the CPU/CUDA flavors on ORT 1.32.0 — isolates the failure to DML, not the ORT version or flavor.
  - Phi-3.5-mini gpu-int4 (CUDA-targeted AWQ) on `--ep dml --ep-option enable_graph_capture=0`: hard failure — GroupQueryAttention throws 80070057 "The parameter is incorrect" in the DML provider during prefill.
  - Standalone DirectML package ceiling (NuGet flat-container, 2026-12-17): Microsoft.ML.OnnxRuntime.DirectML max 1.24.4, Microsoft.ML.OnnxRuntimeGenAI.DirectML max 0.14.1 — neither pairs with GenAI 0.20.0 (ORT 1.32.0).
- **Reproduced:** Each outcome once; the CPU-on-WinML control run is the isolating comparison. Garbage output was deterministic in shape across the two measured rounds.
- **Cause confidence:** high for the failure modes (direct error messages and output inspection); root cause of the DML wrong-logits not investigated (candidate: MatMulNBits or another quantized op computing incorrectly on DML in ORT 1.30.1, possibly with partial CPU partitioning).
- **Status:** current. Conclusion: neither tested export is viable on DirectML as shipped; the AMD/Intel route needs a DML-targeted export and output validation, not just latency measurement. Supersedes O-32's "WinML-flavor DML run is scoped follow-up".
- **Acted on in:** `samples/AionInstructSpike/README.md`, `samples/AionInstructSpike/Program.cs`, `samples/AionInstructSpike/AionInstructSpike.csproj`.

### O-34. NvTensorRtRtx catalog EP registers but claims zero nodes for the Aion export (silent CPU fallback)

- **Observed:** 2026-12-18, Vibe Desktop session (catalog download approved by the user).
- **Setup:** Same host as O-30/O-33. Spike WinML flavor extended with `--ep nvtensorrtx`: canonical name "NvTensorRtRtx" (GenAiExecutionProviderNames), catalog EnsureReadyAsync (5-minute bound) + TryRegister before model load. The catalog listed exactly two EPs on this host: NvTensorRTRTXExecutionProvider [NotReady] and WebGpuExecutionProvider [NotReady]. EnsureReady succeeded (runtime acquired — system-level change on this machine) and TryRegister succeeded.
- **Result:** TRT-RTX cannot import the Aion official export: node 0 `GatherBlockQuantized -> "embedding"` fails "Plugin not found, are the plugin name, version, and namespace correct?"; GetCapability reports "No graph will run on TensorRT execution provider" (zero nodes claimed). The session silently falls back to CPU and completes with correct output at ~6.7 decode tokens/s, TTFT ~1.5 s, load 18.6 s, 2634 MiB peak WS — while the spike report records the requested `ep: nvtensorrtx`.
- **Reproduced:** Once; the correct-output CPU-fallback run is itself the evidence (output matches the CPU/CUDA runs byte-for-byte).
- **Cause confidence:** high for the import failure and zero-node capability (direct EP log messages); the exact TRT-RTX EP version acquired by the catalog was not recorded.
- **Status:** current. Finding: EP registration is not acceleration — requested-EP labels can sit on a full CPU fallback; adoption evidence for catalog EPs must verify placement (partitioning / ETW CPU fallback), not just latency. EP matrix for this export on this host: CPU and CUDA accelerate correctly; DML computes wrong logits (O-33); NvTensorRtRtx claims no nodes.
- **Acted on in:** `samples/AionInstructSpike/README.md`, `samples/AionInstructSpike/Program.cs`.

### O-35. TRT-RTX wiring diagnosis via GitHits/NVIDIA/Microsoft Learn connectors

- **Observed:** 2026-12-18, Vibe Desktop session.
- **Sources:** GitHits on `github:NVIDIA/TensorRT-RTX-EP-ABI@19b2293a` (EP source, README test matrix, docs/technical-notes.md) and `github:microsoft/onnxruntime-genai@5c226093` (src/config.cpp); Microsoft Learn connector (supported-execution-providers, Windows ML CLI, run-genai-onnx-models pages); NVIDIA CUDA docs connector (corpus has no TRT-RTX-EP-specific content — negative result recorded).
- **Result:**
  - Wiring was correct: GenAI config.cpp normalizes nvtensorrtrtx → "NvTensorRtRtx" (line 295-296); graph capture off by default for this EP (enable_cuda_graph=1 opts in); nv_multi_profile_enable option exists. Host meets Learn's requirements (RTX 30XX+, driver >= 32.0.15.5585 + CUDA 12.5; host has 621.47).
  - Version constraint from the EP README test matrix: EP 0.5 (= Trackdub manifest ABI v0.5.0) supports host ORT 1.25.0–1.30.0 only and TRT-RTX runtime 1.7.x. WinML flavor (ORT 1.30.1) qualifies; stock flavors at ORT 1.32.0 do not. MatMulNBits INT4 parser support needs TRT-RTX >= 1.7. Catalog-acquired EP version not recorded in the run log (gap).
  - Blocker is op coverage: GatherBlockQuantized has zero matches in the entire EP source repo — no TensorRT parser importer — hence "Plugin not found" on node 0 and zero nodes claimed (O-34). MatMulNBits INT4 is parser-supported in TRT-RTX >= 1.7, but the EP docs state "Limited model coverage. Validated bit-exact on selected fp16 models… Validate on your target models."
  - The EP's custom op domain ("trt": TRT_FP4DynamicQuantize, TRT_FP8QuantizeLinear…) is registered at factory creation and covers NVIDIA FP4/FP8 ops, not com.microsoft contrib ops.
  - Sanctioned EP-specific path per Microsoft Learn: Windows ML CLI `winml build -m <model> -d auto` produces EP-specific compiled artifacts; portable graphs and EP-specific artifacts have different deployment constraints.
- **Reproduced:** Not re-run; source/doc evidence only (Tier 2/1), correlated with the O-34 runtime error messages.
- **Cause confidence:** high for the op-coverage root cause (zero grep matches + parser error chain + EP's own limited-coverage statement); the catalog EP version remains unverified.
- **Status:** current. Wiring conclusion: TRT-RTX needs an EP-targeted artifact (fp16 validated class, or QDQ-lowered quant) built via the EP/CLI toolchain — the portable contrib-op int4 export cannot run on it. Version pinning gap: catalog route does not record the acquired EP version; Trackdub's manifest pins ABI v0.5.0 / TRT-RTX 1.7.1 for its own deployment route.
- **Acted on in:** `samples/AionInstructSpike/README.md`.

### O-36. Path forward executed: manifest-route TRT-RTX wiring proven, fp16 export still claims zero nodes

- **Observed:** 2026-12-18, Vibe Desktop session.
- **Setup:** winml-cli 0.5.0 in a uv Python 3.11 venv (Learn install guide); Trackdub manifest route: TensorRT-RTX-EP-ABI v0.5.0 cu13 zip downloaded and sha256-verified against runtime/trt-rtx-ep.manifest.json (41469e0b…); EP wired per NVIDIA's official integration guide (register_execution_provider_library "NvTensorRTRTXExecutionProvider", device enumeration, add_provider_for_devices with enable_cuda_graph=1 + nv_runtime_cache_path) in the venv's onnxruntime 1.30.1; test model onnx-community Aion fp16 export (4.6 GB, standard-op census: MatMul×197, Gather×4, If×28 attention subgraphs, 57 com.microsoft layer-norm contribs, no quant contrib ops).
- **Result:**
  - winml CLI EP inventory has no NvTensorRtRtx binding (WinMLCG/CPU/Dml only) — `analyze|compile --ep nvtensorrtrtx` fails "no supported local binding available on this system"; the CLI cannot target TRT-RTX as installed. `analyze --ep all` works via rule data and statically marks the int4 export's MatMulNBits×197 + GatherBlockQuantized×1 as Unknown for NvTensorRTRTX (corroborates O-34).
  - HF route blocked: Aion custom code imports `PreTrainedConfig` from transformers.configuration_utils; the alias is absent from the CLI-pinned transformers 4.57.6 (only `PretrainedConfig` exists) — transformers-version incompatibility in Microsoft's custom code.
  - Manifest wiring mechanically proven: EP registers, enumerates 1 device, sessions create on ORT 1.30.1.
  - fp16 export on the manifest-wired EP: zero nodes claimed again — 57× "Cannot load unknown initializer named 'cos_cache_local'/'cos_cache_global'" during OrtGraphToProto (the EP cannot serialize the attention If-subgraphs whose RoPE caches are external-data initializers) → "No graph will run on TensorRT execution provider" → silent CPU fallback. Proven by bit-identical logits vs CPU EP (max abs diff 0.000000, top-5 identical); TRT-labeled forwards 0.6–0.8 s vs CPU 0.9–1.1 s.
- **Reproduced:** fp16 test run twice (second run fixed a script bug in the CPU provider call); zero-node message and bit-identical logits in both.
- **Cause confidence:** high (direct EP log messages + bit-identical logits proof); root cause of the DML wrong-logits (O-33) remains uninvestigated.
- **Status:** current. Conclusion: both export classes fail TRT-RTX graph ingestion for distinct structural reasons (int4: GatherBlockQuantized has no parser importer; fp16: If-subgraphs with external-data RoPE initializers are not serializable). TRT-RTX for this model family needs an export shaped like NVIDIA's validated samples; the remaining winml-build HF torch-export route is blocked by the transformers incompatibility and would need a compatible pin plus graph-shape re-validation.
- **Acted on in:** `samples/AionInstructSpike/README.md`; test script `trtrtx_fptest.py` and logs under `AppData/Local/Trackdub/aion-bdn/` (not committed).

### O-37. WinMLCG (experimental CG EP) ruled out for the Aion/GenAI text stage

- **Observed:** 2026-12-18, Vibe Desktop session.
- **Setup:** winml-cli 0.5.0 venv (ships WinMLCGEp.dll 0.4.0 via windowsml 2.9.36a0); GitHits grep of microsoft/onnxruntime-genai for "WinMLCG"; `winml analyze --ep winmlcg` on the fp16 export; `winml build --backend cgc --no-quant --cgc-options freeze-dims=...` on the fp16 export.
- **Result:** (1) Zero "WinMLCG" matches in the entire onnxruntime-genai source — GenAI has no provider-name mapping for CG, so the GenAI loop cannot select it. (2) `winml analyze --ep winmlcg`: "Op check skipped — no rule data, no patterns" (exit 1, inconclusive). (3) `winml build --backend cgc` on the fp16 export fails in the Optimize stage at model load: "No Op registered for SimplifiedLayerNormalization with domain_version of 21" — the CLI's build-path ORT cannot load the export's 57 com.microsoft layer-norm contrib nodes. (4) Prior O-29 evidence: CG EP failed on a GenAI-builder whisper export (contrib Attention, no CPU fallback), ran opus-mt encoder only with static dims, 42–58 s compile, no win over DML; Microsoft documents CG as experimental, not for production/Store apps.
- **Reproduced:** Each check once; build failure is deterministic at load.
- **Cause confidence:** high (direct tool outputs and source grep).
- **Status:** current. EP matrix for this model family is complete: CUDA only viable GPU path; DML wrong logits (O-33); NvTensorRtRtx zero nodes (O-34, O-36); WinMLCG GenAI-incompatible and unloadable (this entry).
- **Acted on in:** `samples/AionInstructSpike/README.md`.

### O-38. WinMLCG raw-ORT retest: registration plumbing works, EP claims zero nodes (silent CPU fallback)

- **Observed:** 2026-12-18, Vibe Desktop session.
- **Setup:** scratch raw-ORT console app at `D:/Dev/Trackdub_Workspace/aion-cg-rawtest` (not committed; NUGET_PACKAGES redirected to D:). Package `Microsoft.Windows.AI.MachineLearning` 2.9.42-experimental on `net11.0-windows10.0.26100.0` / win-x64. Model: onnx-community Aion fp16 export (`model_fp16.onnx` + external data). A pasted how-to claimed the CG blocker was only NuGet plumbing plus a `RegisterExecutionProviderLibrary` block; tested decisively.
- **Result:**
  - Plumbing verified: package deploys `WinMLCGEp.dll`, native `onnxruntime.dll` 1.30.1, managed `Microsoft.ML.OnnxRuntime.dll`, `D3D12\D3D12Core.dll` beside the app; registration succeeds; `GetEpDevices()` enumerates `WinMLCGExecutionProvider` on the NVIDIA GPU (`backend=winmlcg, version=0.4.0`); the fp16 export loads in ~0.5 s (O-37's `winml build` load failure was CLI-specific, not model incompatibility).
  - The pasted C# sample does not compile against the real bundled API (`Vendor`→`EpVendor`, `Gpu`→`GPU`, `Metadata`→`EpMetadata`, `MemoryInfo`→`GetMemoryInfo(type)`); neither cited Learn page contains C# (C++ sample only) — the paste's flow is real, its code is not genuine Microsoft sample code.
  - Placement proof via ORT profiling JSON (per-node `args.provider`): CG session ran **100% of nodes on CPUExecutionProvider, zero on WinMLCGExecutionProvider**, in both `ORT_DISABLE_ALL` (1014/1014 CPU; 4477 ms vs 432 ms optimized-CPU baseline) and `ORT_ENABLE_ALL` (786/786 CPU; 837 ms vs 422 ms; logits bit-identical, maxAbsDiff=0). The earlier maxAbsDiff=0.028 "divergence" was optimized-vs-unoptimized CPU graph noise, not GPU compute.
- **Reproduced:** two full runs (both optimization configurations), each with CPU baseline + CG session in one process; profile JSONs retained under `D:/Dev/Trackdub_Workspace/aion-cg-rawtest/`.
- **Cause confidence:** high for the zero-claim verdict (direct per-node provider attribution, two configurations, bit-identical logits in the like-for-like configuration). Root cause of the zero claim not isolated (suspected same structural causes as O-36: com.microsoft layer-norm contribs + If-subgraphs with external-data RoPE initializers); not investigated further because the adoption verdict does not depend on it.
- **Status:** current. WinMLCG ruled out on every axis: GenAI-incompatible (O-37), CLI-unloadable (O-37), zero nodes claimed via raw ORT (this entry), experimental/non-production per Microsoft Learn. Cross-cutting rule reinforced for the third time (O-34 TRT-RTX, O-36 TRT-RTX fp16, O-38 CG): **EP registration and even successful session creation/run are not acceleration — adoption evidence must verify node placement via profiling/partitioning.**
- **Acted on in:** `samples/AionInstructSpike/README.md` (WinMLCG raw-ORT retest section).

### O-39. Pasted TRT-RTX how-to rebutted; Olive re-export documented as future option (user decision)

- **Observed:** 2026-12-18, Vibe Desktop session.
- **Setup:** user pasted a how-to claiming Aion-1.0-Instruct-2.3B runs through TRT-RTX via "ORT GenAI + TRT-RTX EP" or "Windows ML automatic routing on GeForce", recommending re-export from base weights via Microsoft Olive / genai model builder (INT4 WoQ or FP16) and CUDA-EP partitioning of unsupported nodes.
- **Result:** every executable claim maps to already-executed evidence — O-34 (int4 zero nodes, no GatherBlockQuantized importer), O-35 (GenAI wiring correct; failure is op coverage; the EP’s host-ORT range, as cited in O-35), O-36 (fp16 zero nodes on manifest-pinned EP; If-subgraph/external-data RoPE initializer serialization failure; bit-identical-logits CPU fallback proof; winml CLI has no NvTensorRtRtx binding; HF route blocked by an incompatibility between the CLI-pinned transformers and Microsoft's custom code, see O-36). "Automatic Windows ML routing" contradicts Learn docs (catalog download + explicit registration). Measured fallback is full CPU, not CUDA partitioning. The paste's architecture description (21 sliding-window + 7 full-attention layers, YaRN) suggests the zero-node cause may be architectural. That is a hypothesis: only one fp16 export was tested, so another exporter’s graph is unverified. Second pasted how-to this session whose claims did not survive verification (first: O-38 WinMLCG hallucinated C#) — treat pasted how-tos as leads to verify, not instructions.
- **Reproduced:** not re-run; rebuttal is a claim-to-evidence mapping against O-34 and O-36 (runtime tests at the time) and O-35 (source and documentation review, not a runtime test).
- **Cause confidence:** high for the claim-to-evidence rebuttal; suspected for the architectural-cause hypothesis (only one fp16 export tested).
- **Status:** current. User decision (2026-12-18): do not pursue the Olive re-export now; documented as the future re-test option in the spike README ("TRT-RTX future option" section) with the placement-verification rule as the re-test entry criterion.
- **Acted on in:** `samples/AionInstructSpike/README.md`.
