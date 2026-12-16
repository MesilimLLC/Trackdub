# Trackdub Intel CPU and GPU Validation Plan

**Goal:** Prove where Trackdub's existing inference paths actually execute on Intel hardware, then tune the slowest verified stages without sacrificing output quality or portability.

**Scope:** Trackdub's C# pipeline, ONNX Runtime (ORT), Windows ML and LinML OpenVINO catalog paths, and the optional oneDNN CPU path. Quick Sync is a separate export experiment. No new serving stack, end-user runtime dependency, or provider-default change is proposed.

**Review baseline:** Drafted against `a7126aa9`; re-identify HEAD before executing because the checkout has since moved and the AMD-provider work has been committed. .NET SDK `11.0.100`. Windows inventory reported a Ryzen 7 5700X3D and GeForce RTX 5070. No Intel CPU, GPU, or NPU was identified. This is a plan, not a record of successful tests or Intel benchmark runs.

## Skill selection

The audit covered **40** skills from `intel/skills`. The project retains the **13** below in `.agents/skills`, with corresponding `.claude/skills` links and lockfile entries. `windows-ml` remains a separate project skill.

| Role | Skills | How to use them |
| --- | --- | --- |
| Use first | `ai-inference-deploy`, `xpu-discover`, `xpu-runtime-preflight` | Use the discovery portion of `ai-inference-deploy` for Windows inventory or use native Windows inventory. Use the two Linux-oriented skills on the Intel lab host for device, driver, permissions and runtime evidence. Do not follow their serving recommendations for Trackdub. |
| Core CPU optimization | `linux-perf`, `performance-patterns` | Sample the real Trackdub process on Intel Linux for hot functions, scaling and contention. Use the patterns as a checklist after profiling; for managed-code attribution, collect a .NET trace as needed. On Windows, use .NET tracing and ETW/WPA instead of `perf`. |
| Core GPU diagnosis, after a slow stage is identified | `xpu-profile-unitrace` | Start with ORT placement evidence and stage timings, then use unitrace on a compatible Intel host/runtime to examine OpenCL or Level Zero kernel time, transfer time and submission gaps. If capture cannot see the relevant process/API, mark the trace unavailable, not zero work. |
| Conditional lab setup or control | `xpu-system-setup`, `xpu-container-run`, `phoronix-test-suite` | Setup only after read-only preflight identifies a missing prerequisite and the lab owner approves changes. Container passthrough is optional lab tooling, not a shipping requirement. Phoronix can sanity-check a suspicious host, not measure Trackdub acceleration. |
| Independent lab controls | `openvino-gpu-run`, `torch-xpu-run`, `torch-xpu-bench`, `torch-xpu-profile` | Use standalone OpenVINO to check the driver/runtime independently, or PyTorch with the original checkpoint where available to investigate export, numerical differences, or slow operations. Neither verifies Trackdub's in-process EP or supplies its performance numbers. |

The other 27 are not installed in this project. They cover additional model servers and sizing, Python array tooling, CUDA ports, custom GPU kernels, MKL extensions, and oneTBB.

**Companion skill:** Use `windows-ml` for catalog readiness, explicit `OrtEpDevice` selection, and diagnostics. Use Trackdub source/tests for which selection path and knobs actually apply to its pinned runtime.

## Cloud lab options

No public AWS or Azure VM SKU was found that exposes an Intel Core Ultra integrated GPU or NPU. The published AWS accelerated-instance catalog is NVIDIA (plus AMD on G4ad), and Azure's GPU families are NVIDIA or AMD. That is a catalog finding, not proof that no private or preview offering exists.

| Option | What it can verify | Limits |
| --- | --- | --- |
| **Intel AI PC Cloud** | The closest match: Windows Core Ultra Series 2 (Lunar Lake, `BM-LNL`) and Series 3 (Panther Lake, `BM-PTL`) with the Intel iGPU. Use it for the placement, output and performance checks in sections 2–3. | Developer access is gated by registration (company or university email) and a specific machine is not guaranteed. Confirm the session exposes the iGPU before relying on it. |
| **AWS EC2 M8i** | Intel Xeon 6 CPU correctness and ORT CPU vs. oneDNN performance on Linux. | CPU only; no Intel GPU. A Xeon result does not predict Core Ultra CPU behavior. Instances are billable. |
| **Azure `Dsv7`** | Intel Xeon 6 6973PC CPU correctness and performance on Linux or Windows. | CPU only; no Intel GPU. Instances are billable. |

Request the Intel AI PC Cloud machine first. Use one Xeon VM in parallel only if server-class CPU numbers are useful. On any cloud host, confirm the actual device through the placement evidence in section 2; a VM size or provider name does not prove which accelerator executed the work.

## 1. Prepare and verify the harness on the current machine

- [ ] Start from an identified clean revision or isolated worktree; don't fold the existing AMD-provider changes into this experiment. Record commit, target framework, OS, driver, runtime/package versions, model aliases and hashes, fixture hash, explicit language pair and power settings. Use `global.json` and the live `.csproj` targets; some provider and benchmark docs still show `net10.0`.
- [ ] Run focused tests for OpenVINO configuration/catalog discovery, provider selection/fallback and `CpuExecutionAdmissionTests`. Exercise missing runtime, unavailable GPU, explicit CPU, partial CPU execution (if the model permits it) and incorrect adapter/device type. Add a small regression test only where an evidence gap is found. Run the project's build and relevant test commands for any actual code changes.
- [ ] Establish an ORT CPU baseline and one known-working NVIDIA regression run with the same fixture when the required models/runtime are present. `controlled-matrix --mock` is an optional evidence-schema test only. A real run on Ryzen, including oneDNN if its matching native package is available, can show correctness on this host, not Intel CPU speed.
- [ ] Check whether `BenchmarkEvidenceReport` identifies the actual device and execution placement. If it doesn't, extend the existing diagnostic/evidence path narrowly or capture correlated profiles as sidecars. Output should distinguish requested and selected EP, device type and ID, fallback reason, and actual node/subgraph placement when available. Mark unsupported metrics unavailable. No live GPU proof from a simulated run, and no claim of Intel GPU process memory from the existing NVIDIA-only Linux NVML reader. Account for shared memory on integrated graphics.

## 2. Prove execution on an Intel host before recording speed

- [ ] First target: a Windows Intel Core Ultra system with an enabled Intel iGPU, either local or an Intel AI PC Cloud session. This covers Intel CPU and iGPU in one booking and tests ambiguity if an NPU is exposed. Add native Linux on Intel hardware for the LinML path and `linux-perf`; add discrete Arc if discrete-GPU coverage is a release requirement. A result on one device/OS combination doesn't validate the others, and a Xeon cloud VM does not cover the iGPU.
- [ ] Verify a short, deterministic Trackdub inference invocation: **Windows** `OpenVinoCatalog` via Windows ML; **Linux** `OpenVino` via LinML. In this checkout both generic append helpers can prefer NPU before GPU and CPU. Require an explicit Intel GPU target or a diagnostic path that proves the actual device, plus real execution and correct output. If the benchmark cannot isolate the GPU, add an opt-in test/diagnostic seam rather than reporting the result as GPU or changing production ordering.
- [ ] Harden `LinuxOpenVinoSessionE2ETests`: the existing opt-in test returns when no model is configured and only asserts `SelectedProvider` after session creation. The hardware case must require a model, run it, check output and record which physical device executed the work. Cover the equivalent on Windows. Where ORT only exposes an OpenVINO subgraph, pair the ORT profile with adapter-attributed execution telemetry. An EP name, allocation, or inventory alone isn't sufficient. Record CPU partitions or fallback separately; if placement cannot be established, mark it unverified.
- [ ] On the **same Intel host**, run ORT `Cpu` and `Dnnl` with the version-matched native package, where available, plus OpenVINO explicitly on CPU only if supported by that catalog/device. Treat OpenVINO CPU-proxy as CPU. Keep DirectML on the same Intel GPU as an optional Windows comparator only for models it can run with verified placement. Run normal Auto/fallback as a separate compatibility case, not as a forced-placement score.

## 3. Measure, Profile, then optimize

- [ ] Use real `controlled-matrix` stage reports for supported combinations. Start with a short ASR fixture and one heavier stage flagged by existing data (e.g., separation); expand to representative ASR, separation, translation, TTS and an end-to-end run. Pin existing model aliases and variants. Unsupported routes are skips with reasons, not zero latency. Use BenchmarkDotNet only for isolated, confirmed hotspots.
- [ ] Separate cold session/model load from warmed runs. Compare matched inputs and models; repeat runs, alternate comparison order, record sample count and variability, and use enough samples for tail metrics. Capture stage wall time, audio real-time factor, startup, throughput at realistic concurrency, CPU/RSS and available GPU/shared-memory evidence. Check outputs per stage (e.g. transcript and timestamps, output type/shape, representative audio quality). Keep profiler runs separate from headline timings.
- [ ] **CPU:** Use `linux-perf` or Windows traces plus `performance-patterns`. Test the current default first, then sweep ORT intra-op threads and Trackdub's `TRACKDUB_CPU_INFERENCE_MAX_CONCURRENCY` at single-job and representative concurrent load. Investigate inter-op mode only if the graph profile suggests parallel branches; test affinity or spinning only if a trace shows a reason. If CPU contention is not the bottleneck, target the observed hot path (e.g. resampling, allocations or copies), not hardware branding.
- [ ] **GPU:** Profile the largest confirmed bottleneck. If execution is fragmented or transfer-bound, investigate CPU partitions, host/device copies and session reuse before considering kernels. If initialization dominates, measure cache/session reuse separately. If supported and compute-bound, A/B a precision or model-variant change only as a separate experiment with quality checks. Keep one independent change per comparison.
- [ ] **Optional export:** If end-to-end timing points to encoding, independently test a real `h264_qsv` encode on the Intel adapter against `libx264`, check output video and verify software fallback on failure. No inference claim follows from a Quick Sync result.

## Acceptance and handoff

- [ ] Store a results table per host/OS/driver/model/stage with distinct states: **routing tests passed**, **Intel placement verified**, **correct output**, and **performance measured**. Retain raw stage reports, profile/log artifacts and run configuration; document missing telemetry and fallbacks.
- [ ] Define the minimum meaningful improvement and allowed regressions per stage before tuning; adopt a default only after repeatable improvements beyond run variance, acceptable output quality, and no material CPU/NVIDIA or portability regression. Keep unsupported or untested Intel combinations explicitly unverified. Don't change defaults based on estimates or on this AMD/NVIDIA machine.

### Repository anchors

- `src/Trackdub.Inference.Onnx/WinMlCatalog/WinMlCatalogSessionOptionsExtensions.cs` and `src/Trackdub.Inference.Onnx/ExecutionProviders/LinMl/LinMlOpenVinoCatalog.cs`: device preference.
- `tests/Trackdub.Inference.Tests/LinuxOpenVinoSessionE2ETests.cs`: opt-in Linux session check to strengthen.
- `src/Trackdub.OnnxRuntime.Dnnl.Native/README.md` and `src/Trackdub.Inference.Onnx/Pool/CpuExecutionAdmission.cs`: native oneDNN package and CPU admission.
- `src/Trackdub.Benchmarks/README.md` and `docs/development/benchmark-evidence.md`: controlled benchmark and evidence boundaries.
- `src/Trackdub.Media/Process/FfmpegVideoEncoderSelector.cs`: Quick Sync export route.
