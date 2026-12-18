# Local benchmark evidence

The benchmark backend stores versioned, path-free JSON reports under the local Trackdub user data directory and indexes them in the user benchmark database. Ordinary project stage runs create **observations**. Explicit controlled fixture runs create **benchmarks**. Only compatible completed benchmarks belong in performance comparisons. A skip, failed stage, partial pipeline, unavailable measurement, or unapproved provider fallback remains visible as raw evidence and is excluded from aggregates.

Run the developer host from a new process for each fresh-process sample:

```powershell
dotnet run --project src/Trackdub.Benchmarks.DevHost -c Release -f net10.0-windows10.0.19041.0 -- controlled <fixture> --output <local-run-directory> --sha256 <fixture-sha256> --stage asr --provider Cpu --mode fresh-process
```

`--reuse-engine-cache` distinguishes a new process with a compatible existing engine cache from the default new isolated engine cache. `--mode warm-host` times a rerun after warmup in one host. `--mode artifact-resume` primes artifacts, then times a resume attempt. A resume can legitimately skip with `EXISTING_ARTIFACTS_VALID`; that is not a speed sample. `--stage` may be omitted to attempt the full dubbing pipeline. Stage values come from `DubbingPipelineStages.ExtendedStageOrder`, such as `asr` and `audio-preparation`.

Reports record UTC endpoints and monotonic durations, stage status and reason, persisted actual model/provider, fixture hash, runtime versions, process memory, and available phase spans. Null means unavailable. First transcript and audio timings require a usable transcript or playable take, respectively. Reports contain no transcript, media, or absolute source path. Project histories remain intact; only automatic observation history is bounded to 90 days or 5,000 records.

Memory is typed, not a string-keyed map. `ProcessMemory` holds the run-level envelope: the start/end working-set samples, the continuously-sampled peak, the whole-run managed allocation total, and the GC collection deltas. `StageGarbageCollection` holds the per-stage GC deltas; per-stage working-set peaks and managed allocation already live on the typed `ResourceTelemetry` checks and `ResourceDistribution`. Schema v2 replaced schema v1's `memoryBytes` map. Reports written by older builds retain the original map, expose recognized values through the typed fields, and preserve all legacy measurements on save. Both schema versions are accepted; a v1 report keeps its version.

Resource telemetry distinguishes two GPU readings that are not interchangeable. `availableVramMb` is adapter-wide free headroom from DXGI `QueryVideoMemoryInfo`, so it moves with every other process on the same GPU and detects memory pressure rather than attributing bytes. `gpuBytes` is this process's own dedicated GPU memory, read on Windows from the per-process `GPU Process Memory` performance counter set; it is process-isolated, but includes every concurrent consumer in this process, rather than isolating a stage's cost. Either reading is null when the platform or driver cannot report it, and `--max-gpu-bytes` bounds `gpuBytes` as an inclusive maximum over the stage's start and end readings and its interval-sampled peak, so a transient spike that drains before the end reading still fails the bound. Sampling runs on a finite cadence, so excursions shorter than the interval can still be missed. A `--min-available-vram-mb` floor above the sampled adapter's local-segment video memory (dedicated VRAM on a discrete GPU; dedicated plus shared on an integrated GPU, whose local segment spans shared system memory) can never be met by any run, so it is rejected during host setup — before any iteration is measured — instead of being accepted and reported afterwards; a host whose capacity cannot be enumerated skips that check rather than guessing. The process reading is also wired into the shared ONNX session pool: on Windows the host registers it with the pool, which uses the deciding GPU's attributed footprint or, when attribution is unavailable, the full process total as an upper bound, so GPU memory the pool never reserved still consumes the same per-device budget. Set `TRACKDUB_SESSION_PROCESS_GPU_ADMISSION=0` to opt out; see [session-pool memory admission](../reference/session-pool-memory-admission.md).

`controlled` and `controlled-matrix` print a host-capacity banner before the first iteration: the detected devices with the memory each reports, the video memory detected across the GPU adapters, and the effective capacity the pre-flight compares a `--min-available-vram-mb` floor against, followed by that floor's feasibility. The banner derives the effective capacity the same way as the pre-flight, but it enumerates through its own factory instance while the pre-flight uses the host's container, so the two observe the host independently; either way it is diagnostic only — a host it cannot enumerate leaves the capacity unknown and never changes the run's outcome. The `controlled` resource options also grew `--max-gpu-bytes` (see `ResourceTelemetryOptionsParser.Usage`).

## Stage-focused matrix

Use the matrix command when the goal is a comparable timing row for each
pipeline stage rather than a single full-pipeline result:

```powershell
dotnet run --project src/Trackdub.Benchmarks.DevHost -c Release -f net10.0-windows10.0.19041.0 -- controlled-matrix <fixture> --output <matrix-directory> --stages vad,diarization,asr,translation,tts,export
```

With no `--stages`, `controlled-matrix` runs the canonical extended stage
catalog. Use `--model stage=alias` for stage-specific model pins, for example
`--model asr=whisper-small,tts=kokoro`. The matrix runs each stage through the
existing controlled benchmark path, including prerequisites, and writes one
matrix report containing the individual `BenchmarkEvidenceReport` objects.
It is intentionally separate from BenchmarkDotNet microbenchmarks; the matrix
measures real stage execution and evidence semantics, while BDN measures
small operations and allocations.

Working-set limits use an interval sampler at a 25 ms cadence, starting at the
stage boundary and stopping at its terminal event. The reported peak is the
maximum observed sample plus the two endpoint samples; short spikes between
polls may be missed. A sampler failure is explicit `Unavailable` evidence
unless a known endpoint already breaches the configured limit. When host
contention stretches the longest tick gap past 4x cadence, the evidence carries
an advisory dilation warning instead of failing: on the passing
`workingSetBytes` check reason, on the run-level `workingSetPeakSampling`
configuration, and on each separation-eval result
(`peak_working_set_sampling_warning`). The benchmark
report also records a run-level sampled peak across setup, pipeline, and
teardown. This samples the benchmark process only, including concurrent work
and excluding child processes.

CI runs a deterministic, three-iteration mock controlled-matrix CPU budget
gate via `scripts/ci/check_controlled_matrix_cpu_budget.py`. It enforces the
normalized CPU limit of 95% per measured stage sample and verifies the typed
report contains all expected iterations; it does not require models, GPUs, or
machine-local fixtures.

A mock provider matrix (`matrix <fixture> --output <dir> --mock --providers cpu,directml,tensorrt`)
simulates a fixed per-provider latency rather than measuring one: each canonical
stage waits a base delay scaled by the provider's multiplier — 1.0 for CPU, 0.6 for
OpenVINO, 0.5 for DirectML, 0.25 for TensorRT — so the comparison a mock run
demonstrates is a 2x DirectML and 4x TensorRT speedup over the CPU baseline. The
measured ratios the report computes are not that contract: a mock run's own fixed
cost (host setup, telemetry sampling, the simulated allocations) is of the same
order as the simulated gap, so a provider's measured percentile can even invert the
order the simulation intended. A non-dry mock run is therefore the deterministic
mode: each comparison row in `execution-provider-matrix.json` also carries
`SimulatedLatencyBudgetMilliseconds`, the total simulated stage latency that
provider was configured to wait (1000 ms for CPU, 500 for DirectML, 250 for
TensorRT), and the markdown export lists the same budgets beneath the table.
Dividing the baseline row's budget by another row's gives the speedup the
simulation demonstrates, and a measured percentile cannot fall below its own
budget, so the contract is assertable from the report itself. A dry run waits no
simulated delay and a real run simulates nothing, so neither reports a budget, and
the field is omitted from JSON when absent so real reports keep their shape.
Latency-to-ratio arithmetic remains covered by the pure comparison tests; real
runs measure real execution, and their ratios are exactly what the report states.

## Baseline fixture set, 2026-09-23

The fixtures are machine-local and are not checked into the repository. Their local manifest is `%LOCALAPPDATA%\Trackdub\benchmark-fixtures\baseline-v1\manifest.json`. This table identifies contents without publishing media paths.

| Fixture | Duration | SHA-256 |
|---|---:|---|
| Short | 8 s | `c4640c3f8062b4d928eeef25c52f845f4867c10f26aeb4f5d5ce6be1c295bd85` |
| Multi-speaker | 24.5 s | `35f66fc263e5d907f981f6062d7cfe4bfa23faf468a66062a0a07bcc4fa68513` |
| Long-form | 933.8 s | `eef434a89dfdd017e465a9af35289db22a11873124956ce14300ef98bd1fe898` |
| Silence | 12 s | `e7df589267ecde30673ffcdf9da443f56ea1e698b2d6c71ac637d31d501ec5eb` |

Each run's full JSON is retained in `%LOCALAPPDATA%\Trackdub\benchmark-reports\<run-id>.json`. These initial raw samples did not capture the producing Git revision or build identity. Keep them as historical observations; do not use them as a versioned baseline or in like-for-like comparisons, comparison medians, or release budgets:

| Fixture / run | Mode / stage | Outcome | Timed pipeline |
|---|---|---|---:|
| Short `40aaa1e374c2465f8bcde775ba08e323` | Fresh process, compatible cache / ASR | Completed, requested and actual CPU, `qwen3-asr-0.6b` | 15,510 ms |
| Silence `93114ca2f2ab4ec8866f45e1f4ab96f8` | Fresh process, isolated engine cache / audio preparation | Completed | 18,088 ms |
| Multi-speaker `e14ecc07377e43a7a7ce5fc4c0f29dec` | Fresh process, isolated engine cache / audio preparation | Completed | 15,564 ms |
| Long-form `06600a21eac14be787fb459a9ecc4e64` | Fresh process, isolated engine cache / audio preparation | Completed | 164,224 ms |
| Short `033e3082f4544fc7911feac78de9851c` | Warm host / audio preparation | Completed | 3,165 ms |
| Short `36b343baec5d4f86a1bce26c7c354520` | Artifact resume / audio preparation | Skipped: `EXISTING_ARTIFACTS_VALID` | 482 ms, excluded |

The focused ASR sample spent 329,650 ms preparing prerequisite stages; that time is separate from its 15,510 ms ASR pipeline span. A prior full-pipeline attempt (`91b3193af93a49c9ae0310ebc700fa66`) reached translation failure, then skipped TTS and export. Its provider labels came from a UI display projection and were invalidated; it is excluded from comparisons. A corrected full-pipeline attempt is being recorded separately.

These runs used .NET 10.0.12, Windows 10.0.26200 x64, ONNX Runtime 1.30.0.0, and a host reporting 63 GB available memory. A separate local CIM query identified an AMD Ryzen 7 5700X3D CPU, NVIDIA GeForce RTX 5070 GPU, and 68,613,902,336 bytes physical RAM. Automatic CPU/GPU model-name discovery in the reports returned `Unknown` on this Windows installation. The reports do not claim cleared OS/driver caches or measured GPU memory. More repetitions on each compatible fixture, model, provider, and cache mode are needed before prioritizing findings in `Fusion_Performance_Audit.md`.

## Revision-pinned replacement samples, 2026-09-28

The producing checkout was clean at `4eea0cc954f745ada80cac2be9e8992f93851883`. The `Trackdub.Benchmarks.DevHost` Release build for `net10.0-windows10.0.19041.0` passed with zero warnings and errors. Every command below used `dotnet run --no-build` from that build; the host DLL SHA-256 was `F054C1A51B37C9F5C7EA2218CC4D66EE037708DD6404C02C2571B626F1113902`. All four input hashes matched the fixture manifest above before the runs. The raw reports are retained under `%LOCALAPPDATA%\Trackdub\benchmark-reports\<run-id>.json`.

The command form was `dotnet run --project src/Trackdub.Benchmarks.DevHost -c Release -f net10.0-windows10.0.19041.0 --no-build -- controlled <fixture> --output <local-output-directory> --stage <stage> --mode <mode> --sha256 <fixture-hash>`. The ASR invocation also supplied `--provider Cpu --reuse-engine-cache --source-language en`; no `--reuse-engine-cache` flag was supplied for the isolated-cache runs. Each row was launched as a separate process.

| Fixture / run id | Mode / stage | Outcome | Timed pipeline |
|---|---|---|---:|
| Short `872e838f131844d1a8c612a7c761a31c` | Fresh process, compatible cache / ASR | Completed; actual `qwen3-asr-0.6b` on CPU | 60,417 ms |
| Silence `4b65ad4c1658474c90c6128907f7355a` | Fresh process, isolated engine cache / audio preparation | Completed | 7,947 ms |
| Multi-speaker `d250be27e8e1429ca77199048ace0866` | Fresh process, isolated engine cache / audio preparation | Completed | 6,974 ms |
| Long-form `fd9b830caf3546aab9496c4a518a0f54` | Fresh process, isolated engine cache / audio preparation | Completed | 100,791 ms |
| Short `38bdf0786ae94d53aedfc2d0996e5bd1` | Warm host / audio preparation | Completed | 2,459 ms |
| Short `9c32c7f661a04b689d2683dac3b31cfe` | Artifact resume / audio preparation | Skipped: `EXISTING_ARTIFACTS_VALID`; excluded from throughput comparisons | 389 ms |

The ASR sample spent 30,251 ms preparing prerequisites before its timed pipeline. The reports recorded .NET 10.0.12, Windows 10.0.26200 x64, and ONNX Runtime 1.30.0.0. These are source-revision-pinned initial observations, not comparison medians or evidence of improvement over the unversioned September 23 samples. The retained reports do not record per-run model-manifest IDs or `WindowsMlExecutionDevicePolicy`, so this set does not satisfy the full per-run provenance requirement in the profiling report. OS/driver caches were not cleared, and single runs do not establish a stable baseline. Capture the source revision, clean/dirty checkout state, build artifact hash, fixture hashes, model-manifest IDs, EP policy, command options, and run IDs with future measurements.

## Qwen3-TTS on local RTX 5070, 2026-12-10

**Scope:** Qwen3-TTS 0.6B CustomVoice on CUDA. The test revision was `a7126aa9b47ddbe67618901ac00316152dfae7e8` (`origin/main`), containing #728 (concurrent session creation), #732 (lazy lookup tables and projected-table disk cache), and #733 (retained device KV). The same-host baseline `8d2ab3e89a9d3d8fca69253dcf26538f518a840d` has the earlier projection vectorization and phase timing but none of those three changes. Historical L4 / 1.7B results are not a like-for-like baseline. A 1.7B admission check and a separate end-to-end CLI run are also recorded below.

### Runner and provider evidence

- The controlled `tts` path never produced a TTS sample. The first attempt on the hash-verified **Short** fixture (report `27ee0d8238d64df88d4c13cda6eb8032`) failed at VAD because the local cache lacked the int8 VAD file named in the manifest. After adding that file, later attempts completed VAD, diarization and ASR but stopped at translation (the MADLAD smoke took about 180 s, then the stage failed), so TTS was **skipped**; report `4e58ae44176b49e5a847657d242d620a` is the retained example. No controlled report contains an actual TTS model or provider or contributes a TTS timing sample.
- The focused comparison used the existing routed `Trackdub.Benchmarks.DevHost tts-bench` runner: `--model qwen3-tts-0.6b-customvoice --provider cuda --warmup-runs 0 --repeat-runs 1`, with a local cache index and one English job (`qwen3:ryan`, default speed). Text: “This is a short test of speech synthesis on the graphics card.” The input JSONL SHA-256 was `106f9c6f421551a7a74d47b0599d164e210e1ac5381055b5b81760b55a6f8b2a`. All 33 model files matched the pinned `747ac4c3f6c6a317e83f6303148f28585a8bcadf` bundle hashes.
- Both Release builds used .NET 11.0 and the same ONNX Runtime GPU Linux 1.32.0 native library on WSL2, one fresh process per sample, alternating main and baseline. The default cross-publish selected the CPU ORT core despite including CUDA provider libraries; the experiment replaced that core in both local binaries with the matching GPU package binary (`36127776a276532a7b5c9470a603fdcf08afc7cd7db22b7d4622d52b815b751b`). The local Docker route reported `CUDA failure 35` at `cudaSetDevice`; the measured WSL route used CUDA 13.5 (`cudaSetDevice(0)` returned 0) and the RTX 5070 (12,227 MiB, Windows driver 621.47). WSL required selecting the driver's NVML library instead of the default loader that crashed; per-process VRAM was still unavailable. These are local setup workarounds, not shipping publish validation.
- A temporary diagnostic overlay on both builds captured phase totals and saved WAVs outside the timed synthesis interval. Main also logged the first reused KV step: prior keys and returned keys and values all reported `Cuda` memory. Completed rows reported CUDA as both requested and selected, and the synthesis result reported `cuda` and the expected model ID. ORT reported some CPU-assigned nodes; this is CUDA-backed model execution, not a claim that every graph node ran on GPU. No runtime source changes from the diagnostic overlay are included here.

### Timing and audio evidence

| Revision / sample | Synthesis wall (s) | Audio (s) | Embedding load (s) | Sum of Qwen session-create spans (s) | Peak working set (GiB) |
|---|---:|---:|---:|---:|---:|
| baseline 1 | 67.90 | 5.12 | 16.905 | 21.01 | 4.78 |
| baseline 2 | 68.24 | 6.96 | 17.153 | 22.77 | 4.51 |
| baseline 3 | 78.77 | 9.68 | 17.441 | 25.68 | 4.78 |
| main 1 | 45.51 | 4.48 | 0.341 | 58.31 | 1.92 |
| main 2 | 38.31 | 4.16 | 0.357 | 54.73 | 1.88 |
| main 3 | 41.19 | 4.40 | 0.350 | 63.86 | 1.92 |

Median fresh-process synthesis wall time dropped from 68.24 s to 41.19 s (39.6% lower; three samples per revision). The Qwen session-create totals on main exceed the entire timed call in every sample, directly establishing overlap. These totals are summed spans, not elapsed startup or evidence that each graph got faster. The working-set column is host RAM, not VRAM.

All six outputs decoded as 24 kHz mono PCM16 WAV with no clipped samples (baseline peaks −9.5 to −8.0 dBFS; main −6.4 to −3.6 dBFS). A separate offline Whisper tiny CPU transcription of the WAVs matched all three baseline files and two of three main files; main sample 1 transcribed “speech” as “speed” (one word substitution out of 36 reference words on main, versus zero on baseline). This is an intelligibility spot check, not a listening test; it does not distinguish a synthesis error from a recognizer error. The scorer ran on CPU; CPU TTS was not substituted for any GPU sample.

### End-to-end pipeline run

The controlled TTS path still stopped in prerequisite preparation: the MADLAD translation smoke took about 180 s and the translation stage then failed, so no controlled report contains a TTS run. A separate `trackdub dub` run is end-to-end evidence but is not a controlled benchmark: it used OPUS en→es translation instead of the default MADLAD path, and export failed. VAD, diarization, ASR, translation, separation and TTS completed; the project database recorded TTS as `Completed`, requested and selected `cuda`, with model `Qwen3-TTS-12Hz-0.6B-CustomVoice-ONNX`. TTS took 126.1 s for the 8 s fixture. Export refused the take because it extended 7.503 s past the source. The take is 24 kHz mono PCM16, 15.50 s, peak −3.2 dBFS, RMS −20.3 dBFS, with no clipped samples. The translated text is two sentences, so the overrun reflects the take length rather than a proven synthesis defect. An independent Qwen3-ASR 0.6B CPU transcription recovered both sentences, including “Atribución y compartir igual…” and “Las estrellas en cine, televisión…”, but rendered the final “DVD” as a letter sequence (“D D E D E D”). That is an intelligibility caveat; the scorer cannot tell whether synthesis or recognition caused it.

### Limits

The local 0.6B bundle exercises lazy lookup-table reads but has no code-predictor projection weights, so it cannot exercise the projected-table cache write or fresh-process cache hit. The 1.7B CustomVoice bundle (36 files, 13.82 GB) was downloaded and every file matched the pinned manifest hashes. A hard-pinned CUDA attempt still failed admission before creating a session: “Graphs held together by one synthesis need ~18002 MB across 4 graph(s) on accelerator device 0, which exceeds its admission budget of 9170 MB.” The RTX 5070 reports 12,227 MiB total, so raising the budget to physical capacity would not fit the set. There is no 1.7B GPU sample, and the projected-table cache write/hit remains unverified on GPU. The attempt is retained as `17b-gpu.jsonl` from `tts-bench --model qwen3-tts-1.7b-customvoice --provider cuda`. The focused comparison is for one sentence and preset voice; the end-to-end run uses the fixture two-sentence license speech. Neither is model-wide quality evidence, a decode-only speedup, or an isolated estimate of each change. OS/driver caches were not cleared; generated lengths can vary because the sampler is stochastic. No remote inference, cloud resources, or CPU TTS results were used.

Raw stage evidence JSON, per-process TTS JSONL, phase/diagnostic logs, WAVs, validation helper patches, and `benchmark-build-sha256.txt` are retained in the machine-local `Trackdub/qwen-rtx-20261210` artifact directory.

## Evidence schema v3, 2026-12-18

Schema v3 adds the optional typed `Quality` block (`BenchmarkQualityEvidence`) to `BenchmarkEvidenceReport`: the eval set id and SHA-256, aggregate WER/CER/chrF scores with optional baseline deltas, and per-fixture results. New reports default to schema v3; readers accept v1, v2, and v3, and saving a loaded older report preserves its version. `Sanitize` scrubs every quality string field (eval set id, fixture ids and hashes) before persisting, so no local paths leak into `benchmark-reports/*.json`.

## Quality eval set, 2026-12-18

`quality-eval` evaluates a JSON manifest of fixtures with reference transcripts/translations
and per-profile results (baseline/challenger). It computes WER/CER (ASR) and chrF (translation)
with pure C# metrics, writes JSONL results, and emits a schema-v3 `BenchmarkEvidenceReport`
carrying the typed `Quality` block: eval set id + manifest SHA-256, aggregate scores and
challenger-vs-baseline deltas, and per-fixture results with audio hashes when the media is
present. The checked-in starter set at `tests/Fixtures/quality-eval/` reuses the CC0
`cloud-poc` speech fixture and authored references; COMET/DNSMOS remain a deferred opt-in
dev-tooling lane.

## Controlled matrix quality scoring, 2026-12-18

`controlled-matrix` accepts `--quality-eval-set <manifest.json>`. Before the stage loop the
runner loads the manifest and its SHA-256; iteration fixtures are matched to manifest entries
by audio content hash. After every completed non-mock, non-dry-run ASR or translation stage
run, the runner opens the last iteration's project database
(`<stageOutput>/projects/<reportId>/run_<RunCount>/project.trackdub/trackdub.db`) and scores the current transcript
revision (WER/CER) or the current translation revision for the run's target language (chrF)
against the matched fixture references. Scores attach to the stage evidence as the typed
`BenchmarkQualityEvidence` block. Stages that are not quality-scorable (TTS, separation,
mock/dry-run) or whose outputs are unavailable (missing database, missing revision, missing
reference) leave `Quality` null — an absent score is reported as absent, never as zero.

The opt-in `.github/workflows/quality-eval.yml` dispatch runs the checked-in starter eval set
on ubuntu-latest behind the `TRACKDUB_QUALITY_EVAL` repository variable; it never runs on
pull requests and needs no model downloads (pure text metrics).
