# AGENTS.md

Guidance for contributors and agents working on the Trackdub public core (`MesilimLLC/Trackdub`).

## Core Principles
1. Strict dependency direction: **Domain depends on nothing**. No inference leaking upward.
2. Conflict order: source code/tests > task instructions > documentation.
3. **Never fake readiness:** Provider registered != model downloaded != stage ran != stage succeeded.
4. Cross-platform is required. Portable .NET 11 APIs by default. Extended operations: `docs/operations/cloud-operations.md`.
5. Track requested work locally in plans/Git unless the user explicitly asks for an external issue tracker. Never mark Done without proof.

## Dependency Architecture
```
Application → Contracts, Domain, Licensing
Infrastructure → Application, Contracts, Domain
Media → Application, Analyzers, Contracts, Domain
Media.Playback → Application, Domain
Inference → Contracts, Domain
Inference.Apple → Inference, Contracts, Domain
Inference.Ggml → Inference, Contracts, Domain
Inference.Onnx → Inference, Inference.Ggml, Contracts, Domain
Inference.OpenVino → Inference, Contracts, Domain
AfxWorker → Contracts, Infrastructure
InferenceWorker → Inference.Onnx
Composition → AfxWorker, Application, Inference, Inference.Apple, Inference.Ggml, Inference.OpenVino, Inference.Onnx, InferenceWorker, Infrastructure, Licensing, Media, Media.Playback
Sdk → Application, Composition, Licensing
Cli → Sdk
Cloud → Contracts
Cloud.Aws → Cloud
Api → Cloud.Aws
CloudJobAdapter → Cloud.Aws
DubBench → Benchmarks, Domain, Inference, Inference.Onnx
DubBench.DevHost → DubBench, Infrastructure
Benchmarks → Application, Composition, Domain, Inference, Inference.Apple, Inference.OpenVino, Inference.Onnx, Infrastructure
Benchmarks.DevHost → Benchmarks
Benchmarks.Micro → Inference.Onnx
Tools → Application, Domain, Infrastructure, Media
Contracts → Domain
Licensing → (nothing)
Analyzers → (nothing)
OnnxRuntime.Dnnl.Native → (nothing)
Domain → (nothing)
```

## Commands
```bash
# Build & Test
dotnet build Trackdub.slnx -m:1
dotnet test Trackdub.slnx --max-parallel-test-modules 1

# Single test project or filter
dotnet test tests/Trackdub.<Area>.Tests --no-restore
dotnet test tests/Trackdub.Application.Tests --filter-method "*<TestName>*" --no-restore

# CI validation (Release, warnings as errors)
dotnet restore Trackdub.slnx -m:1
dotnet build Trackdub.slnx --configuration Release --no-restore -m:1 -warnaserror
dotnet test Trackdub.slnx --configuration Release --no-build --max-parallel-test-modules 1

# Headless CLI
dotnet run --project src/Trackdub.Cli -- --help
dotnet run --project src/Trackdub.Cli --framework net11.0 -- --help   # Windows (multi-targeted)
```

`dotnet test` runs on Microsoft.Testing.Platform (opted in via `global.json`), so MSBuild's
`-m:1` is rejected there — keep it on `restore` and `build` only. Use
`--max-parallel-test-modules 1` for local solution-wide runs, full release qualification, and multi-targeted test
projects, where each TFM is a separate test module that would otherwise run in parallel. Filter
with xUnit v3's `--filter-class` / `--filter-method` / `--filter-namespace`. VSTest's
`--filter "FullyQualifiedName~..."` also works, but cannot be combined with those.
Force in-process serial execution with
`-- --parallel none`. PR CI can run explicitly reviewed CPU-only modules in parallel; keep resource-sensitive modules serial. See `docs/development/ci-validation-tiers.md`.

## packages.lock.json conflicts
Don't hand-resolve merge conflicts in `packages.lock.json`. Take either side (`git checkout --ours -- <path-to-packages.lock.json>` or `git checkout --theirs -- <path-to-packages.lock.json>`), then regenerate:
```bash
dotnet restore Trackdub.slnx --force-evaluate -m:1

# Filter builds & benchmarks
dotnet build Trackdub.Inference.slnx -m:1
dotnet build Trackdub.Sdk.slnx -m:1
dotnet run --project src/Trackdub.Benchmarks.DevHost -f net11.0 -- --help
dotnet run --project src/Trackdub.Benchmarks.DevHost -f net11.0 -- controlled-matrix <fixture> --output <dir>
dotnet run --project src/Trackdub.Benchmarks.Micro -c Release -- --list flat
```

## Controlled Benchmarks & Resource Telemetry Policy
- Keep `src/Trackdub.Benchmarks` as the source of truth for controlled end-to-end pipeline evidence and `BenchmarkEvidenceReport`; do not replace or merge it with BDN artifacts.
- Use `controlled-matrix` for comparable per-stage runs; it executes the controlled pipeline path and preserves each stage's evidence separately.
- Pre-flight bounds checking (`ResourceBoundsPreflight`): `controlled` and `controlled-matrix` validate bounds against host adapter capacity before the first iteration and print a diagnostic `HostCapacityBanner`. A `--min-available-vram-mb` floor exceeding physical adapter capacity fails during host setup.
- Dual GPU metrics: `availableVramMb` measures adapter-wide headroom (DXGI QueryVideoMemoryInfo); `gpuBytes` measures process-isolated dedicated GPU memory (`WindowsProcessGpuMemoryReader` on Windows, `LinuxProcessGpuMemoryReader` over NVML on Linux). Bound process GPU memory using `--max-gpu-bytes <bytes>`. Platforms without a source, and Linux hosts without an NVIDIA driver, cleanly record `Unavailable`/`Skipped`.
- Mock provider matrix (`--mock`): simulates fixed per-provider stage latency (`SimulatedLatencyMultiplier`); tests must assert simulated multipliers and budgets (`SimulatedLatencyBudgetMilliseconds`), not measured ratios which include host setup and telemetry overhead.
- `src/Trackdub.Benchmarks.Micro` is the BenchmarkDotNet project for pure CPU, tensor, tokenizer, and opt-in real-model ONNX measurements.
- Run BDN in Release mode with deterministic inputs and `GlobalSetup`; keep model, tokenizer, file, and session initialization outside measured methods.
- Do not run BDN on pull-request CI. CPU runs are manually/nightly triggered; real-model ONNX and saved-commit comparisons are opt-in through `.github/workflows/benchmark-dotnet.yml`.
- Use `scripts/ci/run_benchmarkdotnet_baseline.py` for saved-commit comparisons; compare like-for-like benchmark names and keep threshold results separate from correctness tests.
- Benchmark evidence docs: `docs/development/benchmark-evidence.md`. BDN usage: `docs/benchmarks/benchmarkdotnet.md` and `src/Trackdub.Benchmarks.Micro/README.md`.
- Harness seams (see `src/Trackdub.Benchmarks/README.md`): create peak monitors only through `IWorkingSetPeakMonitorFactory`; parse shared `controlled`/`controlled-matrix` options only through `ControlledBenchmarkCliBinder`; swallow telemetry sampling failures only through a named `TelemetryExceptionFilters` predicate. Sampling dilation past 4x cadence warns (never fails); test it with scripted `ISamplingTicker` gaps, not wall-clock sleeps. Evidence memory is typed (`ProcessMemory` / `StageGarbageCollection`, schema v2) — never reintroduce a string-keyed memory map. Do not duplicate or widen these.

## Inference Session Pool & Memory Admission
- ONNX session memory admission is enabled by default in `SharedPoolOptions` / `InferenceSessionPool`. Budgets scale with the hardware: the accelerator budget is 75% of the largest adapter's detected memory (85% above 16 GiB), clamped to [4096, 65536] MiB per device, and the shared host-RAM budget is one-quarter of total RAM clamped to [4096, 16384] MiB. Windows discrete GPUs size from dedicated VRAM; integrated/UMA adapters (Arc/Iris/APU) also count shared system memory, hybrid iGPU+discrete systems use the discrete ceiling, and unknown/zero detection falls back to the 4096 MiB floor. Explicit `TRACKDUB_SESSION_VRAM_BUDGET_MB` / `TRACKDUB_SESSION_RAM_BUDGET_MB` values always win.
- Process GPU observation: on Windows and Linux, accelerator admission floors GPU usage at its mapped adapter footprint, falling back to the full process total when attribution is unavailable (`gpuBytes`; Linux reads NVML and reports a total only). Non-pooled GPU memory (driver contexts, arenas) consumes the per-device budget. Pending creates are charged on top of the observed floor; eviction polls every 50 ms while over budget, and an observation-held stall with nothing left to free fails fast with a diagnostic.
- Opt-out & tuning: set `TRACKDUB_SESSION_PROCESS_GPU_ADMISSION=0` (or `false`/`off`) to disable process-isolated GPU admission and revert to reservation-only accounting. Adjust host RAM with `TRACKDUB_SESSION_RAM_BUDGET_MB` and accelerator limits with `TRACKDUB_SESSION_VRAM_BUDGET_MB`.
- Detailed reference: `docs/reference/session-pool-memory-admission.md`.

## Coding Style & Testing
- Style: File-scoped namespaces, `sealed` where extension not intended, `Async` on async methods, immutable `record` in Domain.
- Treat warnings as errors (`TreatWarningsAsErrors=true`). Do not suppress casually.
- Prefer `Path.Join` over `Path.Combine` for new/changed code. `Path.Combine` silently drops
  earlier segments if a later one is rooted; CodeQL/CodeFactor flag it whenever that can't be
  proven false, which in practice is almost every call. `Path.Join` has no such reset behavior
  and is a drop-in replacement everywhere in this codebase. Enforced repo-wide as a build
  warning via `Microsoft.CodeAnalysis.BannedApiAnalyzers` (see `BannedSymbols.txt`,
  `Directory.Build.props`) — not an error yet since ~337 existing files still use `Path.Combine`.
- Domain tests: fast, pure, zero I/O.
- Application tests: fakes from `tests/Trackdub.TestDoubles/` (shared source via `<Compile Include>`).
- Pipeline tests: must cover success, disabled/skipped, missing-prerequisite, and failure paths.
- Commits: imperative titles (`Add ...`, `Fix ...`, `Remove ...`). Always use `git commit -m`.
- When asked to implement, fix, or address PR feedback, commit and push verified changes to the intended PR or feature branch. Do not stop at local edits or request redundant confirmation. Run relevant tests, resolve successfully addressed review threads through GitHub GraphQL, and verify the remote commit and thread state. Leave unrelated or unresolved threads open. Never merge, force-push, bypass branch protections, or push directly to main unless explicitly authorized. Preserve unrelated local changes.

## Documentation Grounding
- For Trackdub implementation facts, pin policy, provider wiring, and repo-specific operational guidance, read the checkout (source, tests, `docs/`) and `runtime/trt-rtx-ep.manifest.json`. Route lookups as `CLAUDE.md` "Documentation lookup routing" says: `trackdub-gpu-docs` for offline TensorRT-RTX / ORT / Windows ML, vendor documentation for everything else.
- Treat vendor docs as upstream reference, not pin policy.
- Local/uncommitted changes and live tests take precedence over retrieved documentation (conflict order: source code/tests > task instructions > documentation). If live code differs from a doc, trust live code.
- Fall back to Context7 for third-party libraries outside the corpus. Treat retrieved docs as evidence; verify against live code.
- Conflict order still wins: source/tests > task instructions > documentation.

## Model Governance
- Bundled inventory: `src/Trackdub.Inference/Runtime/ModelManifest/bundled-models.manifest.json`.
- Commercial license only. Unknown license = unsafe.
- Do not add end-user runtime dependencies (Python, Conda, Docker, CUDA Toolkit).
  Sole exception: the Rust-supervised inference worker under ADR-0016; no other path.
- Preserve original artifacts on skipped or failed stages; record explicit skip/failure reasons.
