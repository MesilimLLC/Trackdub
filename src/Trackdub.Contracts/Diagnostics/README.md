# src/Trackdub.Contracts/Diagnostics

## Purpose

Diagnostic DTOs.

## What belongs here

Health report and diagnostic bundle contracts.

## What should not go here

Logging implementation.

## Profiling hooks

- **Phase timers.** `BenchmarkPhaseCapture.Start("name")` times a span and feeds the run's
  `ColdStartCapture`, which reports `PhaseTotals` in `result.json` (`coldStartTiming`). Each
  total has `TotalMs` (sum of spans), `Count`, and `WallMs` (time during which at least one span
  ran). Spans that overlap across threads make `TotalMs` exceed the time that really passed, so
  read `WallMs` for elapsed time. Colon-suffixed names (`session-create:<engine>/<graph>`,
  `ep-smoke:<stage>:<model>`, `stage-warmup:<stage>`, `genai-model-create:<model>`) break the
  plain phase of the same name down; do not add them together. Labels carry names only, never paths.
- **Qwen3-TTS embedding setup.** `qwen-embedding-load` opens the source `.npy` tables.
  `qwen-embedding-projection-cache-load` covers opening and validating an existing cache file.
  `qwen-embedding-preproject` records CPU projection only when no usable cache is found.
  `qwen-embedding-projection-cache-write` records the write attempt after projection.
- **NVTX ranges.** Every phase is also an NVTX range, visible in an Nsight Systems timeline when
  the process is launched under `nsys profile --trace=nvtx,...`. It is dormant otherwise
  (`NvtxRange.Status` says why). `TRACKDUB_NVTX=0` refuses an attached profiler.
- **Symbolized .NET profiles.** The container image sets `DOTNET_EnableDiagnostics=0`. For a
  profiling run only, override it with `-e DOTNET_EnableDiagnostics=1` so `dotnet-trace` and
  `dotnet-counters` can attach; leave production at 0.

## Agent guidance

Keep changes scoped to this directory's purpose. If a task requires crossing boundaries, update the relevant architecture note or ADR first.
