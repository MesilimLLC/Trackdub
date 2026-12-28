# CI validation tiers

The existing Build & Test, format, CPU-budget, repository-boundary, audit, and
portable kit check names are retained. PR CI prioritizes rapid feedback without
weakening release qualification. A path classifier reads the checked-out merge
tree against the actual PR base, accounts for deletions and moves, and defaults
to full validation for unknown paths, build/dependency changes, shared native
contracts, routing, or a missing/failed diff. Windows x64 and Linux x64 always
run their full intended suites on code PRs.

## Extra native lanes

- Independent API/cloud changes skip unrelated Windows ARM64, Linux ARM64 and
  macOS lanes. Pure portable domain/contract/analysis changes run native smoke
  checks for device/provider detection, model manifests, and telemetry; macOS
  also exercises the Apple adapter. Every selected lane compiles the solution
  using the locked dependency graph. Windows smoke runs common checks once in the portable TFM and selects Windows-only WinML and GPU telemetry checks from the ONNX and Composition assemblies that actually build a Windows target.
- Apple-only implementations run the full macOS suite; Windows/Linux-only
  provider code runs the matching ARM64 suite. OpenVINO runs Windows/Linux
  ARM64 full and macOS smoke. Shared inference, runtime, composition, SDK, media,
  infrastructure and unknown changes run all suites.
- Code pushes to main, manual runs, nightly runs and release tags always select
  full suites for every platform. Explicit test project/TFM coverage remains.

## Execution

The PR test harness partitions the actual solution, preserving every project
exactly once. Only Domain, Licensing, Analyzers and Architecture are allowed to
run in the same two-module parallel group. All other projects run serially
afterward. Full main/nightly/release tests remain solution-wide serial.
MSBuild restore and non-Windows builds use two nodes as an initial trial. Windows builds remain serial after CI exposed a real multi-TFM intermediate-output lock (CS2012); no
parallel timing/model/worker/resource-sensitive test modules are enabled.
Windows retains the narrow discovery-handshake retry, not a retry of a normal
failed assertion. The test driver streams UTF-8 logs even on redirected Windows consoles.

For routine non-native Windows x64 PRs only, the five explicitly listed
platform-neutral test sources in SDK, Composition and Benchmarks are compiled
and tested in the portable TFM once. The Windows TFM retains all other tests,
including provider and runtime-specific tests. A full native/backend change,
main, nightly, release or manual run executes both TFMs untrimmed. Any change
to CI scope or test project configuration defaults to full validation.

Reuse the SDK selected by global.json and cache NuGet by OS, architecture and
tracked lock/configuration files. Install FFmpeg only when ffmpeg/ffprobe and
the subtitles filter are unavailable. Locked restores still validate the
complete dependency graph. Format skips SDK/restore for no changed C# files;
when C# changed, the solution-wide restore is retained for linked source
and analyzers, but dotnet format does not restore again. The controlled CPU
budget restores its benchmark-host graph only.

Portable artifact qualification is documented in
[portable-kit-ci.md](../benchmarks/portable-kit-ci.md).

## Verify policy locally

    python scripts/ci/test_ci_tiers.py
    python -m unittest discover -s scripts/ci -p test_portable_kit_scope.py
    actionlint .github/workflows/ci.yml .github/workflows/portable-benchmark-kit.yml

Measure queue, restore, compile and test durations separately before increasing
parallelism. Keep full suites and independent clean-artifact verification on
release; do not infer acceleration or runtime qualification from a green build.
