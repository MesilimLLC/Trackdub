# CI validation tiers

The existing Build & Test, format, CPU-budget, repository-boundary, audit, and
portable kit check names are retained. PR CI prioritizes rapid feedback without
weakening release qualification. A path classifier reads the checked-out merge
tree against the actual PR base, accounts for deletions and moves, and defaults
to full validation for unknown paths, build/dependency changes, shared native
contracts, routing, or a missing/failed diff. Windows x64 and Linux x64 run
their full intended suites for any shared or portable code. Each skipped lane is
a job-level skip, so every check name still reports.

## Paths that run nothing

Prose and repository tooling that no build or test reads skip every lane: docs,
Markdown outside the source trees, agent and editor folders (`.agents/`,
`.claude/`, `.cursor/`, `.opencode/` and the like), review and duplication
config, and workflows no test parses. Portable-kit scripts, the kit build
action and the benchmark Dockerfiles belong to the portable-kit workflow.
`AGENTS.md`, the license policy, the ASR evidence folder and the workflows that
architecture and benchmark tests parse run Windows x64 and Linux x64 only.
The workflow's `paths-ignore` still drops `**.md` and `docs/**`, so that rule
only applies when those files change alongside other files. A
guard test in `test_ci_tiers.py` fails if a build or test file starts naming a
path on the skip list.

## Extra native lanes

- Independent API/cloud changes run Linux x64 only, where the cloud modules
  and AWS helpers ship and are tested.
- Portable domain/contract/analysis files that name a platform in their path
  or contents (for example `IsWindows`, `OSPlatform.Linux`, `IsMacOS`, `arm64`)
  run native smoke checks on that platform's extra lane for device/provider
  detection, model manifests, and telemetry; macOS also exercises the Apple
  adapter. Portable application, CLI, SDK, benchmark and DubBench files follow
  the same rule with full suites. A portable file that names no platform runs
  Windows x64 and Linux x64 only, so a platform difference the file doesn't
  name (a path separator, a case-sensitive file system) is caught by the
  nightly full run, not the PR. A deleted or unreadable file counts as naming
  every platform. Every selected lane compiles the solution
  using the locked dependency graph. Windows smoke runs common checks once in the portable TFM and selects Windows-only WinML and GPU telemetry checks from the ONNX and Composition assemblies that actually build a Windows target.
- Apple-only implementations run the full macOS suite only; Windows-only
  provider code runs the Windows x64 and ARM64 suites only. Linux and macOS
  provider code under `ExecutionProviders/Linux` or `ExecutionProviders/Mac`
  runs that OS's suites plus Windows x64 smoke, because those folders also
  compile into the Windows-only TFM that only the Windows lanes build. OpenVINO
  runs Windows/Linux x64 and ARM64 full and macOS smoke. Shared inference,
  runtime, composition, media, infrastructure, `ci.yml`, CI scripts and unknown
  changes run all suites.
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

The Container Image workflow builds both GPU image profiles on a PR only when it
changes a Docker or build input, or a project the images build: the project
references of the CLI, API and cloud worker, plus any project a build file or
one of those project files names by path. A PR that changes only other projects,
such as the benchmark hosts, DubBench or Tools, skips both profiles. Pushes, tags
and manual runs always build.

## Verify policy locally

    python scripts/ci/test_ci_tiers.py
    python -m unittest discover -s scripts/ci -p test_portable_kit_scope.py
    python scripts/ci/test_container_image_scope.py
    actionlint .github/workflows/ci.yml .github/workflows/portable-benchmark-kit.yml .github/workflows/container-image.yml

Measure queue, restore, compile and test durations separately before increasing
parallelism. Keep full suites and independent clean-artifact verification on
release; do not infer acceleration or runtime qualification from a green build.
