# Portable benchmark kit CI

The portable-kit workflow is separate from the full core test matrix. It keeps
the existing five CPU build and five clean-host verification checks, four GPU
kit builds, and two Docker checks (16 qualification jobs). On tagged releases
the existing publication gate also runs. A small selector runs first.

## PR scope

Every PR, including a stacked PR, runs the selector against the actual PR
base and the checked-out merge commit. Renames include both paths. If the
base cannot be resolved, the diff cannot be read, or a path is not classified,
the workflow builds the complete matrix. Changes from multiple categories
take the union of their lanes.

- Native Apple worker and Apple-inference C# changes: Apple Silicon kit.
- Windows execution-provider implementation: both Windows CPU architectures
  and the three Windows optional GPU kits.
- Linux execution-provider implementation: both Linux CPU architectures,
  Linux CUDA kit and both Docker images.
- CPU or CUDA Dockerfile changes: matching Docker image.
- Windows or POSIX kit-builder changes: archives produced by that script.
- Shared bootstrap/evidence scripts: all portable archives.
- Portable C# in projects the kit host references (Application, Benchmarks,
  Benchmarks.DevHost, Domain, Contracts outside the shared native contract
  folders, Licensing, AfxWorker, Analyzers): the Windows x64 and Linux x64
  archives, plus the Windows kits, the Linux kits and Docker images, the Apple
  Silicon kit or the CUDA kits for each platform the file names
  (`IsWindows`, `OSPlatform.Linux`, `IsMacOS`, `arm64`, `Cuda` and the like).
  A deleted or unreadable file builds the full matrix.
- Docs, repository tooling, test-only source changes (not packaged fixtures),
  and source the kit host does not reference (API, cloud, CLI, SDK, Tools,
  Benchmarks.Micro, DubBench): no kit builds.
- Shared inference logic, model manifests, project/package pins, fixtures,
  workflow/classifier changes, and all unrecognized paths: full matrix.

Each unselected lane is a job-level skip, preserving stable check names.
Every selected CPU archive still gets a separate, matching verification job
with no repository checkout and a sanitized SDK environment. A Windows/Linux
verify job no longer depends on the slower macOS archive build. New commits
cancel superseded portable-kit PR runs.

## Full qualification

Every code push to main, nightly run, manual dispatch, or benchmark-kit release tag
selects the complete matrix. Existing artifact names and tagged release dependencies are retained; publication also waits for the selector and CUDA Docker check. Nightly runs verify the multi-arch CPU image in
addition to its normal smoke test without publishing new images; main/manual
and release image publication behavior is unchanged.

Native packaging keeps the clean working-tree check, archive checksums,
macOS eSpeak-NG and Apple worker signing checks, Metal shader availability
checks, and fake acquisition protocol checks. Optional GPU kit builds retain
their existing artifact validation scope; this workflow does not claim real
GPU execution.

The shared build action caches NuGet packages by tracked lockfiles and feed
configuration, and caches only SwiftPM dependency repositories by pinned
package definitions, architecture and toolchain. It does **not** reuse
compiled Swift/Metal binaries or DerivedData; the fresh worker build and
signature checks remain mandatory.

Run selector regression tests locally:

```sh
python3 -m unittest discover -s scripts/ci -p test_portable_kit_scope.py
```
