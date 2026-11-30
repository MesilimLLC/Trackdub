# NVIDIA runtime install command — implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add `trackdub providers nvidia-runtime status|install [--accept-license]`, which fills the per-user NVIDIA runtime folders that #684's discovery code reads.

**Architecture:** `WindowsNvidiaRuntimeAcquisition` (Inference.Onnx) gains an explicit license argument and a per-group cross-process lock. A new `INvidiaRuntimeInstaller` (Application) is implemented in Composition, mirroring `NvidiaAfxRuntimeInstaller`: it checks platform, the saved license flag and the driver's CUDA line, then calls the acquisition class. The CLI handler mirrors `QnnProvidersHandler`.

**Tech Stack:** .NET 11, xunit v3, System.CommandLine.

**Spec:** `docs/specs/nvidia-runtime-install-design.md`

## Global Constraints

- Windows only. Other platforms report not supported and download nothing.
- No install is started by startup, inference or readiness code; only the `install` command (and later a UI button) calls `EnsureInstalledAsync`.
- License flag: `StudioSettings.NvidiaRuntimeLicenseAccepted`, separate from `NvidiaTensorRtRtxLicenseAccepted`.
- `TRACKDUB_ACCEPT_NVIDIA_RUNTIME_LICENSE` is removed everywhere.
- The pinned builds are CUDA 13 only: refuse when `TensorRtRtxCudaVariantResolver.Resolution.Variant == "cu12"`.
- License reference shown by the CLI: `https://docs.nvidia.com/cuda/eula/index.html`.
- CLI output is a single JSON object on stdout; progress goes to stderr. Exit codes: `Program.ExitSuccess` / `Program.ExitPipelineFailure`, as in `providers trt-rtx`.
- No test may perform a real NVIDIA download. CLI tests exercise only paths that refuse before network access.
- Builds and tests run with `TEMP`/`TMP` on C: (D: is nearly full).

## Review Focus

1. **Driver CUDA version unknown** (no answer from `cuDriverGetVersion`): the resolver assumes cu13. The install proceeds and reports the resolver's `Detail` as a progress line, so the user sees the assumption. Test in Task 3.
2. **A second process starts while the first is downloading:** it waits for the lock, then skips the part already installed instead of downloading it again. Test in Task 1.
3. **A later part fails after an earlier one installed:** the earlier part stays installed, `status` shows it, and a rerun skips it. Test in Task 3.
4. **Acceptance saved by one CLI run must be visible to the next**, because the headless settings overlay copies only the flags it lists. Test in Task 2.
5. **Install without acceptance must not touch the network or create folders.** Tests in Tasks 1, 3 and 4.

---

### Task 1: License argument and install lock in the acquisition class

**Files:**
- Modify: `src/Trackdub.Inference.Onnx/Runtime/WindowsNvidiaRuntimeAcquisition.cs`
- Test: `tests/Trackdub.Inference.Onnx.Tests/WindowsNvidiaRuntimeAcquisitionTests.cs`

**Interfaces:**
- Produces:
  - `public static Task<string> EnsureCudaRuntimeAsync(bool licenseAccepted, CancellationToken cancellationToken = default)`
  - `public static Task<string> EnsureCuDnnAsync(bool licenseAccepted, CancellationToken cancellationToken = default)`
  - `public static Task<string> EnsureTensorRtAsync(bool licenseAccepted, CancellationToken cancellationToken = default)`
  - `internal static Task<string> EnsureGroupAsync(Group group, bool licenseAccepted, CancellationToken cancellationToken)`
  - `Group.LockWaitTimeout { get; init; }`, a `TimeSpan` defaulting to 2 hours (longer than the slowest pinned archive on a slow link).
- Removes: `LicenseAcceptanceVariable` and the environment-variable check.

- [ ] **Step 1: Update the tests.**
  - Remove `SetAcceptance`, `_previousAcceptance` and the `NvidiaLicenseEnvironmentCollection` definition and attribute.
  - `InstallAsync(group)` passes `licenseAccepted: true`.
  - `Missing_license_acceptance_fails_before_any_download` calls `EnsureGroupAsync(group, licenseAccepted: false, ...)` and keeps its assertions: `InvalidOperationException`, no request, `_root` absent.
  - `Installed_group_is_returned_without_download_or_license_acceptance` passes `false` and still expects `TargetDir` with no request.
  - Add `Concurrent_installs_of_one_group_download_once`:
    - Publish `slow.zip` through a responder that writes it in 4 chunks, 200 ms apart.
    - Start two `EnsureGroupAsync(group, true, token)` calls with `Task.WhenAll`.
    - Assert both return `TargetDir`.
    - Assert `_requests.Count(p => p == "/slow.zip") == 1`.
    - Assert the marker exists and `AssertNoStagingLeft()`.
  - Add `Lock_wait_timeout_fails_without_downloading`:
    - Hold `TargetDir + ".install.lock"` open with `FileShare.None` from the test.
    - Call with `LockWaitTimeout = TimeSpan.FromMilliseconds(300)`.
    - Assert `IOException` with a message containing `"install lock"`.
    - Assert `_requests` is empty.
- [ ] **Step 2: Run them and confirm they fail.**
  - Run: `dotnet test tests/Trackdub.Inference.Onnx.Tests -f net11.0 --filter FullyQualifiedName~WindowsNvidiaRuntimeAcquisitionTests`
  - Expected: a compile error (the `licenseAccepted` parameter does not exist yet).
- [ ] **Step 3: Implement the license argument and the lock.**
  - **License check:** after the `IsInstalled` early return, `licenseAccepted == false` throws the existing `InvalidOperationException`. Reword it to: accept with `trackdub providers nvidia-runtime install --accept-license`.
  - **Taking the lock:**
    - Open the persistent `targetDir + ".install.lock"` with `FileMode.OpenOrCreate` and `FileShare.None`, creating the parent folder first. The exclusive handle owns the lock; the empty file can remain after a process exits.
    - On `IOException`, retry every 250 ms until `LockWaitTimeout`, honoring the token.
    - On timeout, throw `IOException($"Timed out waiting for the {DisplayName} install lock at {path}.")`.
  - **After taking it:** re-check `IsInstalled` and return early, then run the existing staging and install inside the lock.
- [ ] **Step 4: Run the tests and confirm they pass.**
  - Same command, for both target frameworks (drop `-f`).
  - Expected: all pass.
- [ ] **Step 5: Commit.** `feat(runtime): take license acceptance as an argument and serialize NVIDIA runtime installs`

### Task 2: License flag in settings and headless persistence

**Files:**
- Modify: `src/Trackdub.Contracts/IStudioSettingsService.cs`. Append `bool NvidiaRuntimeLicenseAccepted = false` as the **last** positional parameter of `StudioSettings`, so existing positional calls are unchanged.
- Modify: `src/Trackdub.Composition/Headless/InMemoryStudioSettingsService.cs`. Set `NvidiaRuntimeLicenseAccepted = persisted.NvidiaRuntimeLicenseAccepted` in the overlay.
- Modify: `src/Trackdub.Composition/Headless/HeadlessPersistedEpLicenses.cs`
- Test: create `tests/Trackdub.Composition.Tests/HeadlessPersistedEpLicensesTests.cs`.

**Interfaces:**
- Produces: `public static Task PersistNvidiaRuntimeAcceptanceAsync(IAppStoragePaths storagePaths, CancellationToken cancellationToken)`. Same shape as `PersistQualcommQnnAcceptanceAsync`.

- [ ] **Step 1: Write the failing test.** Add `Persisted_nvidia_runtime_acceptance_is_visible_to_the_headless_overlay`:
  - Use a temp storage root.
  - Call `PersistNvidiaRuntimeAcceptanceAsync`.
  - Assert `HeadlessPersistedEpLicenses.Load(paths).NvidiaRuntimeLicenseAccepted` is `true`.
  - Assert an `InMemoryStudioSettingsService` built over those persisted settings returns `true` from `LoadAsync`.
  - Assert `NvidiaTensorRtRtxLicenseAccepted` stays `false`.
- [ ] **Step 2: Run it and confirm it fails.** `dotnet test tests/Trackdub.Composition.Tests --filter FullyQualifiedName~HeadlessPersistedEpLicensesTests`. Expected: a compile error.
- [ ] **Step 3: Implement the flag, the overlay line and the persist method.**
- [ ] **Step 4: Run it and confirm it passes.**
- [ ] **Step 5: Commit.** `feat(settings): add NVIDIA runtime license acceptance`

### Task 3: Installer service

**Files:**
- Create: `src/Trackdub.Application/Runtime/INvidiaRuntimeInstaller.cs`
- Create: `src/Trackdub.Composition/NvidiaRuntime/NvidiaRuntimeInstaller.cs`
- Modify: `src/Trackdub.Composition/CompositionRoot.Infrastructure.cs`. Register `services.TryAddSingleton<INvidiaRuntimeInstaller>(sp => new NvidiaRuntimeInstaller(sp.GetRequiredService<IStudioSettingsService>()))` next to the TensorRT-RTX installers.
- Test: `tests/Trackdub.Composition.Tests/NvidiaRuntimeInstallerTests.cs`

**Interfaces:**
- Consumes: Task 1's `Ensure*Async(bool, CancellationToken)`, `Is*Installed` and `InstallRoot`; Task 2's flag.
- Produces (Application):

```csharp
public interface INvidiaRuntimeInstaller
{
    NvidiaRuntimeStatus GetStatus();
    Task<NvidiaRuntimeInstallResult> EnsureInstalledAsync(IProgress<string> progress, CancellationToken cancellationToken = default);
}

public sealed record NvidiaRuntimeStatus(
    bool IsSupported, bool CudaRuntimeInstalled, bool CuDnnInstalled, bool TensorRtInstalled,
    string? InstallRoot, string Detail);

public sealed record NvidiaRuntimeInstallResult(bool Succeeded, string? InstallRoot, string? FailureDetail = null);
```

- **Constructor** (the class is `internal sealed`, because its constructor takes the internal `NvidiaRuntimePart`; Composition registers it and `Trackdub.Composition.Tests` already sees internals): `NvidiaRuntimeInstaller(IStudioSettingsService settingsService, Func<bool>? isWindows = null, Func<TensorRtRtxCudaVariantResolution>? resolveCudaVariant = null, IReadOnlyList<NvidiaRuntimePart>? parts = null)`.
- **Parts:** `internal sealed record NvidiaRuntimePart(string DisplayName, Func<bool> IsInstalled, Func<bool, CancellationToken, Task<string>> EnsureAsync)`. The default list is CUDA runtime, then cuDNN, then TensorRT, wired to Task 1. Tests pass fakes, so no network is used.

- [ ] **Step 1: Write the failing tests.** Use a fake or in-memory `IStudioSettingsService`, as `NvidiaAfxRuntimeInstallerTests` does.
  - `Refuses_on_non_windows`: `isWindows: () => false`. Result not succeeded, `FailureDetail` contains `"Windows"`, no part's `EnsureAsync` called.
  - `Refuses_without_license`: flag `false`. Not succeeded, detail contains `"--accept-license"`, no part called.
  - `Refuses_on_a_cuda_12_driver`: resolution `("cu12", 12, "NVIDIA driver supports CUDA 12.8; selected cu12.")`. Not succeeded, detail contains `"CUDA 12.8"` and `"CUDA 13"`, no part called.
  - `Reports_the_cuda_assumption_when_the_driver_is_unknown`: resolution `("cu13", null, "NVIDIA driver CUDA version could not be queried; assuming cu13. ...")`, with fake parts that succeed. Succeeded, and the progress messages include that `Detail`.
  - `Installs_parts_in_order_and_skips_installed_ones`: three fake parts, the first already installed. Only parts 2 and 3 have `EnsureAsync` called, in that order, each with `licenseAccepted: true`.
  - `Later_failure_keeps_earlier_parts_and_reports_the_part`: part 2's `EnsureAsync` throws `InvalidDataException("SHA-256 mismatch for x")`. Not succeeded, detail contains `"cuDNN"` (the part's `DisplayName`) and `"SHA-256 mismatch"`, part 3 not called.
  - `Cancellation_propagates`: part 1 throws `OperationCanceledException`. `ThrowsAnyAsync<OperationCanceledException>`.
  - `Registered_in_composition`: the built service provider resolves `INvidiaRuntimeInstaller`.
- [ ] **Step 2: Run them and confirm they fail.** `dotnet test tests/Trackdub.Composition.Tests --filter FullyQualifiedName~NvidiaRuntimeInstallerTests`. Expected: a compile error.
- [ ] **Step 3: Implement.**
  - **Order of checks:** platform, then license, then CUDA line, then the parts.
  - **Progress:** report the resolution's `Detail` once, then `Installing {DisplayName}…` for each part not yet installed.
  - **Catching failures:** catch everything except `OperationCanceledException` and return `$"{DisplayName} install failed: {ex.Message}"`.
  - **`GetStatus()`:** on non-Windows return `IsSupported: false` with `InstallRoot: null`. Otherwise read the three `IsInstalled` values, and set `Detail` to `WindowsNvidiaRuntimeAcquisition.DescribeMissingComponents()`.
- [ ] **Step 4: Run them and confirm they pass.** Also run `tests/Trackdub.Architecture.Tests`. Expected: all pass, no layering violations.
- [ ] **Step 5: Commit.** `feat(runtime): add the NVIDIA runtime installer service`

### Task 4: CLI command

**Files:**
- Create: `src/Trackdub.Cli/Handlers/NvidiaRuntimeProvidersHandler.cs`
- Modify: `src/Trackdub.Cli/Commands/ProvidersCommand.cs`. Add `new Command("nvidia-runtime", "Per-user CUDA runtime, cuDNN and TensorRT for the CUDA execution provider (Windows NVIDIA GPU).")` with `status` and `install` subcommands. `install` takes `--accept-license`, as `trt-rtx install` does.
- Test: `tests/Trackdub.Sdk.Tests/NvidiaRuntimeProvidersCommandTests.cs`. Use the `CliStdoutCaptureCollection` and `InvokeCliAsync` pattern from `TrtRtxProvidersCommandTests`.

**Interfaces:**
- Consumes: Task 2's `PersistNvidiaRuntimeAcceptanceAsync`; Task 3's `INvidiaRuntimeInstaller`.
- Produces:
  - `static Task<int> StatusAsync(TrackdubSessionFactory factory, TextWriter output, CancellationToken)`
  - `static Task<int> InstallAsync(TrackdubSessionFactory factory, bool acceptLicense, TextWriter output, TextWriter progressOutput, CancellationToken)`
- **JSON fields (camelCase, via `CliJsonOptions.Default`):**
  - status: `isSupported`, `licenseAccepted`, `cudaRuntimeInstalled`, `cuDnnInstalled`, `tensorRtInstalled`, `installRoot`, `detail`
  - install: `succeeded`, `installRoot`, `failureDetail`, `licenseReference`

- [ ] **Step 1: Write the failing tests.**
  - `NvidiaRuntimeStatusCommand_EmitsJson`: exit code is `ExitSuccess` or `ExitPipelineFailure`. The JSON has all seven status fields, and `licenseAccepted` is a boolean.
  - `NvidiaRuntimeInstallCommand_WithoutLicenseAcceptance_ReturnsPipelineFailure`:
    - Run `["providers", "nvidia-runtime", "install"]` without the flag.
    - Assert `ExitPipelineFailure`, `succeeded` false, `failureDetail` contains `"license"`.
    - Assert `licenseReference` equals the URL from Global Constraints.
- [ ] **Step 2: Run them and confirm they fail.** `dotnet test tests/Trackdub.Sdk.Tests --filter FullyQualifiedName~NvidiaRuntimeProvidersCommandTests`. Expected: parse error or non-JSON output (the command doesn't exist yet).
- [ ] **Step 3: Implement the handler.**
  - Mirror `QnnProvidersHandler.InstallAsync`: persist acceptance only when `acceptLicense` is set and the flag isn't already saved, then write a stderr line naming the license reference.
  - When acceptance is missing, return the blocked JSON before calling the installer.
  - Status returns `ExitSuccess` only when all three parts are installed.
- [ ] **Step 4: Run them and confirm they pass.**
- [ ] **Step 5: Commit.** `feat(cli): add providers nvidia-runtime status and install`

### Task 5: Verify and open the stacked PR

- [ ] **Step 1: Run the affected test projects.**
  - `dotnet test` for `Trackdub.Inference.Onnx.Tests`, `Trackdub.Composition.Tests`, `Trackdub.Sdk.Tests` and `Trackdub.Architecture.Tests`.
  - Expected: no failures. Record the pass and skip counts.
- [ ] **Step 2: Search for leftover references to the old variable.** `git grep -n TRACKDUB_ACCEPT_NVIDIA_RUNTIME_LICENSE -- src tests`. Expected: no matches.
- [ ] **Step 3: Push and open the PR.** `gh stack submit --auto`, then `gh pr edit` with a description that lists what was and wasn't verified. A real download on NVIDIA hardware is not run by the tests.
- [ ] **Step 4: Reply on the installer thread of #684 (comment 4729334521).** Link the new PR in a one-line reply ending with the Claude Code footer, then resolve the thread.
