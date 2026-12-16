# Deployment and the install → register → select lifecycle

Tier 1: Microsoft Learn only. Checked 2026-12-16. Contains no Trackdub decisions.

## Contents

- Two independent deployment choices
- Packages and target frameworks
- ONNX Runtime version in each Windows ML release
- Lifecycle at a glance
- Updating EPs and minimum versions
- C# recipes
- Python and C differences

## Two independent deployment choices

Runtime deployment and EP sourcing are separate decisions.

| Runtime mode | Microsoft-documented trade-off |
| --- | --- |
| Self-contained | Runtime binaries (about 41 MB) ship with the app; no separately installed runtime; updates need an app release |
| Framework-dependent | Smaller app; the shared Windows App SDK runtime must be installed; servicing updates the runtime automatically |

The Windows ML runtime is `Microsoft.Windows.AI.MachineLearning.dll`, `onnxruntime.dll` and `DirectML.dll`. Vendor EPs are never part of it. ([Install and deploy](https://learn.microsoft.com/windows/ai/new-windows-ml/distributing-your-app))

| EP sourcing | Microsoft-documented trade-off |
| --- | --- |
| Windows ML catalog | Windows-certified combinations, smaller app, automatic EP updates. Needs Windows 11 24H2 or later, a network connection and a permitting policy. Windows ML 2.5.96+ acquires catalog EPs through the Microsoft Store; 2.4.89 and earlier used Windows Update. |
| Bring your own | Ship EP binaries; manual updates; the application owns runtime/EP compatibility validation. Suits offline use or strict version pinning |
| Hybrid | Try the catalog, then fall back to a bundled EP for the same hardware |

([Catalog vs. bring-your-own](https://learn.microsoft.com/windows/ai/new-windows-ml/windows-ml-eps-vs-bring-your-own), [bring your own EPs](https://learn.microsoft.com/windows/ai/new-windows-ml/bring-your-own-eps), [acquisition channel](https://learn.microsoft.com/windows/ai/new-windows-ml/execution-provider-errors))

## Packages and target frameworks

| Package | Role (per Learn) |
| --- | --- |
| `Microsoft.Windows.AI.MachineLearning` | Core Windows ML package. Self-contained by default. Minimum Windows 10 build 18362 |
| `Microsoft.WindowsAppSDK.ML` | Windows App SDK wrapper. Self-contained on its own; adds RegFree WinRT support for build 17763 |
| `Microsoft.WindowsAppSDK.Runtime` or the main `Microsoft.WindowsAppSDK` | Referencing either switches to framework-dependent deployment. The main package can be forced self-contained with `WindowsAppSDKSelfContained=true` |

C# needs .NET 8 or later for the full API surface; .NET 6 can use the catalog but not the ONNX Runtime APIs. The target framework must be at least `net8.0-windows10.0.18362.0` for the core package, or `net8.0-windows10.0.17763.0` for `Microsoft.WindowsAppSDK.ML`. x64 and ARM64 are supported. ([Install and deploy](https://learn.microsoft.com/windows/ai/new-windows-ml/distributing-your-app), [get started](https://learn.microsoft.com/windows/ai/new-windows-ml/get-started))

For GenAI, Learn documents `Microsoft.ML.OnnxRuntimeGenAI.WinML` and notes that GenAI libraries are 0.x preview releases. The reviewed Learn page does not describe mixing GenAI package flavors. For observed package contents and the competing-`onnxruntime.dll` check, see [upstream/packages.md](../upstream/packages.md). ([GenAI with Windows ML](https://learn.microsoft.com/windows/ai/new-windows-ml/run-genai-onnx-models))

Learn documents one optional, explicitly unsupported trim for self-contained apps that never use DirectML: delete `DirectML.dll` after build and publish. It depends on the package's internal layout, so retest after every package update. ([Install and deploy](https://learn.microsoft.com/windows/ai/new-windows-ml/distributing-your-app))

## ONNX Runtime version in each Windows ML release

Read the live [ONNX Runtime versions](https://learn.microsoft.com/windows/ai/new-windows-ml/onnx-versions) page; do not infer it from package numbering. Only the current release is officially supported; `-preview`, `-rc` and `-experimental` builds are history only. On 2026-12-16 the current release was `2.6.93` (released 2026-12-01), shipping ORT `1.30.1` (2026-10-29). Recent stable releases: `2.5.96` (2026-10-26, ORT `1.28.3`) and `2.4.89` (2026-09-22, ORT `1.27.1`).

## Lifecycle at a glance

| Step | API | Meaning |
| --- | --- | --- |
| Discover | `ExecutionProviderCatalog.GetDefault().FindAllProviders()` | Compatible catalog EPs, including ones not installed |
| Prepare or install | `provider.EnsureReadyAsync()` | Downloads and installs only if the EP is absent or below the catalog minimum; adds the EP to the app's runtime dependency graph. Does not look for a newer version |
| Register | `provider.TryRegister()` | Registers a `Ready` EP with ONNX Runtime |
| Register installed | `catalog.RegisterCertifiedAsync()` | Registers already-installed certified EPs, with no download |
| Install and register | `catalog.EnsureAndRegisterCertifiedAsync()` | Downloads compatible certified EPs if needed (seconds to minutes), then registers them. Includes WebGPU EP starting with Windows ML 2.5.96 |
| Enumerate devices | `OrtEnv.Instance().GetEpDevices()` | EP/device pairs available for selection |
| Select | `SessionOptions.AppendExecutionProvider(env, devices, options)` | Bind explicit devices and options |
| Create session | `new InferenceSession(modelPath, sessionOptions)` | Create the model session |

| `ReadyState` | Meaning | Next step |
| --- | --- | --- |
| `NotPresent` | Not installed on the device | `EnsureReadyAsync()` downloads and installs it |
| `NotReady` | Installed but not in the app's dependency graph | `EnsureReadyAsync()` |
| `Ready` | Usable | `TryRegister()` |

Check `ExecutionProviderReadyResult.Status` before registering:

- `Success`: register the EP.
- `Failure`: inspect `ExtendedError` (an HRESULT) and `DiagnosticText`.
- `InProgress`: preparation hasn't finished. It is not a failure, but the EP isn't ready yet either: don't register it now. Call `EnsureReadyAsync()` again later.
- `SuccessWithoutUpdate` (update APIs only, Windows ML 2.9.42-experimental+): the EP is ready at its installed version but was not updated. `ExtendedError` gives the reason. See the update section below.

Sources: [install](https://learn.microsoft.com/windows/ai/new-windows-ml/initialize-execution-providers), [register](https://learn.microsoft.com/windows/ai/new-windows-ml/register-execution-providers), [select](https://learn.microsoft.com/windows/ai/new-windows-ml/select-execution-providers), [run models](https://learn.microsoft.com/windows/ai/new-windows-ml/run-onnx-models), [update EPs](https://learn.microsoft.com/windows/ai/new-windows-ml/update-execution-providers).

## Updating EPs and minimum versions

Catalog EPs update automatically in the background (Microsoft Store acquisition for Windows ML 2.5.96+; Windows Update for 2.4.89 and earlier). `EnsureReadyAsync()` and `EnsureAndRegisterCertifiedAsync()` download an EP only if it isn't installed or the installed version is below the minimum in the Windows ML catalog. Otherwise they use the installed version without checking for a newer one.

Programmatic update APIs require **Windows ML 2.9.42-experimental or later**:

| API | Use it when | Behavior |
| --- | --- | --- |
| `ExecutionProvider.TryUpdateAndEnsureReadyAsync()` | You want the newest version but can run on the installed one | Best effort. If the update fails but the installed version can be made ready, `Status` is `SuccessWithoutUpdate` and `ExtendedError` gives the reason |
| `ExecutionProvider.EnsureReadyAsync(PackageVersion minimumVersion)` | Your app requires a specific version or later | Required. If the installed version meets the minimum, it is used without checking for updates. If no version at or above the minimum can be made ready, the call fails with `ERROR_PRODUCT_VERSION` (`0x80070666`) |
| `ExecutionProviderCatalog.UpdateAndRegisterCertifiedAsync()` | You want to update and register all certified EPs | Best effort. An EP whose update fails is registered at its installed version. Returns the EPs registered, not which were updated |

- The per-provider methods do not register the EP with ONNX Runtime; call `TryRegister()` afterward.
- `ExecutionProviderReadyResultState.SuccessWithoutUpdate` also carries `E_ILLEGAL_STATE_CHANGE` when the EP is already loaded in the process: update was not checked, which does not mean a newer version exists. Loaded EP binaries are pinned, so call update APIs before the EP loads or restart the process.
- `TryUpdateAndEnsureReadyAsync()` reports `Success` for EPs Windows ML cannot update (not in the catalog/sideloaded, or serviced by Windows). An EP included in the Windows ML package has no package version, so only a minimum of `0.0.0.0` is met.
- Progress and completion handlers run on a thread-pool thread. Per-provider progress is 0–100; catalog bulk progress is a fraction 0–1.
- Flat-C API equivalents (`WinMLEpCatalog.h`): `WinMLEpTryUpdateAndEnsureReady`, `WinMLEpTryUpdateAndEnsureReadyAsync`, `WinMLEpTryUpdateAndEnsureReadyGetResult`, `WinMLEpEnsureReadyWithMinimumVersion`, `WinMLEpEnsureReadyWithMinimumVersionAsync`.

Sources: [update EPs](https://learn.microsoft.com/windows/ai/new-windows-ml/update-execution-providers), [acquisition channel](https://learn.microsoft.com/windows/ai/new-windows-ml/execution-provider-errors).

## C# recipes

Adapted from the Learn pages above. Namespaces: `Microsoft.Windows.AI.MachineLearning` (catalog) and `Microsoft.ML.OnnxRuntime`.

**Install and register one provider, with download control.**

```csharp
var catalog = ExecutionProviderCatalog.GetDefault();
foreach (ExecutionProvider provider in catalog.FindAllProviders())
{
    if (!allowDownload && provider.ReadyState == ExecutionProviderReadyState.NotPresent)
    {
        continue; // EnsureReadyAsync would acquire the EP (Microsoft Store in Windows ML 2.5.96+;
                  // Windows Update in 2.4.89 and earlier).
    }

    ExecutionProviderReadyResult result = await provider.EnsureReadyAsync();
    switch (result.Status)
    {
        case ExecutionProviderReadyResultState.Success:
            if (!provider.TryRegister())
            {
                log($"{provider.Name}: registration returned false");
            }
            break;
        case ExecutionProviderReadyResultState.InProgress:
            // Not a failure: the install has not finished. Retry later instead of registering now.
            log($"{provider.Name}: install still in progress");
            break;
        default:
            log($"{provider.Name}: 0x{result.ExtendedError?.HResult:X8} {result.DiagnosticText}");
            break;
    }
}
```

`EnsureReadyAsync` also reports progress, which can drive a download progress bar.

**Update when possible, or require a minimum version (Windows ML 2.9.42-experimental+).**

```csharp
ExecutionProviderReadyResult result = await provider.TryUpdateAndEnsureReadyAsync();
switch (result.Status)
{
    case ExecutionProviderReadyResultState.Success:
        if (!provider.TryRegister())
        {
            log($"{provider.Name}: registration returned false");
        }
        break;
    case ExecutionProviderReadyResultState.SuccessWithoutUpdate:
        // Ready at the installed version; ExtendedError says why it was not updated.
        log($"{provider.Name}: not updated: 0x{result.ExtendedError?.HResult:X8}");
        if (!provider.TryRegister())
        {
            log($"{provider.Name}: registration returned false");
        }
        break;
    case ExecutionProviderReadyResultState.InProgress:
        // The update has not finished; retry later instead of registering now.
        log($"{provider.Name}: update still in progress");
        break;
    default:
        log($"{provider.Name}: 0x{result.ExtendedError?.HResult:X8} {result.DiagnosticText}");
        break;
}

// Or require a minimum version:
var minimumVersion = new Windows.ApplicationModel.PackageVersion { Major = 1, Minor = 8, Build = 15, Revision = 0 };
ExecutionProviderReadyResult required = await provider.EnsureReadyAsync(minimumVersion);
if (required.Status == ExecutionProviderReadyResultState.Success)
{
    if (!provider.TryRegister())
    {
        log($"{provider.Name}: registration returned false");
    }
}
else if (required.Status == ExecutionProviderReadyResultState.InProgress)
{
    // Preparation is still running; retry later instead of registering now.
    log($"{provider.Name}: preparation still in progress");
}
else if (required.ExtendedError?.HResult == unchecked((int)0x80070666)) // ERROR_PRODUCT_VERSION
{
    log($"{provider.Name}: required version is not available on this device");
}
else
{
    log($"{provider.Name}: ensure-ready failed: 0x{required.ExtendedError?.HResult:X8} {required.DiagnosticText}");
}
```

**See what ONNX Runtime can use.** Before any catalog registration, Learn's example output lists only `CPUExecutionProvider` and `DmlExecutionProvider`.

```csharp
foreach (OrtEpDevice d in OrtEnv.Instance().GetEpDevices())
    Console.WriteLine($"{d.EpName} ({d.HardwareDevice.Type})");
```

**Select devices explicitly first.** Filter by the EP name and hardware type you want, append them, then create the session. The device list can change after EP or driver updates, so enumerate it at the point of use.

```csharp
var devices = env.GetEpDevices()
    .Where(d => d.EpName == epName && d.HardwareDevice.Type == OrtHardwareDeviceType.NPU)
    .ToList();
var so = new SessionOptions();
if (devices.Count > 0)
{
    so.AppendExecutionProvider(env, devices, epOptions);
}
// else: the requested EP or device is absent, so leave the options without it (the session runs
// on CPU) or choose another EP; AppendExecutionProvider throws on an empty device list.
```

**Select by policy once explicit selection works.**

```csharp
so.SetEpSelectionPolicy(ExecutionProviderDevicePolicy.MAX_EFFICIENCY); // or PREFER_NPU, MAX_PERFORMANCE, ...
```

**Bring your own EP.** Register the shipped library into the same environment:

```csharp
OrtEnv.Instance().RegisterExecutionProviderLibrary("XYZExecutionProvider", "XYZ.EP.dll");
```

The first argument is a registration name of your choosing (Learn's C# example uses `"XYZExecutionProvider"`). How it relates to `OrtEpDevice.EpName` is not documented on Learn; see [upstream/ort-and-genai-source.md](../upstream/ort-and-genai-source.md). Known EP packages on Learn: AMDGPU (`onnxruntime/onnxruntime-ep-amdgpu`, must be built from source), NVIDIA `TensorRT-RTX-EP-ABI`, Intel `Intel.ML.OnnxRuntime.EP.OpenVINO` and Qualcomm `Qualcomm.ML.OnnxRuntime.QNN`. Learn also documents the experimental, package-included Windows ML CG EP (Windows ML 2.9 experimental+), registered with `RegisterExecutionProviderLibrary("WinMLCGExecutionProvider", "WinMLCGEp.dll")`. You must validate each Windows ML, ORT and EP combination yourself. ([Bring your own EPs](https://learn.microsoft.com/windows/ai/new-windows-ml/bring-your-own-eps), [Windows ML CG EP](https://learn.microsoft.com/windows/ai/new-windows-ml/supported-execution-providers))

**Check installed EP versions.** `ExecutionProvider.PackageId` is null when the EP is not installed. On a developer machine, `Get-AppxPackage MicrosoftCorporationII.WinML.*` lists installed EP packages. ([Versioning](https://learn.microsoft.com/windows/ai/new-windows-ml/versioning))

## Python and C differences

- **Python.** The catalog's bulk registration does not reach Python's ORT environment. For each provider, call `result = provider.ensure_ready_async().get()`. If `result.status == winml.ExecutionProviderReadyResultState.SUCCESS`, call `ort.register_execution_provider_library(provider.name, provider.library_path)`. Initialize the Windows App SDK first, and remove pywinrt's bundled `msvcp140.dll` if it conflicts. ([Register](https://learn.microsoft.com/windows/ai/new-windows-ml/register-execution-providers), [API notes](https://learn.microsoft.com/windows/ai/new-windows-ml/api-reference))
- **C/C++.** There is no single bulk call. Enumerate with `WinMLEpCatalogCreate` and `WinMLEpCatalogEnumProviders`, prepare with `WinMLEpEnsureReady`, then register with `Ort::Env::RegisterExecutionProviderLibrary`. Consume through CMake via `find_package(microsoft.windows.ai.machinelearning CONFIG REQUIRED)`, with targets `WindowsML::Api`, `WindowsML::OnnxRuntime` and `WindowsML::DirectML`. Framework-dependent deployment is not available for C/C++. ([Install](https://learn.microsoft.com/windows/ai/new-windows-ml/initialize-execution-providers), [deployment](https://learn.microsoft.com/windows/ai/new-windows-ml/distributing-your-app))
