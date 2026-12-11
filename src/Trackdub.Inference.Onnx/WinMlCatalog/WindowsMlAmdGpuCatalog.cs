#if WINDOWS
using System.Runtime.Versioning;
using Microsoft.ML.OnnxRuntime;
using Trackdub.Contracts.ApplicationContracts;
using Trackdub.Inference.Onnx.WindowsMl;
using Trackdub.Inference.Runtime.WinMlCatalog;

namespace Trackdub.Inference.Onnx.WinMlCatalog;

[SupportedOSPlatform("windows10.0.19041.0")]
internal static class WindowsMlAmdGpuCatalog
{
    public static Task<WinMlCatalogBootstrapResult> EnsureRegisteredAsync(
        CancellationToken cancellationToken, bool allowDownloads = false) =>
        WindowsMlCatalogEpRegistration.EnsureRegisteredAsync(
            AmdGpuProviderConstants.OrtExecutionProviderName,
            "amdgpu-winml",
            CheckPlatform,
            HasRegisteredGpu,
            allowDownloads,
            cancellationToken);

    private static (bool, WinMlCatalogReadinessBlocker, string) CheckPlatform() =>
        OperatingSystem.IsWindowsVersionAtLeast(10, 0, 26100)
            ? (true, WinMlCatalogReadinessBlocker.None, "Windows ML catalog determines adapter and driver compatibility.")
            : (false, WinMlCatalogReadinessBlocker.OsVersionUnsupported, "AMD GPU requires Windows 11 24H2 or later.");

    private static bool HasRegisteredGpu()
    {
        WindowsMlOnnxRuntimeNativeResolver.EnsureInitialized();
        return AmdGpuOrtDevice.Find(OrtEnv.Instance()) is not null;
    }
}
#endif
