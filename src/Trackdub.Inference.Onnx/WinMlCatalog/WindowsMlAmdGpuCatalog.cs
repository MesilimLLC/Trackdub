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
        bool allowDownloads, CancellationToken cancellationToken) =>
        WindowsMlCatalogEpRegistration.EnsureRegisteredAsync(
            AmdGpuProviderConstants.OrtExecutionProviderName,
            AmdGpuProviderIds.WinMl,
            WindowsAmdGpuCatalogHardwareGate.Evaluate,
            HasRegisteredGpu,
            allowDownloads,
            cancellationToken);

    private static bool HasRegisteredGpu()
    {
        WindowsMlOnnxRuntimeNativeResolver.EnsureInitialized();
        return AmdGpuOrtDevice.Find(OrtEnv.Instance()) is not null;
    }
}
#endif
