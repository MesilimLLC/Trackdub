using Trackdub.Domain;
using Trackdub.Inference.Runtime.Planning;

namespace Trackdub.Inference.Onnx.WinMlCatalog;

internal static class AmdGpuDiscovery
{
    internal static Task<ExecutionProviderAvailability> DiscoverAsync(
        bool isWindows, bool isAmdGpu, CancellationToken cancellationToken)
    {
        cancellationToken.ThrowIfCancellationRequested();
#if WINDOWS
        if (isAmdGpu && SupportsCatalog(isWindows))
        {
            return ProbeAsync(cancellationToken);
        }
#endif
        return Task.FromResult(new ExecutionProviderAvailability(ExecutionProviderKind.AmdGpu, false,
            "AMDGPU requires the Windows ML build on Windows 11 24H2 or later with a supported AMD GPU and driver."));
    }

#if WINDOWS
    [System.Runtime.Versioning.SupportedOSPlatformGuard("windows10.0.26100.0")]
    private static bool SupportsCatalog(bool isWindows) =>
        isWindows && OnnxRuntimeBuildCapabilities.SupportsWindowsMlRoutes &&
        OperatingSystem.IsWindowsVersionAtLeast(10, 0, 26100);

    [System.Runtime.Versioning.SupportedOSPlatform("windows10.0.19041.0")]
    private static async Task<ExecutionProviderAvailability> ProbeAsync(CancellationToken cancellationToken)
    {
        var result = await WindowsMlAmdGpuCatalog.EnsureRegisteredAsync(cancellationToken).ConfigureAwait(false);
        return new(ExecutionProviderKind.AmdGpu, result.Succeeded, result.Detail);
    }
#endif
}
