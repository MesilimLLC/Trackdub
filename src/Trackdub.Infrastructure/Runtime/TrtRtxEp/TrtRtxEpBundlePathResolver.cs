using System.Runtime.InteropServices;

namespace Trackdub.Infrastructure.Runtime.TrtRtxEp;

public static class TrtRtxEpBundlePathResolver
{
    public const string ProvidersRootSegment = "Providers";
    public const string ProviderFamilySegment = "trt-rtx";

    /// <summary>
    /// The RID segment for this machine's OS and architecture: win-x64, win-arm64, linux-x64, or
    /// linux-arm64. NVIDIA publishes the EP ABI bundle for exactly these four combinations.
    /// </summary>
    public static string ResolveRuntimeIdentifier() =>
        Trackdub.Contracts.ApplicationContracts.TensorRtRtxCudaVariantResolver.ResolveRuntimeIdentifier();

    public static string GetInstallDirectory(string userDataRoot, string version, string cudaVariant, string runtimeIdentifier)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(userDataRoot);
        ArgumentException.ThrowIfNullOrWhiteSpace(version);
        ArgumentException.ThrowIfNullOrWhiteSpace(cudaVariant);
        ArgumentException.ThrowIfNullOrWhiteSpace(runtimeIdentifier);

        return Path.Join(
            Path.GetFullPath(Environment.ExpandEnvironmentVariables(userDataRoot)),
            ProvidersRootSegment,
            ProviderFamilySegment,
            version,
            cudaVariant,
            runtimeIdentifier);
    }
}
