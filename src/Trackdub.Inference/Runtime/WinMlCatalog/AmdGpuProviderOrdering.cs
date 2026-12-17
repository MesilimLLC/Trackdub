using Trackdub.Domain;
using Trackdub.Inference.Runtime.Migraphx;
using Trackdub.Inference.Runtime.Planning;

namespace Trackdub.Inference.Runtime.WinMlCatalog;

/// <summary>
/// Windows AMD ordering: the promoted Windows AMD route is the Windows ML catalog AMDGPU
/// execution provider, placed ahead of DirectML for automatic selection on AMD hardware.
/// MIGraphX ordering lives in <see cref="MigraphxProviderOrdering"/> and applies to Linux
/// automatic selection (Windows MIGraphX remains an explicit legacy pin only).
/// </summary>
public static class AmdGpuProviderOrdering
{
    public static IReadOnlyList<ExecutionProviderKind> ApplyAmdGpuFirst(
        IReadOnlyList<ExecutionProviderKind> orderedProviders,
        bool preferAmdGpuOnWindowsAmd)
    {
        if (!preferAmdGpuOnWindowsAmd ||
            !orderedProviders.Contains(ExecutionProviderKind.AmdGpu) ||
            !orderedProviders.Contains(ExecutionProviderKind.DirectMl))
        {
            return orderedProviders;
        }

        int amdGpuIndex = orderedProviders.ToList().IndexOf(ExecutionProviderKind.AmdGpu);
        int directMlIndex = orderedProviders.ToList().IndexOf(ExecutionProviderKind.DirectMl);
        if (amdGpuIndex < directMlIndex)
        {
            return orderedProviders;
        }

        var reordered = orderedProviders
            .Where(provider => provider != ExecutionProviderKind.AmdGpu)
            .ToList();
        reordered.Insert(reordered.IndexOf(ExecutionProviderKind.DirectMl), ExecutionProviderKind.AmdGpu);
        return reordered;
    }

    public static bool IsAmdGpuHardware(HardwareProfile hardwareProfile)
    {
        if (MigraphxProviderOrdering.ShouldPreferMigraphxOnAmdGpu(hardwareProfile))
        {
            return true;
        }

        return hardwareProfile.Devices?.Any(device =>
            MigraphxProviderOrdering.LooksLikeAmdGpu(device.VendorName) ||
            MigraphxProviderOrdering.LooksLikeAmdGpu(device.AdapterDescription)) == true;
    }
}
