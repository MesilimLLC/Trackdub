using System.Text.RegularExpressions;
using Trackdub.Domain;
using Trackdub.Inference.Runtime.Planning;

namespace Trackdub.Inference.Runtime.Migraphx;

public static class MigraphxProviderOrdering
{
    public static IReadOnlyList<ExecutionProviderKind> ApplyAmdMigraphxFirst(
        IReadOnlyList<ExecutionProviderKind> orderedProviders,
        bool preferMigraphxOnAmdGpu)
    {
        if (!preferMigraphxOnAmdGpu ||
            !orderedProviders.Contains(ExecutionProviderKind.Migraphx) ||
            !orderedProviders.Contains(ExecutionProviderKind.DirectMl))
        {
            return orderedProviders;
        }

        var reordered = orderedProviders
            .Where(provider => provider != ExecutionProviderKind.Migraphx)
            .ToList();
        int directMlIndex = reordered.IndexOf(ExecutionProviderKind.DirectMl);
        // A family may list NVIDIA routes after DirectML; an AMD-named host can still have an NVIDIA card.
        int lastNvidiaRouteAbove = orderedProviders
            .TakeWhile(static provider => provider != ExecutionProviderKind.Migraphx)
            .ToList()
            .FindLastIndex(static provider => provider is
                ExecutionProviderKind.TensorRTRtx or ExecutionProviderKind.TensorRt or ExecutionProviderKind.Cuda);
        reordered.Insert(Math.Max(directMlIndex, lastNvidiaRouteAbove + 1), ExecutionProviderKind.Migraphx);
        return reordered;
    }

    public static bool ShouldPreferMigraphxOnAmdGpu(HardwareProfile hardwareProfile)
    {
        if (LooksLikeAmdGpu(hardwareProfile.GpuDescription))
        {
            return true;
        }

        return hardwareProfile.Devices?.Any(device =>
            LooksLikeAmdGpu(device.VendorName) || LooksLikeAmdGpu(device.AdapterDescription)) == true;
    }

    internal static bool LooksLikeAmdGpu(string? description) =>
        !string.IsNullOrWhiteSpace(description) &&
        (description.Contains("AMD", StringComparison.OrdinalIgnoreCase) ||
         description.Contains("Radeon", StringComparison.OrdinalIgnoreCase) ||
         // Whole word: "Corporation", "Generation" and "Workstation" all contain "ati".
         Regex.IsMatch(description, @"\bATI\b", RegexOptions.IgnoreCase | RegexOptions.CultureInvariant));
}
