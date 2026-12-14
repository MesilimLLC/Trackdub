using Trackdub.Domain;

namespace Trackdub.Inference.Runtime.Planning;

/// <summary>
/// Orders native ARM64 CPU ahead of Adreno DirectML on Qualcomm Windows ARM64 hosts when
/// DirectML is not explicitly preferred, preserving higher-priority providers such as QNN.
/// </summary>
public static class QualcommAdrenoProviderOrdering
{
    public static IReadOnlyList<ExecutionProviderKind> ApplyCpuBeforeDirectMl(
        IReadOnlyList<ExecutionProviderKind> orderedProviders,
        bool preferCpuOverDirectMl,
        ExecutionProviderKind? preferredExecutionProvider)
    {
        if (!preferCpuOverDirectMl ||
            preferredExecutionProvider == ExecutionProviderKind.DirectMl ||
            !orderedProviders.Contains(ExecutionProviderKind.Cpu) ||
            !orderedProviders.Contains(ExecutionProviderKind.DirectMl))
        {
            return orderedProviders;
        }

        int cpuIndex = -1;
        int directMlIndex = -1;
        for (int i = 0; i < orderedProviders.Count; i++)
        {
            if (cpuIndex < 0 && orderedProviders[i] == ExecutionProviderKind.Cpu)
            {
                cpuIndex = i;
            }
            else if (directMlIndex < 0 && orderedProviders[i] == ExecutionProviderKind.DirectMl)
            {
                directMlIndex = i;
            }
        }

        if (cpuIndex >= 0 && directMlIndex >= 0 && cpuIndex < directMlIndex)
        {
            return orderedProviders;
        }

        var reordered = orderedProviders
            .Where(static provider => provider != ExecutionProviderKind.Cpu)
            .ToList();
        int targetIndex = reordered.IndexOf(ExecutionProviderKind.DirectMl);
        reordered.Insert(targetIndex, ExecutionProviderKind.Cpu);
        return reordered;
    }

    public static bool ShouldPreferCpuOverDirectMl(HardwareProfile hardwareProfile)
    {
        if (LooksLikeQualcommAdrenoGpu(hardwareProfile.GpuDescription))
        {
            return true;
        }

        return hardwareProfile.Devices?.Any(static device =>
            LooksLikeQualcommAdrenoGpu(device.VendorName) ||
            LooksLikeQualcommAdrenoGpu(device.AdapterDescription)) == true;
    }

    internal static bool LooksLikeQualcommAdrenoGpu(string? description) =>
        !string.IsNullOrWhiteSpace(description) &&
        (description.Contains("Qualcomm", StringComparison.OrdinalIgnoreCase) ||
         description.Contains("Adreno", StringComparison.OrdinalIgnoreCase));
}
