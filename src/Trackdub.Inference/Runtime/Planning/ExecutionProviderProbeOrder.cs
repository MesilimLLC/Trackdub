using Trackdub.Domain;

namespace Trackdub.Inference.Runtime.Planning;

/// <summary>
/// The planner's global provider probe order, best first, for callers that pick an EP for a
/// model outside any runtime stage (resident serving).
/// </summary>
public static class ExecutionProviderProbeOrder
{
    // AMDGPU is the promoted Windows AMD route (discovery reports it unavailable until the
    // catalog EP is installed and registered); MIGraphX stays available as an explicit legacy pin.
    public static IReadOnlyList<ExecutionProviderKind> Global =>
        RuntimePolicyRegistry.Default.DefaultProviderOrder;

    /// <summary>
    /// Discovered providers that this process can use for any model, in <see cref="Global"/>
    /// order. Excludes availability scoped to specific engine families, which is reachable only
    /// through another host (the inference worker) rather than an in-process session.
    /// </summary>
    public static IReadOnlyList<ExecutionProviderKind> InProcessAvailable(
        IEnumerable<ExecutionProviderAvailability> availability) =>
        InProcessAvailable(availability, RuntimePolicyRegistry.Default);

    public static IReadOnlyList<ExecutionProviderKind> InProcessAvailable(
        IEnumerable<ExecutionProviderAvailability> availability,
        RuntimePolicyRegistry policyRegistry)
    {
        ArgumentNullException.ThrowIfNull(availability);
        ArgumentNullException.ThrowIfNull(policyRegistry);

        HashSet<ExecutionProviderKind> usable = availability
            .Where(static item => item.IsAvailable && item.EngineFamilies is null)
            .Select(static item => item.Provider)
            .ToHashSet();
        bool isWindows = OperatingSystem.IsWindows();
        return policyRegistry.DefaultProviderOrder
            .Where(usable.Contains)
            .Where(provider => policyRegistry.IsAutomaticProviderForPlatform(provider, isWindows))
            .ToList();
    }
}
