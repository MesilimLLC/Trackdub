using Trackdub.Domain;
using Trackdub.Inference.Runtime.ModelManifest;

namespace Trackdub.Inference.Runtime.Planning;

public sealed record StageRuntimeRequirements(
    RuntimeStage Stage,
    ModelTask RequiredTask,
    IReadOnlyList<string> PreferredModelAliases,
    IReadOnlyList<ExecutionProviderKind> AllowedProvidersThisMilestone,
    IReadOnlyList<string> PreferredGpuVariants,
    IReadOnlyList<string> PreferredCpuVariants,
    IReadOnlyDictionary<string, IReadOnlyList<ExecutionProviderKind>>? AllowedProvidersByEngineFamily = null,
    IReadOnlyList<string>? AllowedEngineFamilies = null,
    IReadOnlyList<string>? RequiredCapabilities = null,
    bool PreferTopRankedModelUntilReady = false,
    IReadOnlyList<string>? NvidiaOnlyAutomaticEngineFamilies = null,
    IReadOnlyList<string>? AmdOnlyAutomaticEngineFamilies = null,
    bool AllowExplicitEngineFamilyOverride = true);

internal static class Milestone5PlanningPolicy
{
    /// <summary>Registered providers in default probe order; what a stage may use unless it says otherwise.</summary>
    public static IReadOnlyList<ExecutionProviderKind> OnnxProvidersThisMilestone =>
        RuntimePolicyRegistry.Default.DefaultProviderOrder;

    /// <summary>Every provider the planner may select.</summary>
    public static IReadOnlyList<ExecutionProviderKind> SupportedProvidersThisMilestone =>
        RuntimePolicyRegistry.Default.SupportedProviders;

    /// <summary>
    /// True when <paramref name="provider"/> is eligible for automatic selection on the current
    /// platform. Explicit pins bypass this filter.
    /// </summary>
    public static bool IsAutomaticProviderForPlatform(ExecutionProviderKind provider, bool isWindows) =>
        RuntimePolicyRegistry.Default.IsAutomaticProviderForPlatform(provider, isWindows);

    /// <summary>
    /// True when loading the pairing terminates the host process, which no smoke test can report.
    /// Explicit pins do not bypass this.
    /// </summary>
    public static bool IsHostFatalPairing(string? engineFamily, ExecutionProviderKind provider, bool isWindows) =>
        RuntimePolicyRegistry.Default.IsHostFatalPairing(engineFamily, provider, isWindows);
}

internal static class StageRuntimeRequirementsCatalog
{
    // Unlike PreferDirectMl this leaves every other provider where it was, so vendor routes and
    // CUDA still outrank DirectML. MIGraphX moves with the TensorRT providers to stay behind them.
    internal static IReadOnlyList<ExecutionProviderKind> TensorRtAfterDirectMl(
        IReadOnlyList<ExecutionProviderKind> providers)
    {
        static bool MovesBehindDirectMl(ExecutionProviderKind provider) => provider is
            ExecutionProviderKind.TensorRTRtx or ExecutionProviderKind.TensorRt or ExecutionProviderKind.Migraphx;

        List<ExecutionProviderKind> ordered = [.. providers.Where(static p => !MovesBehindDirectMl(p))];
        int directMlIndex = ordered.IndexOf(ExecutionProviderKind.DirectMl);
        if (directMlIndex < 0)
        {
            throw new InvalidOperationException(
                $"{nameof(TensorRtAfterDirectMl)} requires {nameof(ExecutionProviderKind.DirectMl)} in the provider list.");
        }

        ordered.InsertRange(directMlIndex + 1, providers.Where(MovesBehindDirectMl));
        return ordered;
    }

    public static IReadOnlyDictionary<RuntimeStage, StageRuntimeRequirements> All =>
        RuntimePolicyRegistry.Default.StageRequirements;
}
