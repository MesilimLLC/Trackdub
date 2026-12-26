using Trackdub.Domain;
using Trackdub.Inference.Runtime.ModelManifest;

namespace Trackdub.Inference.Runtime.Planning;

public interface IRuntimeEngineFamilyPolicyContributor
{
    string BackendId { get; }

    int Priority { get; }

    IReadOnlyDictionary<RuntimeStage, StageRuntimeRequirements> GetStageRequirements(
        IReadOnlyList<ExecutionProviderKind> defaultProviderOrder);

    IReadOnlyList<ExecutionProviderKind>? TryAugmentAllowedProviders(
        BundledModelManifestEntry entry,
        HardwareProfile? hardwareProfile,
        ExecutionProviderKind? preferredExecutionProvider,
        IReadOnlyList<ExecutionProviderKind> currentAllowed) => null;

    bool ExcludeProviderForAutomaticSelection(
        BundledModelManifestEntry entry,
        ExecutionProviderKind provider,
        HardwareProfile hardwareProfile,
        ExecutionProviderKind? preferredExecutionProvider) => false;

    int GetProviderPriorityAdjustment(
        BundledModelManifestEntry entry,
        ExecutionProviderKind provider,
        HardwareProfile hardwareProfile) => 0;
}
