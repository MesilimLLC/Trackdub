using Trackdub.Domain;
using Trackdub.Inference.Runtime.Planning;

namespace Trackdub.Inference.Apple;

/// <summary>
/// Registers Apple native engine-family policy metadata through neutral contributor seams
/// without altering ONNX automatic stage selection (automatic selection requires controlled-matrix evidence).
/// </summary>
public sealed class AppleNativeEngineFamilyPolicyContributor : IRuntimeEngineFamilyPolicyContributor
{
    public static AppleNativeEngineFamilyPolicyContributor Instance { get; } = new();

    public string BackendId => RuntimeBackendIds.AppleNative;

    public int Priority => 200;

    public IReadOnlyDictionary<RuntimeStage, StageRuntimeRequirements> GetStageRequirements(
        IReadOnlyList<ExecutionProviderKind> defaultProviderOrder) =>
        new Dictionary<RuntimeStage, StageRuntimeRequirements>();
}
