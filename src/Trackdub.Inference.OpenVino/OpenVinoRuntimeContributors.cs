using Trackdub.Domain;
using Trackdub.Inference.Runtime.Planning;

namespace Trackdub.Inference.OpenVino;

public sealed class OpenVinoEngineFamilyPolicyContributor : IRuntimeEngineFamilyPolicyContributor
{
    public string BackendId => OpenVinoRuntimePlanContributor.Id;
    public int Priority => 300;

    public IReadOnlyDictionary<RuntimeStage, StageRuntimeRequirements> GetStageRequirements(
        IReadOnlyList<ExecutionProviderKind> defaultProviderOrder) =>
        new Dictionary<RuntimeStage, StageRuntimeRequirements>();
}

public sealed class OpenVinoModelArtifactContributor(OpenVinoRuntimePlanContributor planner) : IRuntimeModelArtifactContributor
{
    public string BackendId => planner.BackendId;
    public int Priority => planner.Priority;

    public async Task<IReadOnlyList<RuntimeModelArtifactDescriptor>> GetArtifactsAsync(
        CancellationToken cancellationToken = default)
    {
        var model = OpenVinoWhisperModel.Pinned;
        StageRuntimePlan? plan = await planner.TryPlanAsync(
            new StageRuntimePlanningRequest(RuntimeStage.Asr, OpenVinoRuntimePlanContributor.WhisperAlias),
            cancellationToken).ConfigureAwait(false);
        return [new RuntimeModelArtifactDescriptor(
            BackendId, model.ModelId, OpenVinoRuntimePlanContributor.WhisperFamily,
            RuntimeStage.Asr, RuntimeModelArtifactKind.FileBacked, model.Revision, Sha256: null,
            plan?.Status == StageRuntimePlanStatus.Ready, plan?.Fallback?.Detail,
            model.VerifiedFiles.Select(static file => file.Path).ToArray())];
    }
}
