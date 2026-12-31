using Trackdub.Contracts;
using Trackdub.Domain;
using Trackdub.Inference.Ggml.AudioCpp;
using Trackdub.Inference.Ggml.SamAudio;
using Trackdub.Inference.Ggml.Whisper;
using Trackdub.Inference.Runtime.ModelManifest;
using Trackdub.Inference.Runtime.Planning;

namespace Trackdub.Inference.Ggml.Runtime;

/// <summary>
/// The one planning route of the GGML backend: the composite planner accepts a single contributor per backend.
/// </summary>
public sealed class GgmlRuntimePlanContributor : IRuntimeBackendPlanContributor
{
    private readonly WhisperCppRuntimePlanContributor whisperCpp;
    private readonly IRuntimePlanner manifestPlanner;
    private readonly BundledModelManifestRegistry manifestRegistry;
    private readonly IAudioCppVulkanReadinessProbe audioCppProbe;
    private readonly ISmokeVerdictStore? smokeVerdictStore;
    private readonly IHardwareProfileProvider? hardwareProfileProvider;

    public GgmlRuntimePlanContributor(
        IRuntimePlanner manifestPlanner,
        BundledModelManifestRegistry manifestRegistry,
        IWhisperCppVulkanReadinessProbe whisperCppProbe,
        IAudioCppVulkanReadinessProbe audioCppProbe,
        ISmokeVerdictStore? smokeVerdictStore = null,
        IHardwareProfileProvider? hardwareProfileProvider = null)
    {
        whisperCpp = new WhisperCppRuntimePlanContributor(
            manifestPlanner, manifestRegistry, whisperCppProbe, smokeVerdictStore, hardwareProfileProvider);
        this.manifestPlanner = manifestPlanner;
        this.manifestRegistry = manifestRegistry;
        this.audioCppProbe = audioCppProbe ?? throw new ArgumentNullException(nameof(audioCppProbe));
        this.smokeVerdictStore = smokeVerdictStore;
        this.hardwareProfileProvider = hardwareProfileProvider;
    }

    public string BackendId => RuntimeBackendIds.Ggml;

    public int Priority => whisperCpp.Priority;

    public async Task<StageRuntimePlan?> TryPlanAsync(
        StageRuntimePlanningRequest request,
        CancellationToken cancellationToken = default) =>
        await whisperCpp.TryPlanAsync(request, cancellationToken).ConfigureAwait(false) ??
        await TryPlanSamAudioAsync(request, cancellationToken).ConfigureAwait(false);

    // Unlike whisper.cpp, an unavailable SAM-Audio selection may still be substituted unless the request requires it,
    // so the claim is made only once the manifest planner has not moved to another family.
    private async Task<StageRuntimePlan?> TryPlanSamAudioAsync(
        StageRuntimePlanningRequest request,
        CancellationToken cancellationToken)
    {
        if (request.Stage is not RuntimeStage.Separation || !NamesSamAudioVulkan(request.NormalizedPreferredModelAlias))
        {
            return null;
        }

        StageRuntimePlan plan = await manifestPlanner.PlanAsync(request, cancellationToken).ConfigureAwait(false);
        if (plan.Status is StageRuntimePlanStatus.Ready or StageRuntimePlanStatus.Verified or StageRuntimePlanStatus.DownloadRequired &&
            !string.Equals(plan.EngineFamily, SamAudioVulkanStemSeparationEngine.EngineFamilyName, StringComparison.OrdinalIgnoreCase))
        {
            return null;
        }

        return await GgmlVulkanPlans.StampAsync(
            plan,
            audioCppProbe.TryReadInstalledVersion(),
            smokeVerdictStore,
            hardwareProfileProvider,
            cancellationToken).ConfigureAwait(false);
    }

    private bool NamesSamAudioVulkan(string? aliasOrModelId) =>
        aliasOrModelId is not null &&
        manifestRegistry.Entries.FirstOrDefault(entry =>
                entry.ModelId.Equals(aliasOrModelId, StringComparison.OrdinalIgnoreCase) ||
                entry.Aliases.Any(alias => alias.Equals(aliasOrModelId, StringComparison.OrdinalIgnoreCase)))
            ?.EngineFamily.Equals(SamAudioVulkanStemSeparationEngine.EngineFamilyName, StringComparison.OrdinalIgnoreCase) == true;
}
