using Trackdub.Contracts;
using Trackdub.Domain;
using Trackdub.Inference.Runtime.ModelManifest;
using Trackdub.Inference.Runtime.Planning;

namespace Trackdub.Inference.Ggml.Whisper;

/// <summary>
/// Claims only explicit whisper.cpp selections, delegates file/integrity/cache planning to the manifest planner,
/// and stamps the result as GGML-native. A claimed selection is terminal: it must not fall through to an ONNX ASR
/// model when the native runtime is unavailable.
/// </summary>
public sealed class WhisperCppRuntimePlanContributor : IRuntimeBackendPlanContributor
{
    private readonly IRuntimePlanner manifestPlanner;
    private readonly BundledModelManifestRegistry manifestRegistry;
    private readonly IWhisperCppVulkanReadinessProbe readinessProbe;
    private readonly ISmokeVerdictStore? smokeVerdictStore;
    private readonly IHardwareProfileProvider? hardwareProfileProvider;

    public WhisperCppRuntimePlanContributor(
        IRuntimePlanner manifestPlanner,
        BundledModelManifestRegistry manifestRegistry,
        IWhisperCppVulkanReadinessProbe readinessProbe,
        ISmokeVerdictStore? smokeVerdictStore = null,
        IHardwareProfileProvider? hardwareProfileProvider = null)
    {
        this.manifestPlanner = manifestPlanner ?? throw new ArgumentNullException(nameof(manifestPlanner));
        this.manifestRegistry = manifestRegistry ?? throw new ArgumentNullException(nameof(manifestRegistry));
        this.readinessProbe = readinessProbe ?? throw new ArgumentNullException(nameof(readinessProbe));
        this.smokeVerdictStore = smokeVerdictStore;
        this.hardwareProfileProvider = hardwareProfileProvider;
    }

    public string BackendId => RuntimeBackendIds.Ggml;

    public int Priority => 250;

    public async Task<StageRuntimePlan?> TryPlanAsync(
        StageRuntimePlanningRequest request,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(request);
        if (FindOwnedEntry(request) is not { } entry)
        {
            return null;
        }

        if (request.RequirePreferredExecutionProvider &&
            request.PreferredExecutionProvider is not null and not ExecutionProviderKind.Vulkan)
        {
            return Blocked(
                request,
                $"Model family '{WhisperCppAudioTranscriptionEngine.EngineFamilyName}' supports only " +
                $"{ExecutionProviderKind.Vulkan}; required execution provider {request.PreferredExecutionProvider} cannot be used.",
                entry: entry);
        }

        ExecutionProviderAvailability nativeAvailability = readinessProbe.Probe();
        if (!nativeAvailability.IsAvailable)
        {
            return Blocked(
                request,
                nativeAvailability.Detail ?? "The whisper.cpp Vulkan runtime is not available.",
                RuntimePlanFallbackCode.ProviderUnavailable,
                entry);
        }

        // An explicit whisper.cpp alias is terminal for this backend. Forcing the alias constraint here keeps the
        // generic planner's ranked ONNX entries from becoming an implicit fallback when the native lane is blocked.
        StageRuntimePlanningRequest terminalRequest = request.NormalizedPreferredModelAlias is null
            ? request
            : request with { RequirePreferredModelAlias = true };
        StageRuntimePlan plan = await manifestPlanner.PlanAsync(terminalRequest, cancellationToken).ConfigureAwait(false);
        if (SelectsAnotherFamily(plan))
        {
            return Blocked(
                request,
                $"The explicit '{WhisperCppAudioTranscriptionEngine.EngineFamilyName}' selection could not be planned; " +
                "Trackdub will not substitute another ASR model family for it.",
                entry: entry);
        }

        return await ApplyPersistedVerdictAsync(Stamp(plan), cancellationToken).ConfigureAwait(false);
    }

    private async Task<StageRuntimePlan> ApplyPersistedVerdictAsync(
        StageRuntimePlan plan,
        CancellationToken cancellationToken)
    {
        // RuntimePlanner's legacy ONNX-shaped Vulkan verdict is not evidence for this backend.
        StageRuntimePlan normalized = plan.Status is StageRuntimePlanStatus.Verified
            ? plan with { Status = StageRuntimePlanStatus.Ready }
            : plan;
        if (!normalized.IsRunnable() ||
            smokeVerdictStore is null ||
            hardwareProfileProvider is null ||
            string.IsNullOrWhiteSpace(normalized.ModelRevisionHash) ||
            string.IsNullOrWhiteSpace(normalized.BackendVersion))
        {
            return normalized;
        }

        HardwareProfile hardwareProfile = await hardwareProfileProvider
            .GetCurrentAsync(cancellationToken)
            .ConfigureAwait(false);
        SmokeVerdictKey? key = WhisperCppSmokeVerdicts.TryCreateKey(
            normalized.ModelRevisionHash,
            hardwareProfile,
            normalized.BackendVersion);
        return key is not null && smokeVerdictStore.IsVerified(key)
            ? normalized with { Status = StageRuntimePlanStatus.Verified }
            : normalized;
    }

    private BundledModelManifestEntry? FindOwnedEntry(StageRuntimePlanningRequest request)
    {
        if (request.Stage is not RuntimeStage.Asr || request.NormalizedPreferredModelAlias is not string alias)
        {
            return null;
        }

        BundledModelManifestEntry? entry = FindEntry(alias);
        return entry?.EngineFamily.Equals(
            WhisperCppAudioTranscriptionEngine.EngineFamilyName,
            StringComparison.OrdinalIgnoreCase) == true
            ? entry
            : null;
    }

    private BundledModelManifestEntry? FindEntry(string aliasOrModelId) =>
        manifestRegistry.Entries.FirstOrDefault(entry =>
            entry.ModelId.Equals(aliasOrModelId, StringComparison.OrdinalIgnoreCase) ||
            entry.Aliases.Any(alias => alias.Equals(aliasOrModelId, StringComparison.OrdinalIgnoreCase)));

    private static bool SelectsAnotherFamily(StageRuntimePlan plan) =>
        plan.Status is StageRuntimePlanStatus.Ready or StageRuntimePlanStatus.Verified or StageRuntimePlanStatus.DownloadRequired &&
        !string.Equals(plan.EngineFamily, WhisperCppAudioTranscriptionEngine.EngineFamilyName, StringComparison.OrdinalIgnoreCase);

    private StageRuntimePlan Stamp(StageRuntimePlan plan) =>
        plan with
        {
            BackendId = RuntimeBackendIds.Ggml,
            BackendVersion = readinessProbe.TryReadInstalledVersion(),
            RequestedAcceleration = RuntimeAccelerationKind.Gpu,
            PlannedAcceleration = plan.ExecutionProvider is ExecutionProviderKind.Vulkan
                ? RuntimeAccelerationKind.Gpu
                : plan.PlannedAcceleration,
            VerifiedAcceleration = null,
            ExecutionVerificationLevel = RuntimeExecutionVerificationLevels.SelectedProviderOnly,
        };

    private static StageRuntimePlan Blocked(
        StageRuntimePlanningRequest request,
        string detail,
        RuntimePlanFallbackCode code = RuntimePlanFallbackCode.NoCompatibleVariant,
        BundledModelManifestEntry? entry = null) =>
        new()
        {
            Stage = request.Stage,
            Status = StageRuntimePlanStatus.Blocked,
            BackendId = RuntimeBackendIds.Ggml,
            ModelId = entry?.ModelId,
            ModelAlias = request.NormalizedPreferredModelAlias,
            EngineFamily = entry?.EngineFamily ?? WhisperCppAudioTranscriptionEngine.EngineFamilyName,
            ExecutionProvider = ExecutionProviderKind.Vulkan,
            RequestedAcceleration = RuntimeAccelerationKind.Gpu,
            Fallback = new RuntimePlanFallback(code, detail),
            Warnings = [],
        };
}
