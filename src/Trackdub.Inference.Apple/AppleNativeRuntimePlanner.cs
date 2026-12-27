using Trackdub.Domain;
using Trackdub.Inference.Runtime.Planning;

namespace Trackdub.Inference.Apple;

/// <summary>Resolves explicit Apple model selections before the manifest-based planner.</summary>
public sealed class AppleNativeRuntimePlanner(IRuntimePlanner manifestPlanner, IAppleWorkerClient worker) : IRuntimePlanner
{
    public async Task<StageRuntimePlan> PlanAsync(
        StageRuntimePlanningRequest request,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(request);
        cancellationToken.ThrowIfCancellationRequested();

        string? alias = request.NormalizedPreferredModelAlias;
        bool speech = request.Stage == RuntimeStage.Asr && Matches(
            alias, AppleWorkerConstants.SpeechAnalyzerEngineFamily, AppleWorkerConstants.SpeechAnalyzerModelId);
        bool diarization = request.Stage == RuntimeStage.Diarization && Matches(
            alias, AppleWorkerConstants.FluidAudioEngineFamily, AppleWorkerConstants.FluidAudioModelId,
            AppleWorkerConstants.FluidAudioModelRepo);
        if (!speech && !diarization)
        {
            return await manifestPlanner.PlanAsync(request, cancellationToken).ConfigureAwait(false);
        }

        var plan = new StageRuntimePlan
        {
            Stage = request.Stage,
            Status = StageRuntimePlanStatus.Blocked,
            BackendId = RuntimeBackendIds.AppleNative,
            ModelId = speech ? AppleWorkerConstants.SpeechAnalyzerModelId : AppleWorkerConstants.FluidAudioModelId,
            ModelAlias = alias,
            EngineFamily = speech ? AppleWorkerConstants.SpeechAnalyzerEngineFamily : AppleWorkerConstants.FluidAudioEngineFamily,
            RequestedAcceleration = RuntimeAccelerationKind.Automatic,
        };

        if (diarization && !FluidAudioModelSpec.IsCommercialAllowed)
        {
            return Block(plan, RuntimePlanFallbackCode.CommercialSafeExcluded,
                "FluidAudio diarization is unavailable in the product pipeline until its Core ML bundle licenses are verified.");
        }

        if (request.RequirePreferredExecutionProvider && request.PreferredExecutionProvider is not null)
        {
            return Block(plan, RuntimePlanFallbackCode.ProviderUnavailable,
                "Apple native models do not use an ONNX execution provider. Remove the required provider to use this model.");
        }

        if (!worker.IsWorkerAvailable)
        {
            return Block(plan, RuntimePlanFallbackCode.ProviderUnavailable,
                "The Apple inference worker is unavailable. Use a supported macOS host with the Trackdub Apple worker installed.");
        }

        string locale = SpeechAnalyzerAudioTranscriptionEngine.NormalizeLocale(request.SourceLanguage);
        AppleWorkerResponse response = await worker.ProbeEngineAsync(
            plan.EngineFamily!, locale, cancellationToken: cancellationToken).ConfigureAwait(false);
        string? status = speech ? response.Probe?.Asset?.InstallStatus : response.Probe?.FluidAudioModels?.InstallStatus;
        plan = plan with { BackendVersion = response.WorkerVersion, ExecutionVerificationLevel = "Unverified" };
        if (response.Ok && response.Probe?.Available == true)
        {
            if (string.Equals(status, "installed", StringComparison.OrdinalIgnoreCase))
            {
                return plan with { Status = StageRuntimePlanStatus.Ready, ModelIntegrityStatus = RuntimeModelIntegrityStatus.Skipped };
            }

            if (status is "supported" or "downloading" or "not_installed" or "incomplete")
            {
                return plan with
                {
                    Status = StageRuntimePlanStatus.DownloadRequired,
                    Fallback = new RuntimePlanFallback(RuntimePlanFallbackCode.ModelNotCached,
                        $"The Apple asset for '{plan.ModelId}' ({locale}) must be installed by the Apple worker."),
                };
            }
        }

        return Block(plan, RuntimePlanFallbackCode.ProviderUnavailable,
            response.Error?.Message ?? response.Probe?.Reason ??
            $"The Apple model '{plan.ModelId}' is unavailable for '{locale}' (asset status: {status ?? "unknown"}).");
    }

    public void InvalidatePlanCache() => manifestPlanner.InvalidatePlanCache();

    private static StageRuntimePlan Block(StageRuntimePlan plan, RuntimePlanFallbackCode code, string detail) =>
        plan with { Fallback = new RuntimePlanFallback(code, detail) };

    private static bool Matches(string? alias, params string[] names) =>
        names.Contains(alias, StringComparer.OrdinalIgnoreCase);
}
