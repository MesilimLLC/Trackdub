using System.Collections.Concurrent;
using Trackdub.Domain;
using Trackdub.Inference.Runtime.ModelManifest;
using Trackdub.Inference.Runtime.Planning;

namespace Trackdub.Inference.Apple;

/// <summary>
/// Resolves explicit Apple model selections before the manifest-based planner. The Apple route is chosen
/// from the bundled model manifest entry (engine family + task), never from alias strings, and the entry's
/// license / commercial-safe metadata gates every Apple model.
/// </summary>
public sealed class AppleNativeRuntimePlanner : IRuntimePlanner
{
    /// <summary>How long a worker probe result is reused before the worker is probed again.</summary>
    public static readonly TimeSpan DefaultProbeCacheTtl = TimeSpan.FromSeconds(30);

    private readonly IRuntimePlanner manifestPlanner;
    private readonly IAppleWorkerClient worker;
    private readonly BundledModelManifestRegistry manifestRegistry;
    private readonly TimeProvider timeProvider;
    private readonly TimeSpan probeCacheTtl;
    private readonly ConcurrentDictionary<(string EngineFamily, string Locale), CachedProbe> probeCache = new();

    public AppleNativeRuntimePlanner(
        IRuntimePlanner manifestPlanner,
        IAppleWorkerClient worker,
        BundledModelManifestRegistry manifestRegistry,
        TimeProvider? timeProvider = null,
        TimeSpan? probeCacheTtl = null)
    {
        this.manifestPlanner = manifestPlanner ?? throw new ArgumentNullException(nameof(manifestPlanner));
        this.worker = worker ?? throw new ArgumentNullException(nameof(worker));
        this.manifestRegistry = manifestRegistry ?? throw new ArgumentNullException(nameof(manifestRegistry));
        this.timeProvider = timeProvider ?? TimeProvider.System;
        this.probeCacheTtl = probeCacheTtl ?? DefaultProbeCacheTtl;
    }

    public async Task<StageRuntimePlan> PlanAsync(
        StageRuntimePlanningRequest request,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(request);
        cancellationToken.ThrowIfCancellationRequested();

        string? alias = request.NormalizedPreferredModelAlias;
        BundledModelManifestEntry? entry = ResolveAppleEntry(request.Stage, alias);
        if (entry is null)
        {
            return await manifestPlanner.PlanAsync(request, cancellationToken).ConfigureAwait(false);
        }

        var plan = new StageRuntimePlan
        {
            Stage = request.Stage,
            Status = StageRuntimePlanStatus.Blocked,
            BackendId = RuntimeBackendIds.AppleNative,
            ModelId = entry.ModelId,
            ModelAlias = alias,
            EngineFamily = entry.EngineFamily,
            RequestedAcceleration = RuntimeAccelerationKind.Automatic,
        };

        if (EvaluateLicense(entry) is { } licenseBlock)
        {
            return Block(plan, RuntimePlanFallbackCode.CommercialSafeExcluded, licenseBlock);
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

        // SpeechAnalyzer has no language detection: silently mapping an omitted or "auto" source
        // language to en_US would transcribe non-English audio with the English asset.
        if (request.Stage == RuntimeStage.Asr &&
            (string.IsNullOrWhiteSpace(request.SourceLanguage) ||
             string.Equals(request.SourceLanguage.Trim(), "auto", StringComparison.OrdinalIgnoreCase)))
        {
            return Block(plan, RuntimePlanFallbackCode.UnsupportedLanguagePair,
                "Apple SpeechAnalyzer cannot detect the source language. Pass an explicit source language (for example --source-language en).");
        }

        string locale = SpeechAnalyzerAudioTranscriptionEngine.NormalizeLocale(request.SourceLanguage);
        AppleWorkerResponse response = await ProbeAsync(plan.EngineFamily!, locale, cancellationToken).ConfigureAwait(false);
        bool speech = request.Stage == RuntimeStage.Asr;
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

    public void InvalidatePlanCache()
    {
        probeCache.Clear();
        manifestPlanner.InvalidatePlanCache();
    }

    /// <summary>
    /// Returns a block reason when the manifest entry's license or commercial-safe metadata does not allow
    /// the model in the product pipeline; null when the model may be planned. Unknown license is unsafe.
    /// </summary>
    internal static string? EvaluateLicense(BundledModelManifestEntry entry)
    {
        if (string.Equals(entry.License, "unknown", StringComparison.OrdinalIgnoreCase))
        {
            return $"'{entry.ModelId}' is blocked: its license is unknown in the bundled model manifest, and unknown license is treated as unsafe.";
        }

        if (!entry.CommercialAllowed || entry.Lane == ModelLane.NonCommercial)
        {
            return $"'{entry.ModelId}' is unavailable in the product pipeline: the bundled model manifest does not allow commercial use (license: {entry.License}).";
        }

        if (string.Equals(entry.EngineFamily, AppleWorkerConstants.FluidAudioEngineFamily, StringComparison.OrdinalIgnoreCase) &&
            !FluidAudioModelSpec.IsCommercialAllowed)
        {
            return "FluidAudio diarization is unavailable in the product pipeline until its Core ML bundle licenses are verified.";
        }

        return null;
    }

    private BundledModelManifestEntry? ResolveAppleEntry(RuntimeStage stage, string? alias)
    {
        if (string.IsNullOrWhiteSpace(alias))
        {
            return null;
        }

        BundledModelManifestResolution? resolution;
        try
        {
            if (!manifestRegistry.TryResolve(alias, out resolution) || resolution is null)
            {
                return null;
            }
        }
        catch (FileNotFoundException)
        {
            return null;
        }

        BundledModelManifestEntry entry = resolution.Entry;
        string? requiredFamily = stage switch
        {
            RuntimeStage.Asr => AppleWorkerConstants.SpeechAnalyzerEngineFamily,
            RuntimeStage.Diarization => AppleWorkerConstants.FluidAudioEngineFamily,
            _ => null,
        };

        return requiredFamily is not null &&
            string.Equals(entry.EngineFamily, requiredFamily, StringComparison.OrdinalIgnoreCase)
            ? entry
            : null;
    }

    private async Task<AppleWorkerResponse> ProbeAsync(
        string engineFamily,
        string locale,
        CancellationToken cancellationToken)
    {
        var key = (engineFamily.ToLowerInvariant(), locale.ToLowerInvariant());
        DateTimeOffset now = timeProvider.GetUtcNow();
        if (probeCache.TryGetValue(key, out CachedProbe? cached) && now - cached.CapturedAt < probeCacheTtl)
        {
            return cached.Response;
        }

        AppleWorkerResponse response = await worker.ProbeEngineAsync(
            engineFamily, locale, cancellationToken: cancellationToken).ConfigureAwait(false);
        if (response.Ok && response.Probe is not null)
        {
            probeCache[key] = new CachedProbe(response, now);
        }
        else
        {
            probeCache.TryRemove(key, out _);
        }

        return response;
    }

    private static StageRuntimePlan Block(StageRuntimePlan plan, RuntimePlanFallbackCode code, string detail) =>
        plan with { Fallback = new RuntimePlanFallback(code, detail) };

    private sealed record CachedProbe(AppleWorkerResponse Response, DateTimeOffset CapturedAt);
}
