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
public sealed class AppleNativeRuntimePlanContributor : IRuntimeBackendPlanContributor
{
    /// <summary>How long a worker probe result is reused before the worker is probed again.</summary>
    public static readonly TimeSpan DefaultProbeCacheTtl = TimeSpan.FromSeconds(30);

    private readonly IAppleWorkerClient worker;
    private readonly BundledModelManifestRegistry manifestRegistry;
    private readonly TimeProvider timeProvider;
    private readonly TimeSpan probeCacheTtl;
    private readonly ConcurrentDictionary<(string EngineFamily, string Locale, string Variant), CachedProbe> probeCache = new();

    public AppleNativeRuntimePlanContributor(
        IAppleWorkerClient worker,
        BundledModelManifestRegistry manifestRegistry,
        TimeProvider? timeProvider = null,
        TimeSpan? probeCacheTtl = null)
    {
        this.worker = worker ?? throw new ArgumentNullException(nameof(worker));
        this.manifestRegistry = manifestRegistry ?? throw new ArgumentNullException(nameof(manifestRegistry));
        this.timeProvider = timeProvider ?? TimeProvider.System;
        this.probeCacheTtl = probeCacheTtl ?? DefaultProbeCacheTtl;
    }

    public string BackendId => RuntimeBackendIds.AppleNative;
    public int Priority => 200;

    public async Task<StageRuntimePlan?> TryPlanAsync(
        StageRuntimePlanningRequest request,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(request);
        cancellationToken.ThrowIfCancellationRequested();

        string? alias = request.NormalizedPreferredModelAlias;
        BundledModelManifestEntry? entry = ResolveAppleEntry(request.Stage, alias);
        if (entry is null)
        {
            return null;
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

        if (EvaluateStageMetadata(entry, request.Stage) is { } metadataBlock)
        {
            return Block(plan, RuntimePlanFallbackCode.NoCompatibleVariant, metadataBlock);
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
                "Apple native ASR requires an explicit source language (for example --source-language en).");
        }

        if (request.Stage == RuntimeStage.Asr && !DeclaresLanguage(entry.LanguageCoverage.SourceLanguages, request.SourceLanguage!))
        {
            return Block(plan, RuntimePlanFallbackCode.UnsupportedLanguagePair,
                $"'{entry.ModelId}' does not declare source language '{request.SourceLanguage}' in the bundled model manifest.");
        }

        string? language = request.SourceLanguage;
        if (entry.EngineFamily.Equals(AppleWorkerConstants.FluidAudioKokoroEngineFamily, StringComparison.OrdinalIgnoreCase))
        {
            language = request.TargetLanguage ?? request.SourceLanguage;
            if (string.IsNullOrWhiteSpace(language) || !DeclaresLanguage(entry.LanguageCoverage.TargetLanguages, language))
            {
                return Block(plan, RuntimePlanFallbackCode.UnsupportedLanguagePair,
                    $"'{entry.ModelId}' does not declare target language '{language}' in the bundled model manifest.");
            }
        }

        if (entry.EngineFamily.Equals(AppleWorkerConstants.WhisperKitEngineFamily, StringComparison.OrdinalIgnoreCase))
        {
            string? requestedVariant = request.NormalizedPreferredModelVariantAlias;
            if (requestedVariant is null && !string.Equals(alias, entry.ModelId, StringComparison.OrdinalIgnoreCase) &&
                !string.Equals(alias, AppleWorkerConstants.WhisperKitEngineFamily, StringComparison.OrdinalIgnoreCase))
            {
                requestedVariant = alias;
            }

            string variant = AppleNativeNextWaveModelSpecs.ResolveWhisperKitVariant(requestedVariant);
            if (variant is not (AppleWorkerConstants.WhisperKitDefaultQuantizedTurboVariant or
                AppleWorkerConstants.WhisperKitTurbo954MbVariant or AppleWorkerConstants.WhisperKitBaseVariant or
                AppleWorkerConstants.WhisperKitSmallVariant))
            {
                return Block(plan, RuntimePlanFallbackCode.NoCompatibleVariant,
                    $"WhisperKit variant '{variant}' is not in the supported product selection.");
            }

            plan = plan with { Variant = variant };
        }

        string locale = SpeechAnalyzerAudioTranscriptionEngine.NormalizeLocale(language);
        AppleWorkerResponse response = await ProbeAsync(plan.EngineFamily!, locale, plan.Variant, cancellationToken).ConfigureAwait(false);
        bool speech = string.Equals(entry.EngineFamily, AppleWorkerConstants.SpeechAnalyzerEngineFamily, StringComparison.OrdinalIgnoreCase);
        string? status = speech ? response.Probe?.Asset?.InstallStatus : response.Probe?.FluidAudioModels?.InstallStatus;
        plan = plan with { BackendVersion = response.WorkerVersion, ExecutionVerificationLevel = "Unverified" };
        if (response.Ok && response.Probe?.Available == true)
        {
            if (string.Equals(status, "installed", StringComparison.OrdinalIgnoreCase))
            {
                if (request.Stage == RuntimeStage.Diarization)
                {
                    if (!MatchesPinnedFluidAudioFiles(entry, response.Probe.FluidAudioModels))
                    {
                        return Block(plan, RuntimePlanFallbackCode.ModelIntegrityMismatch,
                            "Installed FluidAudio bundles do not match the manifest's licensed, pinned artifact hashes.");
                    }

                    return plan with { Status = StageRuntimePlanStatus.Ready, ModelIntegrityStatus = RuntimeModelIntegrityStatus.Verified };
                }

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

        if (!entry.CommercialSafeMode)
        {
            return $"'{entry.ModelId}' is unavailable in the product pipeline: commercial use is not verified and the manifest has no accepted risk decision.";
        }

        if (string.Equals(entry.EngineFamily, AppleWorkerConstants.FluidAudioEngineFamily, StringComparison.OrdinalIgnoreCase) &&
            !FluidAudioModelSpec.IsCommercialAllowed)
        {
            return "FluidAudio diarization is unavailable in the product pipeline until its Core ML bundle licenses are verified.";
        }

        return null;
    }

    internal static bool MatchesPinnedFluidAudioFiles(BundledModelManifestEntry entry, AppleFluidAudioModelMetadata? metadata)
    {
        if (metadata is null || !string.Equals(metadata.ModelRevision, entry.Revision, StringComparison.Ordinal) ||
            entry.DownloadFileHashes.Count == 0)
        {
            return false;
        }

        var actual = new Dictionary<string, string>(StringComparer.Ordinal);
        foreach (AppleFluidAudioModelBundlePayload bundle in metadata.Bundles)
        {
            if (FluidAudioModelSpec.IsExcludedModelPath(bundle.BundleName) || bundle.FileCount != bundle.Files.Count)
            {
                return false;
            }

            foreach (AppleFluidAudioBundleFilePayload file in bundle.Files)
            {
                string normalizedPath = file.Path.Replace('\\', '/');
                string prefix = bundle.BundlePath.Replace('\\', '/').TrimEnd('/') + "/";
                if (!normalizedPath.StartsWith(prefix, StringComparison.Ordinal) || string.IsNullOrWhiteSpace(file.Sha256))
                {
                    return false;
                }

                string key = bundle.BundleName + "/" + normalizedPath[prefix.Length..];
                if (!actual.TryAdd(key, file.Sha256))
                {
                    return false;
                }
            }
        }

        // NOTICE.md is pinned for download and license evidence. The worker probe reports
        // Core ML bundle files only, and validates the notice separately before install.
        KeyValuePair<string, string>[] expectedBundleFiles = entry.DownloadFileHashes
            .Where(static expected => expected.Key.Replace('\\', '/').Contains('/'))
            .ToArray();
        return expectedBundleFiles.Length > 0 &&
            actual.Count == expectedBundleFiles.Length &&
            expectedBundleFiles.All(expected =>
                actual.TryGetValue(expected.Key.Replace('\\', '/'), out string? hash) &&
                string.Equals(hash, expected.Value, StringComparison.Ordinal));
    }

    internal static string? EvaluateStageMetadata(BundledModelManifestEntry entry, RuntimeStage stage)
    {
        (string? task, string? capability) = stage switch
        {
            RuntimeStage.Asr => ("asr", "asr"),
            RuntimeStage.Diarization => ("diarization", "speaker-diarization"),
            RuntimeStage.Translation => ("translation", "translation"),
            RuntimeStage.Tts => ("tts", "tts"),
            _ => (null, null),
        };
        if (task is null || capability is null)
        {
            // Unrecognized stage: do not silently block it here. ResolveAppleEntry already gates
            // which stages reach this method, so an unrecognized stage falls through to the other
            // eligibility checks rather than being incorrectly rejected by a missing task/capability.
            return null;
        }
        return string.Equals(entry.Task, task, StringComparison.OrdinalIgnoreCase) &&
            entry.Capabilities.Contains(capability, StringComparer.OrdinalIgnoreCase)
            ? null
            : $"'{entry.ModelId}' does not declare the required task and capability for {stage} in the bundled model manifest.";
    }

    private static bool DeclaresLanguage(IReadOnlyList<string> languages, string language)
    {
        string normalized = language.Trim().Replace('_', '-');
        // A base language authorizes a locale in that language, while a regional entry does
        // not authorize a different region. The worker must still confirm the actual locale.
        return languages.Any(candidate =>
        {
            string declared = candidate.Replace('_', '-');
            return normalized.Equals(declared, StringComparison.OrdinalIgnoreCase) ||
                (!declared.Contains('-') && normalized.StartsWith(declared + "-", StringComparison.OrdinalIgnoreCase));
        });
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
        string family = entry.EngineFamily.ToLowerInvariant();
        bool matchingFamily = stage switch
        {
            RuntimeStage.Asr => family is AppleWorkerConstants.SpeechAnalyzerEngineFamily or
                AppleWorkerConstants.FluidAudioParakeetEngineFamily or AppleWorkerConstants.WhisperKitEngineFamily,
            RuntimeStage.Translation => family == AppleWorkerConstants.MlxQwen3TranslationEngineFamily,
            RuntimeStage.Tts => family is AppleWorkerConstants.MlxQwen3TtsEngineFamily or AppleWorkerConstants.FluidAudioKokoroEngineFamily,
            RuntimeStage.Diarization => family == AppleWorkerConstants.FluidAudioEngineFamily,
            _ => false,
        };

        return matchingFamily ? entry : null;
    }

    private async Task<AppleWorkerResponse> ProbeAsync(
        string engineFamily,
        string locale,
        string? variant,
        CancellationToken cancellationToken)
    {
        var key = (engineFamily.ToLowerInvariant(), locale.ToLowerInvariant(), variant ?? string.Empty);
        DateTimeOffset now = timeProvider.GetUtcNow();
        if (probeCache.TryGetValue(key, out CachedProbe? cached) && now - cached.CapturedAt < probeCacheTtl)
        {
            return cached.Response;
        }

        AppleWorkerResponse response = await worker.ProbeEngineVariantAsync(
            engineFamily, modelVariant: variant, locale: locale, cancellationToken: cancellationToken).ConfigureAwait(false);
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
