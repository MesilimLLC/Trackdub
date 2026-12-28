using System.Collections.Concurrent;
using Trackdub.Contracts.Pipeline;
using Trackdub.Domain;
using Trackdub.Inference.Pipelines.Translation;
using Trackdub.Inference.Runtime.ModelManifest;

namespace Trackdub.Inference.Apple;

/// <summary>
/// Contributes Apple-native MLX translation routes to the composite translation router. Only explicit
/// model aliases that resolve to a bundled manifest entry whose engine family is an Apple translation
/// family are claimed; automatic routing and ONNX aliases are left to the ONNX contributor. Asset
/// readiness comes from a live worker probe, so an uninstalled asset reports DownloadRequired (selectable)
/// instead of a ready route, and an unavailable worker reports an explicit unavailable route - never a
/// silent fallback to a different model.
/// </summary>
public sealed class AppleNativeTranslationRouteContributor : ITranslationRouteContributor
{
    /// <summary>How long a worker probe result is reused before the worker is probed again.</summary>
    public static readonly TimeSpan DefaultProbeCacheTtl = TimeSpan.FromSeconds(30);

    private readonly IAppleWorkerClient worker;
    private readonly BundledModelManifestRegistry manifestRegistry;
    private readonly TimeProvider timeProvider;
    private readonly TimeSpan probeCacheTtl;
    private readonly ConcurrentDictionary<(string EngineFamily, string Locale), CachedProbe> probeCache = new();

    public AppleNativeTranslationRouteContributor(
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

    /// <summary>
    /// Apple translation models are explicit-alias only, so this contributor adds no automatic
    /// target-language options; the ONNX contributor owns the merged language list.
    /// </summary>
    public Task<IReadOnlyList<TranslationTargetLanguageOption>> GetSupportedTargetLanguagesAsync(
        string sourceLanguage,
        CancellationToken cancellationToken) =>
        Task.FromResult<IReadOnlyList<TranslationTargetLanguageOption>>([]);

    public async Task<TranslationRouteSelection> ResolveRouteAsync(
        string sourceLanguage,
        string targetLanguage,
        CancellationToken cancellationToken,
        string? preferredModelAlias = null)
    {
        ArgumentNullException.ThrowIfNull(sourceLanguage);
        ArgumentNullException.ThrowIfNull(targetLanguage);
        cancellationToken.ThrowIfCancellationRequested();

        if (string.IsNullOrWhiteSpace(preferredModelAlias))
        {
            return NoClaim(sourceLanguage, targetLanguage);
        }

        BundledModelManifestEntry? entry = ResolveAppleTranslationEntry(preferredModelAlias);
        if (entry is null)
        {
            return NoClaim(sourceLanguage, targetLanguage);
        }

        string alias = preferredModelAlias.Trim();

        // Fail closed on the same license gate the plan contributor applies: an entry with an
        // unknown or non-commercial license must never produce a usable route, even when the
        // worker reports the asset installed.
        if (AppleNativeRuntimePlanContributor.EvaluateLicense(entry) is { } licenseBlock)
        {
            return Unavailable(sourceLanguage, targetLanguage, alias, entry, licenseBlock);
        }

        if (AppleNativeRuntimePlanContributor.EvaluateStageMetadata(entry, RuntimeStage.Translation) is { } metadataBlock)
        {
            return Unavailable(sourceLanguage, targetLanguage, alias, entry, metadataBlock);
        }

        if (!worker.IsWorkerAvailable)
        {
            return Unavailable(sourceLanguage, targetLanguage, alias, entry,
                "The Apple inference worker is unavailable. Use a supported macOS host with the Trackdub Apple worker installed.");
        }

        string locale = SpeechAnalyzerAudioTranscriptionEngine.NormalizeLocale(sourceLanguage);
        AppleWorkerResponse response = await ProbeAsync(entry.EngineFamily, locale, cancellationToken).ConfigureAwait(false);
        string? status = response.Probe?.FluidAudioModels?.InstallStatus;
        if (response.Ok && response.Probe?.Available == true)
        {
            if (string.Equals(status, "installed", StringComparison.OrdinalIgnoreCase))
            {
                return new TranslationRouteSelection(
                    sourceLanguage,
                    targetLanguage,
                    TranslationRoutingKind.Direct,
                    IsAvailable: true,
                    ProviderName: RuntimeBackendIds.AppleNative,
                    RouteDetail: "Ready",
                    ModelId: entry.ModelId,
                    PreferredModelAlias: alias,
                    EngineFamily: entry.EngineFamily,
                    PreparationStatus: TranslationPreparationStatus.Ready);
            }

            if (status is "supported" or "downloading" or "not_installed" or "incomplete")
            {
                return new TranslationRouteSelection(
                    sourceLanguage,
                    targetLanguage,
                    TranslationRoutingKind.Direct,
                    IsAvailable: false,
                    ProviderName: RuntimeBackendIds.AppleNative,
                    RouteDetail: "Download required",
                    ModelId: entry.ModelId,
                    PreferredModelAlias: alias,
                    UnavailableReason: $"The Apple asset for '{entry.ModelId}' must be installed by the Apple worker before translation can run.",
                    EngineFamily: entry.EngineFamily,
                    PreparationStatus: TranslationPreparationStatus.DownloadRequired);
            }
        }

        return Unavailable(sourceLanguage, targetLanguage, alias, entry,
            response.Error?.Message ?? response.Probe?.Reason ??
            $"The Apple model '{entry.ModelId}' is unavailable for '{locale}' (asset status: {status ?? "unknown"}).");
    }

    private BundledModelManifestEntry? ResolveAppleTranslationEntry(string alias)
    {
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
        return string.Equals(entry.EngineFamily, AppleWorkerConstants.MlxQwen3TranslationEngineFamily, StringComparison.OrdinalIgnoreCase)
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

    private static TranslationRouteSelection NoClaim(string sourceLanguage, string targetLanguage) =>
        new(
            sourceLanguage,
            targetLanguage,
            TranslationRoutingKind.Unavailable,
            IsAvailable: false,
            ProviderName: "none",
            RouteDetail: "Unavailable");

    private static TranslationRouteSelection Unavailable(
        string sourceLanguage,
        string targetLanguage,
        string alias,
        BundledModelManifestEntry entry,
        string reason) =>
        new(
            sourceLanguage,
            targetLanguage,
            TranslationRoutingKind.Unavailable,
            IsAvailable: false,
            ProviderName: RuntimeBackendIds.AppleNative,
            RouteDetail: "Unavailable",
            ModelId: entry.ModelId,
            PreferredModelAlias: alias,
            UnavailableReason: reason,
            EngineFamily: entry.EngineFamily,
            PreparationStatus: TranslationPreparationStatus.Unavailable);

    private sealed record CachedProbe(AppleWorkerResponse Response, DateTimeOffset CapturedAt);
}
