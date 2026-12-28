using Trackdub.Domain;
using Trackdub.Inference.Runtime.Planning;

namespace Trackdub.Inference.Apple;

/// <summary>
/// Contributes Apple-native model artifact metadata (OS-provided SpeechAnalyzer asset,
/// FluidAudio CoreML diarization/Parakeet/Kokoro bundles, quantized WhisperKit bundles,
/// and pinned Metal MLX Qwen3 translation/TTS snapshots) with honest readiness.
/// </summary>
public sealed class AppleNativeModelArtifactContributor(
    IAppleWorkerClient workerClient,
    string defaultLocale = "en_US",
    bool includeNextWaveCatalog = false)
    : IRuntimeModelArtifactContributor
{
    private readonly IAppleWorkerClient workerClient = workerClient ?? throw new ArgumentNullException(nameof(workerClient));
    private readonly string defaultLocale = string.IsNullOrWhiteSpace(defaultLocale) ? "en_US" : defaultLocale;

    public string BackendId => RuntimeBackendIds.AppleNative;

    public int Priority => 200;

    public async Task<IReadOnlyList<RuntimeModelArtifactDescriptor>> GetArtifactsAsync(
        CancellationToken cancellationToken = default)
    {
        if (!workerClient.IsWorkerAvailable)
        {
            return [];
        }

        var results = new List<RuntimeModelArtifactDescriptor>(includeNextWaveCatalog ? 7 : 2)
        {
            await ProbeSpeechAnalyzerAsync(cancellationToken).ConfigureAwait(false),
            await ProbeFluidAudioDiarizationAsync(cancellationToken).ConfigureAwait(false),
        };

        if (includeNextWaveCatalog)
        {
            foreach (AppleNativeModelGovernanceSpec spec in AppleNativeNextWaveModelSpecs.All)
            {
                results.Add(await ProbeNextWaveSpecAsync(spec, cancellationToken).ConfigureAwait(false));
            }
        }

        return results;
    }

    public Task<RuntimeModelArtifactDescriptor> ProbeNextWaveModelAsync(
        AppleNativeModelGovernanceSpec spec,
        string? modelDirectory = null,
        string? modelVariant = null,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(spec);
        return ProbeNextWaveSpecAsync(spec, cancellationToken, modelDirectory, modelVariant);
    }

    private async Task<RuntimeModelArtifactDescriptor> ProbeSpeechAnalyzerAsync(CancellationToken cancellationToken)
    {
        AppleWorkerResponse response = await workerClient.ProbeAsync(
            locale: defaultLocale,
            cancellationToken: cancellationToken).ConfigureAwait(false);

        if (!response.Ok || response.Probe is null)
        {
            string detail = response.Error?.Message ?? "Apple native worker probe failed.";
            return new RuntimeModelArtifactDescriptor(
                BackendId: BackendId,
                ModelId: AppleWorkerConstants.SpeechAnalyzerModelId,
                EngineFamily: AppleWorkerConstants.SpeechAnalyzerEngineFamily,
                Stage: RuntimeStage.Asr,
                Kind: RuntimeModelArtifactKind.OsProvidedAsset,
                Version: null,
                Sha256: null,
                IsReady: false,
                ReadinessDetail: detail);
        }

        AppleProbePayload probe = response.Probe;
        AppleSpeechAssetMetadata? asset = probe.Asset;
        bool isInstalled = probe.Available &&
            asset is not null &&
            string.Equals(asset.InstallStatus, "installed", StringComparison.OrdinalIgnoreCase);

        string readinessDetail = isInstalled
            ? $"OS-provided SpeechAnalyzer asset installed (version {asset!.AssetVersion ?? "unknown"}, macOS {probe.OsVersion} {probe.OsBuild})."
            : !probe.Available
                ? probe.Reason ?? $"SpeechAnalyzer unavailable on macOS {probe.OsVersion} ({probe.OsBuild})."
                : $"SpeechAnalyzer asset status for '{defaultLocale}': {asset?.InstallStatus ?? "unknown"}.";

        return new RuntimeModelArtifactDescriptor(
            BackendId: BackendId,
            ModelId: AppleWorkerConstants.SpeechAnalyzerModelId,
            EngineFamily: AppleWorkerConstants.SpeechAnalyzerEngineFamily,
            Stage: RuntimeStage.Asr,
            Kind: RuntimeModelArtifactKind.OsProvidedAsset,
            Version: string.IsNullOrWhiteSpace(asset?.AssetVersion) ? null : asset.AssetVersion,
            Sha256: null,
            IsReady: isInstalled,
            ReadinessDetail: readinessDetail);
    }

    private async Task<RuntimeModelArtifactDescriptor> ProbeFluidAudioDiarizationAsync(CancellationToken cancellationToken)
    {
        AppleWorkerResponse response = await workerClient.ProbeEngineAsync(
            engineFamily: AppleWorkerConstants.FluidAudioEngineFamily,
            locale: defaultLocale,
            cancellationToken: cancellationToken).ConfigureAwait(false);

        if (!response.Ok || response.Probe is null)
        {
            string detail = response.Error?.Message ?? "FluidAudio worker probe failed.";
            return new RuntimeModelArtifactDescriptor(
                BackendId: BackendId,
                ModelId: AppleWorkerConstants.FluidAudioModelId,
                EngineFamily: AppleWorkerConstants.FluidAudioEngineFamily,
                Stage: RuntimeStage.Diarization,
                Kind: RuntimeModelArtifactKind.FileBacked,
                Version: AppleWorkerConstants.FluidAudioModelRevision,
                Sha256: null,
                IsReady: false,
                ReadinessDetail: detail);
        }

        AppleProbePayload probe = response.Probe;
        AppleFluidAudioModelMetadata? models = probe.FluidAudioModels;
        bool isInstalled = probe.Available &&
            models is not null &&
            string.Equals(models.InstallStatus, "installed", StringComparison.OrdinalIgnoreCase);

        string readinessDetail = isInstalled
            ? $"FluidAudio CoreML bundles installed (revision {models!.ModelRevision}, macOS {probe.OsVersion} {probe.OsBuild}; commercial={FluidAudioModelSpec.IsCommercialAllowed})."
            : !probe.Available
                ? probe.Reason ?? $"FluidAudio unavailable on macOS {probe.OsVersion} ({probe.OsBuild})."
                : $"FluidAudio CoreML bundles status: {models?.InstallStatus ?? "not_installed"}.";

        return new RuntimeModelArtifactDescriptor(
            BackendId: BackendId,
            ModelId: AppleWorkerConstants.FluidAudioModelId,
            EngineFamily: AppleWorkerConstants.FluidAudioEngineFamily,
            Stage: RuntimeStage.Diarization,
            Kind: RuntimeModelArtifactKind.FileBacked,
            Version: models?.ModelRevision ?? AppleWorkerConstants.FluidAudioModelRevision,
            Sha256: null,
            IsReady: isInstalled,
            ReadinessDetail: readinessDetail);
    }

    private async Task<RuntimeModelArtifactDescriptor> ProbeNextWaveSpecAsync(
        AppleNativeModelGovernanceSpec spec,
        CancellationToken cancellationToken,
        string? modelDirectory = null,
        string? modelVariant = null)
    {
        AppleWorkerResponse response = await workerClient.ProbeEngineVariantAsync(
            engineFamily: spec.EngineFamily,
            modelVariant: modelVariant,
            locale: defaultLocale,
            modelDirectory: modelDirectory,
            cancellationToken: cancellationToken).ConfigureAwait(false);

        if (!response.Ok || response.Probe is null)
        {
            string detail = response.Error?.Message ?? $"{spec.EngineFamily} worker probe failed.";
            return new RuntimeModelArtifactDescriptor(
                BackendId: BackendId,
                ModelId: spec.ModelId,
                EngineFamily: spec.EngineFamily,
                Stage: spec.Stage,
                Kind: RuntimeModelArtifactKind.FileBacked,
                Version: spec.PinnedRevision,
                Sha256: null,
                IsReady: false,
                ReadinessDetail: detail);
        }

        AppleProbePayload probe = response.Probe;
        AppleFluidAudioModelMetadata? models = probe.FluidAudioModels;
        bool isInstalled = probe.Available &&
            models is not null &&
            string.Equals(models.InstallStatus, "installed", StringComparison.OrdinalIgnoreCase);

        string readinessDetail = isInstalled
            ? $"{spec.ModelRepo} installed (revision {models!.ModelRevision}, license {spec.License}, commercial={spec.CommercialAllowed})."
            : !probe.Available
                ? probe.Reason ?? $"{spec.EngineFamily} unavailable on macOS {probe.OsVersion} ({probe.OsBuild})."
                : $"{spec.ModelRepo} status: {models?.InstallStatus ?? "not_installed"}.";

        return new RuntimeModelArtifactDescriptor(
            BackendId: BackendId,
            ModelId: spec.ModelId,
            EngineFamily: spec.EngineFamily,
            Stage: spec.Stage,
            Kind: RuntimeModelArtifactKind.FileBacked,
            Version: models?.ModelRevision ?? spec.PinnedRevision,
            Sha256: isInstalled ? spec.WeightsSha256 : null,
            IsReady: isInstalled,
            ReadinessDetail: readinessDetail);
    }
}
