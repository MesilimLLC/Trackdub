using Trackdub.Domain;
using Trackdub.Inference.Runtime.Planning;

namespace Trackdub.Inference.Apple;

/// <summary>
/// Contributes OS-provided SpeechAnalyzer asset metadata and honest readiness without
/// synthetic SHA-256 anchors or placeholder files.
/// </summary>
public sealed class AppleNativeModelArtifactContributor(
    IAppleWorkerClient workerClient,
    string defaultLocale = "en_US")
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

        AppleWorkerResponse response = await workerClient.ProbeAsync(
            locale: defaultLocale,
            cancellationToken: cancellationToken).ConfigureAwait(false);

        if (!response.Ok || response.Probe is null)
        {
            string detail = response.Error?.Message ?? "Apple native worker probe failed.";
            return
            [
                new RuntimeModelArtifactDescriptor(
                    BackendId: BackendId,
                    ModelId: AppleWorkerConstants.SpeechAnalyzerModelId,
                    EngineFamily: AppleWorkerConstants.SpeechAnalyzerEngineFamily,
                    Stage: RuntimeStage.Asr,
                    Kind: RuntimeModelArtifactKind.OsProvidedAsset,
                    Version: null,
                    Sha256: null,
                    IsReady: false,
                    ReadinessDetail: detail),
            ];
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

        return
        [
            new RuntimeModelArtifactDescriptor(
                BackendId: BackendId,
                ModelId: AppleWorkerConstants.SpeechAnalyzerModelId,
                EngineFamily: AppleWorkerConstants.SpeechAnalyzerEngineFamily,
                Stage: RuntimeStage.Asr,
                Kind: RuntimeModelArtifactKind.OsProvidedAsset,
                Version: string.IsNullOrWhiteSpace(asset?.AssetVersion) ? null : asset.AssetVersion,
                Sha256: null, // OS-provided Speech assets never use synthetic SHA-256 anchors.
                IsReady: isInstalled,
                ReadinessDetail: readinessDetail),
        ];
    }
}
