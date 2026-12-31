using Trackdub.Contracts.Licensing;
using Trackdub.Contracts.Translation;
using Trackdub.Inference.Runtime.ModelManifest;

namespace Trackdub.Composition.Translation;

public sealed partial class CatalogTranslationModelProvisioner
{
    private static string? ResolveEffectiveAlias(string? preferredModelAlias) =>
        OpusMtAutoModel.IsAutoAlias(preferredModelAlias) ? null : preferredModelAlias;

    private static bool CanProvisionSelectedModel(BundledModelManifestEntry selected, bool explicitSelection) =>
        selected.EngineFamily == "opus-mt" ||
        (explicitSelection && selected.EngineFamily == "qwen-genai");

    private sealed class PreparationDownloadProgress(IProgress<string> progress, string modelId) : IProgress<ModelDownloadProgress>
    {
        // An unknown total means the byte counts are indeterminate; never present zero as a measured percentage.
        public void Report(ModelDownloadProgress value) => progress.Report(
            value.PercentComplete >= 100
                ? $"Verifying {modelId}"
                : value.TotalBytes is > 0
                    ? $"Downloading {modelId}: {value.PercentComplete}%"
                    : $"Downloading {modelId}");
    }
}
