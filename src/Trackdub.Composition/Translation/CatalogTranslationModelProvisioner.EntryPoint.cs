using Trackdub.Domain;
using Trackdub.Inference.Runtime.ModelManifest;
using Trackdub.Inference.Runtime.Planning;

namespace Trackdub.Composition.Translation;

public sealed partial class CatalogTranslationModelProvisioner
{
    private async Task<string?> EnsureCoreAsync(EnsureRequest request, CancellationToken cancellationToken)
    {
        if (ShouldSkipPair(request.SourceLanguage, request.TargetLanguage))
        {
            return request.PreferredModelAlias;
        }

        EnsureSelection selection = await ResolveEnsureSelectionAsync(
            request.SourceLanguage,
            request.TargetLanguage,
            request.PreferredModelAlias,
            cancellationToken).ConfigureAwait(false);
        if (selection.Entry is null)
        {
            return request.PreferredModelAlias;
        }

        if (!CanProvisionSelectedModel(selection.Entry, selection.ExplicitSelection))
        {
            return request.PreferredModelAlias;
        }

        // Strict VRAM models must not be downloaded before the hardware is known to qualify.
        // Without this check, an undersized GPU leaves a multi-gigabyte bundle installed but unusable.
        if (selection.Entry.StrictMinVram && hardwareProfileProvider is not null)
        {
            HardwareProfile profile = await hardwareProfileProvider.GetCurrentAsync(cancellationToken).ConfigureAwait(false);
            bool hasQualifyingGpu = profile.Devices?.Any(device =>
                device.Kind == DeviceKind.DiscreteGpu &&
                device.DedicatedVramMb >= selection.Entry.MinVramMb) == true;
            if (!hasQualifyingGpu)
            {
                request.PreparationProgress?.Report(
                    $"Model '{selection.Entry.ModelId}' requires at least {selection.Entry.MinVramMb} MiB of dedicated GPU VRAM, but no qualifying GPU was detected. Skipping download.");
                return request.PreferredModelAlias;
            }
        }

        await ProvisionAsync(
            selection.Entry,
            new VariantSelection(request.PreferredModelVariantAlias, request.PreferredExecutionProvider),
            request.PreparationProgress,
            cancellationToken).ConfigureAwait(false);
        return selection.Entry.Aliases.FirstOrDefault() ?? selection.Entry.ModelId;
    }
}
