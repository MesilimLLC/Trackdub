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
        // Use IDeviceEnumerator when available (the planner's device source); fall back to the
        // hardware profile's device list. Fail closed when no inventory is available.
        if (selection.Entry.StrictMinVram)
        {
            IReadOnlyList<DeviceEntry>? devices = null;
            if (deviceEnumerator is not null)
            {
                devices = await deviceEnumerator.GetDevicesAsync(cancellationToken).ConfigureAwait(false);
            }
            else if (hardwareProfileProvider is not null)
            {
                HardwareProfile profile = await hardwareProfileProvider.GetCurrentAsync(cancellationToken).ConfigureAwait(false);
                devices = profile.Devices;
            }

            // Fail closed: if no device inventory is available, we cannot verify qualification.
            // The planner treats the same absent inventory as empty and blocks the strict model.
            if (devices is null)
            {
                request.PreparationProgress?.Report(
                    $"Model '{selection.Entry.ModelId}' requires strict VRAM admission, but no device inventory is available. Skipping download.");
                return request.PreferredModelAlias;
            }

            // Apply current-run exclusions: an excluded GPU must not qualify the download.
            DeviceExclusionSet? exclusions = exclusionProvider?.CurrentExclusions;
            IReadOnlyList<DeviceEntry> eligibleDevices = devices
                .Where(device => exclusions?.IsExcluded(device.DeviceIndex) != true)
                .ToArray();

            // Determine the required provider from the variant selection. Strict models like
            // Qwen3 8B/14B are CUDA-only; an AMD GPU with sufficient VRAM must not qualify.
            string? requiredProvider = selection is { } sel
                ? ResolveRequiredProvider(selection.Entry, new VariantSelection(request.PreferredModelVariantAlias, request.PreferredExecutionProvider))
                : null;

            bool hasQualifyingGpu = eligibleDevices.Any(device =>
                device.Kind == DeviceKind.DiscreteGpu &&
                device.DedicatedVramMb >= selection.Entry.MinVramMb &&
                (requiredProvider is null || device.SupportedProviders.Any(p =>
                    p.ToString().Equals(requiredProvider, StringComparison.OrdinalIgnoreCase))));
            if (!hasQualifyingGpu)
            {
                request.PreparationProgress?.Report(
                    $"Model '{selection.Entry.ModelId}' requires at least {selection.Entry.MinVramMb} MiB of dedicated GPU VRAM with a compatible provider, but no qualifying non-excluded GPU was detected. Skipping download.");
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
