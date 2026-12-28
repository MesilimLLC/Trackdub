using Trackdub.Composition.Components;
using Trackdub.Contracts;
using Trackdub.Contracts.Licensing;
using Trackdub.Domain;
using Trackdub.Inference.Runtime.ModelManifest;

namespace Trackdub.Composition.Runtime;

// Component-package entries (native runtime bundles) bypass the file cache record store entirely:
// their state lives in the ComponentStore and is read through IComponentPackageService.
public sealed partial class ModelDownloadOrchestrator
{
    private async Task<ModelDownloadResult> DownloadComponentPackageAsync(
        BundledModelManifestEntry entry,
        string? variantAlias,
        IProgress<ModelDownloadProgress>? progress,
        CancellationToken cancellationToken)
    {
        string modelId = entry.ModelId;
        if (!string.IsNullOrWhiteSpace(variantAlias))
        {
            // Component packages have no selectable variants: the installer picks the package
            // for this machine's OS, CPU and GPU. Refuse rather than install the default and
            // report the requested variant as downloaded.
            return RefuseComponent(modelId, ModelCacheState.Missing,
                $"'{modelId}' is a component package and has no variant '{variantAlias}'. " +
                "Download it without a variant; the package for this machine is chosen automatically.");
        }

        if (componentPackageService is null)
        {
            return RefuseComponent(modelId, ModelCacheState.Missing, "Component packages are not available in this host.");
        }

        SemaphoreSlim gate = downloadGates.GetOrAdd(modelId, static _ => new SemaphoreSlim(1, 1));
        await gate.WaitAsync(cancellationToken).ConfigureAwait(false);
        try
        {
            ComponentPackageInspection inspection = componentPackageService.Inspect(entry);
            if (inspection.State == ModelCacheState.Installed)
            {
                return new ModelDownloadResult(modelId, true, ModelCacheState.Installed, null);
            }

            if (settingsService is not null &&
                (await settingsService.LoadAsync(cancellationToken).ConfigureAwait(false)).OfflineMode)
            {
                return RefuseComponent(modelId, inspection.State,
                    "Offline mode prevents downloading model files. Install the model while online first.");
            }

            if (!inspection.Downloadable)
            {
                return RefuseComponent(modelId, inspection.State,
                    inspection.Reason ?? "This component package cannot be downloaded on this machine.");
            }

            string? licenseRefusal = await CheckComponentLicenseAsync(entry, cancellationToken).ConfigureAwait(false);
            if (licenseRefusal is not null)
            {
                return RefuseComponent(modelId, inspection.State, licenseRefusal);
            }

            return await InstallComponentPackageAsync(entry, inspection.State, progress, cancellationToken).ConfigureAwait(false);
        }
        finally
        {
            gate.Release();
        }
    }

    private async Task<string?> CheckComponentLicenseAsync(BundledModelManifestEntry entry, CancellationToken cancellationToken)
    {
        string? flag = entry.ComponentPackage?.LicenseSetting;
        if (string.IsNullOrWhiteSpace(flag))
        {
            return null;
        }

        StudioSettings? settings = settingsService is null
            ? null
            : await settingsService.LoadAsync(cancellationToken).ConfigureAwait(false);
        if (settings is not null && settings.IsLicenseAccepted(flag))
        {
            return null;
        }

        string alias = entry.Aliases.Count > 0 ? entry.Aliases[0] : entry.ModelId;
        return $"The vendor license for this component ({entry.License}) has not been accepted. " +
            $"Review it, then run 'trackdub models download {alias} --accept-license' or accept it in Model Manager.";
    }

    private async Task<ModelDownloadResult> InstallComponentPackageAsync(
        BundledModelManifestEntry entry,
        ModelCacheState previousState,
        IProgress<ModelDownloadProgress>? progress,
        CancellationToken cancellationToken)
    {
        string modelId = entry.ModelId;
        EmitStateChange(modelId, previousState, ModelCacheState.Downloading);
        var fraction = progress is null
            ? null
            : new Progress<double>(value => progress.Report(
                new ModelDownloadProgress(0, null, (int)Math.Clamp(value * 100d, 0d, 100d), "Installing component package")));
        try
        {
            ComponentPackageInstallResult result = await componentPackageService!
                .InstallAsync(entry, fraction, cancellationToken).ConfigureAwait(false);
            if (!result.Succeeded)
            {
                string reason = result.FailureReason ?? "Component package install failed.";
                logger?.LogError($"Model download failed for '{modelId}': {reason}");
                EmitStateChange(modelId, ModelCacheState.Downloading, previousState, reason);
                return new ModelDownloadResult(modelId, false, previousState, reason);
            }

            EmitStateChange(modelId, ModelCacheState.Downloading, ModelCacheState.Installed);
            return new ModelDownloadResult(modelId, true, ModelCacheState.Installed, null);
        }
        catch (OperationCanceledException)
        {
            EmitStateChange(modelId, ModelCacheState.Downloading, previousState);
            return new ModelDownloadResult(modelId, false, previousState, "Download cancelled.", Cancelled: true);
        }
    }

    private ModelDownloadResult RefuseComponent(string modelId, ModelCacheState state, string reason)
    {
        logger?.LogError($"Model download failed for '{modelId}': {reason}");
        return new ModelDownloadResult(modelId, false, state, reason);
    }

    private bool UninstallComponentPackage(BundledModelManifestEntry entry)
    {
        if (componentPackageService is null)
        {
            return true;
        }

        ModelCacheState previous = componentPackageService.Inspect(entry).State;
        componentPackageService.Uninstall(entry);
        if (previous != ModelCacheState.Missing)
        {
            EmitStateChange(entry.ModelId, previous, ModelCacheState.Missing);
        }

        return true;
    }

    private ModelVerificationResult VerifyComponentPackage(BundledModelManifestEntry entry)
    {
        string modelId = entry.ModelId;
        if (componentPackageService is null)
        {
            return new ModelVerificationResult(modelId, ModelCacheState.Missing, ModelCacheState.Missing, false, "Component packages are not available in this host.");
        }

        ComponentPackageInspection inspection = componentPackageService.Inspect(entry);
        return inspection.State switch
        {
            ModelCacheState.Installed => new ModelVerificationResult(modelId, inspection.State, inspection.State, true, null),
            ModelCacheState.Corrupt => new ModelVerificationResult(modelId, inspection.State, ModelCacheState.Corrupt, false, inspection.Reason),
            _ => new ModelVerificationResult(modelId, ModelCacheState.Missing, ModelCacheState.Missing, false, null),
        };
    }
}
