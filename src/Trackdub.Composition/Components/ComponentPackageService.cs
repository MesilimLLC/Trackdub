using System.Text.Json;
using Trackdub.Composition.NvidiaAfx;
using Trackdub.Contracts;
using Trackdub.Domain;
using Trackdub.Infrastructure.Components;
using Trackdub.Infrastructure.Components.NvidiaAfx;
using Trackdub.Inference.Runtime.ModelManifest;

namespace Trackdub.Composition.Components;

public sealed class ComponentPackageService(
    ComponentStore componentStore,
    ComponentPackageDownloader downloader,
    Func<NvidiaAfxRuntimeInstaller> afxInstallerFactory,
    Func<INvidiaAfxArchitectureDetector> afxArchitectureDetectorFactory,
    INvidiaComputeCapabilityProbe computeCapabilityProbe,
    string afxManifestPath,
    HostPlatform? hostPlatform = null,
    Func<bool>? isAfxStubbed = null) : IComponentPackageService
{
    private readonly HostPlatform host = hostPlatform ?? HostPlatform.Current();
    private readonly Func<bool> isAfxStubbed = isAfxStubbed ?? NvidiaAfxIntegration.IsStubbed;
    private readonly Lazy<IReadOnlyList<int>> detectedSms = new(computeCapabilityProbe.DetectSmVersions);

    public ComponentPackageInspection Inspect(BundledModelManifestEntry entry)
    {
        ArgumentNullException.ThrowIfNull(entry);
        ComponentPackageSpec spec = RequireSpec(entry);
        return spec.Installer switch
        {
            ComponentPackageSpec.NvidiaAfxRuntimeInstaller => InspectAfx(spec),
            ComponentPackageSpec.VariantArchivesInstaller => InspectVariantArchives(spec),
            _ => new ComponentPackageInspection(ModelCacheState.Missing, false, $"Unknown component installer '{spec.Installer}'.", null),
        };
    }

    public async Task<ComponentPackageInstallResult> InstallAsync(
        BundledModelManifestEntry entry,
        IProgress<double>? progress,
        CancellationToken cancellationToken)
    {
        ArgumentNullException.ThrowIfNull(entry);
        ComponentPackageSpec spec = RequireSpec(entry);
        if (spec.Installer == ComponentPackageSpec.NvidiaAfxRuntimeInstaller)
        {
            NvidiaAfxRuntimeInstallResult result = await afxInstallerFactory()
                .EnsureInstalledAsync(progress, cancellationToken).ConfigureAwait(false);
            return new ComponentPackageInstallResult(result.Succeeded, result.InstallDirectory, result.FailureDetail);
        }

        if (spec.Installer != ComponentPackageSpec.VariantArchivesInstaller)
        {
            return new ComponentPackageInstallResult(false, null, $"Unknown component installer '{spec.Installer}'.");
        }

        ComponentPackageResolution resolution = ComponentPackageResolver.Resolve(spec.Packages, host, detectedSms.Value);
        if (!resolution.IsSuccess)
        {
            return new ComponentPackageInstallResult(false, null, resolution.Describe());
        }

        ComponentPackageFile? blocked = resolution.Packages.FirstOrDefault(static p => !ComponentPackageGates.IsDownloadable(p));
        if (blocked is not null)
        {
            return new ComponentPackageInstallResult(false, null, ComponentPackageGates.DescribeBlocker(blocked));
        }

        try
        {
            string path = await downloader
                .DownloadAndInstallAsync(spec, resolution.Packages, progress, cancellationToken)
                .ConfigureAwait(false);
            return new ComponentPackageInstallResult(true, path, null);
        }
        catch (ComponentPackageAuthorizationException ex)
        {
            return new ComponentPackageInstallResult(false, null, DescribeAuthorizationFailure(ex));
        }
        catch (Exception ex) when (ex is InvalidOperationException
            or HttpRequestException
            or IOException
            or InvalidDataException
            or UnauthorizedAccessException
            or NotSupportedException)
        {
            return new ComponentPackageInstallResult(false, null, $"Component download failed: {ex.Message}");
        }
    }

    public void Uninstall(BundledModelManifestEntry entry)
    {
        ArgumentNullException.ThrowIfNull(entry);
        componentStore.Remove(RequireSpec(entry).ComponentId);
    }

    private ComponentPackageInspection InspectAfx(ComponentPackageSpec spec)
    {
        string componentDirectory = componentStore.GetComponentDirectory(spec.ComponentId);
        if (componentStore.IsInstalled(spec.ComponentId))
        {
            // Installs predate any sidecar, so the native library plus the hosted package's model
            // files are the proof of a usable install.
            if (!NvidiaAfxRuntimeLayout.HasNativeLibrary(componentDirectory))
            {
                return new ComponentPackageInspection(
                    ModelCacheState.Corrupt, true, "Installed AFX runtime is missing its native library; reinstall.", componentDirectory);
            }

            string? missingModel = FindMissingAfxModel(componentDirectory);
            return missingModel is null
                ? new ComponentPackageInspection(ModelCacheState.Installed, true, null, componentDirectory)
                : new ComponentPackageInspection(
                    ModelCacheState.Corrupt, true, $"Installed AFX runtime is missing model '{missingModel}'; reinstall.", componentDirectory);
        }

        (bool downloadable, string? reason) = DescribeAfxDownloadability();
        return new ComponentPackageInspection(ModelCacheState.Missing, downloadable, reason, null);
    }

    /// <summary>
    /// Returns a model path the hosted package for this GPU requires but the install lacks, or null
    /// when every required model is present. Each architecture candidate is tried, as readiness does,
    /// and the install passes when one candidate's models are all present. Null also when the
    /// manifest cannot be read or no candidate has a hosted package, because then there is no
    /// required model list to check against.
    /// </summary>
    private string? FindMissingAfxModel(string componentDirectory)
    {
        NvidiaAfxRuntimeManifest manifest;
        try
        {
            manifest = NvidiaAfxRuntimeManifestLoader.Load(afxManifestPath);
        }
        catch (Exception ex) when (ex is IOException or JsonException or InvalidOperationException or ArgumentException)
        {
            return null;
        }

        string? firstMissing = null;
        foreach (string architecture in afxArchitectureDetectorFactory().DetectArchitectureBuckets())
        {
            NvidiaAfxRuntimePackage? package = manifest.Packages
                .FirstOrDefault(candidate => string.Equals(candidate.Architecture, architecture, StringComparison.OrdinalIgnoreCase));
            if (package is null)
            {
                continue;
            }

            string? missing = package.ModelRelativePaths
                .FirstOrDefault(relative => !File.Exists(Path.Join(componentDirectory, relative)));
            if (missing is null)
            {
                return null;
            }

            firstMissing ??= missing;
        }

        return firstMissing;
    }

    private (bool Downloadable, string? Reason) DescribeAfxDownloadability()
    {
        if (isAfxStubbed())
        {
            return (false, NvidiaAfxIntegration.StubReason);
        }

        NvidiaAfxRuntimeManifest manifest;
        try
        {
            manifest = NvidiaAfxRuntimeManifestLoader.Load(afxManifestPath);
        }
        catch (Exception ex) when (ex is IOException or JsonException or InvalidOperationException or ArgumentException)
        {
            return (false, $"AFX runtime manifest error: {ex.Message}");
        }

        string architecture = afxArchitectureDetectorFactory().DetectArchitectureBucket();
        NvidiaAfxRuntimePackage? package = manifest.Packages
            .FirstOrDefault(candidate => string.Equals(candidate.Architecture, architecture, StringComparison.OrdinalIgnoreCase));
        if (package is null)
        {
            return (false, $"No AFX runtime package is available for architecture bucket '{architecture}'.");
        }

        return NvidiaAfxRuntimePackageGates.IsDownloadable(package)
            ? (true, null)
            : (false, NvidiaAfxRuntimePackageGates.DescribeBlocker(package));
    }

    private ComponentPackageInspection InspectVariantArchives(ComponentPackageSpec spec)
    {
        ComponentPackageResolution resolution = ComponentPackageResolver.Resolve(spec.Packages, host, detectedSms.Value);
        bool downloadable = false;
        string? reason;
        if (!resolution.IsSuccess)
        {
            reason = resolution.Describe();
        }
        else
        {
            ComponentPackageFile? blocked = resolution.Packages.FirstOrDefault(static p => !ComponentPackageGates.IsDownloadable(p));
            downloadable = blocked is null;
            reason = blocked is null ? null : ComponentPackageGates.DescribeBlocker(blocked);
        }

        if (!componentStore.IsInstalled(spec.ComponentId))
        {
            return new ComponentPackageInspection(ModelCacheState.Missing, downloadable, reason, null);
        }

        string directory = componentStore.GetComponentDirectory(spec.ComponentId);
        string? corruption = DescribeCorruption(spec, directory, resolution);
        return corruption is null
            ? new ComponentPackageInspection(ModelCacheState.Installed, downloadable, null, directory)
            : new ComponentPackageInspection(ModelCacheState.Corrupt, downloadable, corruption, directory);
    }

    private static string? DescribeCorruption(
        ComponentPackageSpec spec,
        string directory,
        ComponentPackageResolution resolution)
    {
        ComponentPackageSidecar? sidecar = ComponentPackageDownloader.TryReadSidecar(directory);
        if (sidecar is null)
        {
            return "Component install record is missing; reinstall.";
        }

        return DescribeHostMismatch(sidecar, resolution)
            ?? DescribeCatalogMismatch(spec, sidecar)
            ?? DescribeMissingRequiredPath(spec, directory);
    }

    private static string? DescribeCatalogMismatch(ComponentPackageSpec spec, ComponentPackageSidecar sidecar)
    {
        ComponentPackageSidecarEntry? stale = sidecar.Packages.FirstOrDefault(installed =>
        {
            ComponentPackageFile? catalog = spec.Packages.FirstOrDefault(p =>
                string.Equals(p.PackageId, installed.PackageId, StringComparison.OrdinalIgnoreCase));
            return !string.Equals(catalog?.Sha256, installed.Sha256, StringComparison.OrdinalIgnoreCase);
        });
        return stale is null
            ? null
            : $"Installed package '{stale.PackageId}' does not match the catalog; reinstall.";
    }

    private static string? DescribeMissingRequiredPath(ComponentPackageSpec spec, string directory)
    {
        string? missing = spec.RequiredPaths.FirstOrDefault(relative =>
        {
            string path = Path.Join(directory, relative);
            return !File.Exists(path) && !Directory.Exists(path);
        });
        return missing is null
            ? null
            : $"Installed component is missing required path '{missing}'; reinstall.";
    }

    /// <summary>
    /// When this machine resolves to a package set (for example after a GPU swap to another SM),
    /// the install must be exactly that set. When resolution fails (no GPU detected right now),
    /// there is nothing to compare against, so this returns null and only the catalog hash check applies.
    /// </summary>
    private static string? DescribeHostMismatch(ComponentPackageSidecar sidecar, ComponentPackageResolution resolution)
    {
        if (!resolution.IsSuccess)
        {
            return null;
        }

        var installedIds = sidecar.Packages
            .Select(static p => p.PackageId)
            .ToHashSet(StringComparer.OrdinalIgnoreCase);
        string[] requiredIds = [.. resolution.Packages.Select(static p => p.PackageId)];
        if (installedIds.SetEquals(requiredIds))
        {
            return null;
        }

        return $"Installed packages ({string.Join(", ", installedIds.Order(StringComparer.OrdinalIgnoreCase))}) " +
            $"do not match the packages this machine needs ({string.Join(", ", requiredIds)}); reinstall.";
    }

    /// <summary>User-facing text for a refused acquisition; carries the authorizer's stable code.</summary>
    internal static string DescribeAuthorizationFailure(ComponentPackageAuthorizationException ex) =>
        $"Component download not authorized ({ex.Code}): {ex.Message}";

    private static ComponentPackageSpec RequireSpec(BundledModelManifestEntry entry) =>
        entry.ComponentPackage
        ?? throw new InvalidOperationException($"Model '{entry.ModelId}' is not a component-package entry.");
}
