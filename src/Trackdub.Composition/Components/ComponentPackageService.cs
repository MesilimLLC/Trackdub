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
            // Installs predate any sidecar, so the native library is the proof of a usable install.
            return NvidiaAfxRuntimeLayout.HasNativeLibrary(componentDirectory)
                ? new ComponentPackageInspection(ModelCacheState.Installed, true, null, componentDirectory)
                : new ComponentPackageInspection(
                    ModelCacheState.Corrupt, true, "Installed AFX runtime is missing its native library; reinstall.", componentDirectory);
        }

        (bool downloadable, string? reason) = DescribeAfxDownloadability();
        return new ComponentPackageInspection(ModelCacheState.Missing, downloadable, reason, null);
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
        string? corruption = DescribeCorruption(spec, directory);
        return corruption is null
            ? new ComponentPackageInspection(ModelCacheState.Installed, downloadable, null, directory)
            : new ComponentPackageInspection(ModelCacheState.Corrupt, downloadable, corruption, directory);
    }

    private static string? DescribeCorruption(ComponentPackageSpec spec, string directory)
    {
        ComponentPackageSidecar? sidecar = ComponentPackageDownloader.TryReadSidecar(directory);
        if (sidecar is null)
        {
            return "Component install record is missing; reinstall.";
        }

        foreach (ComponentPackageSidecarEntry installed in sidecar.Packages)
        {
            ComponentPackageFile? catalog = spec.Packages.FirstOrDefault(p =>
                string.Equals(p.PackageId, installed.PackageId, StringComparison.OrdinalIgnoreCase));
            if (catalog is null || !string.Equals(catalog.Sha256, installed.Sha256, StringComparison.OrdinalIgnoreCase))
            {
                return $"Installed package '{installed.PackageId}' does not match the catalog; reinstall.";
            }
        }

        foreach (string relative in spec.RequiredPaths)
        {
            string path = Path.Join(directory, relative);
            if (!File.Exists(path) && !Directory.Exists(path))
            {
                return $"Installed component is missing required path '{relative}'; reinstall.";
            }
        }

        return null;
    }

    private static ComponentPackageSpec RequireSpec(BundledModelManifestEntry entry) =>
        entry.ComponentPackage
        ?? throw new InvalidOperationException($"Model '{entry.ModelId}' is not a component-package entry.");
}
