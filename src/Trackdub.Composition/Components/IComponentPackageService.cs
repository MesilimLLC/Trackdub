using Trackdub.Domain;
using Trackdub.Inference.Runtime.ModelManifest;

namespace Trackdub.Composition.Components;

/// <summary>State and downloadability of a component-package catalog entry on this machine.</summary>
public sealed record ComponentPackageInspection(
    ModelCacheState State,
    bool Downloadable,
    string? Reason,
    string? InstallPath);

public sealed record ComponentPackageInstallResult(bool Succeeded, string? InstallPath, string? FailureReason);

/// <summary>Installs and inspects catalog entries that carry a <c>component_package</c> (native runtime bundles).</summary>
public interface IComponentPackageService
{
    ComponentPackageInspection Inspect(BundledModelManifestEntry entry);

    Task<ComponentPackageInstallResult> InstallAsync(
        BundledModelManifestEntry entry,
        IProgress<double>? progress,
        CancellationToken cancellationToken);

    void Uninstall(BundledModelManifestEntry entry);
}
