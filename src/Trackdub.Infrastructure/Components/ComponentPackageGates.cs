using Trackdub.Domain;
using Trackdub.Infrastructure.Components.NvidiaAfx;
namespace Trackdub.Infrastructure.Components;
/// <summary>Honest gates for variant-archive packages: placeholder entries are never downloadable.</summary>
public static class ComponentPackageGates
{
    public const string NotPublishedReason = "package not yet published (SHA-256/size are placeholders)";
    public const string DistributionDisabledReason = "distribution disabled: redistribution rights not confirmed";
    public static bool IsDownloadable(ComponentPackageFile package)
    {
        ArgumentNullException.ThrowIfNull(package);
        return package.IsDistributionEnabled
            && !NvidiaAfxRuntimePackageGates.IsPlaceholderDownloadUrl(package.DownloadUrl)
            && !NvidiaAfxRuntimePackageGates.IsPlaceholderSha256(package.Sha256)
            && package.SizeBytes > 0
            && package.PartCount is >= 1 and <= 1000
            && !string.IsNullOrWhiteSpace(package.RuntimeVersion)
            && !string.IsNullOrWhiteSpace(package.LicenseUrl);
    }
    public static string DescribeBlocker(ComponentPackageFile package)
    {
        ArgumentNullException.ThrowIfNull(package);
        if (!package.IsDistributionEnabled)
        {
            return $"package '{package.PackageId}' {DistributionDisabledReason}";
        }
        if (NvidiaAfxRuntimePackageGates.IsPlaceholderSha256(package.Sha256) || package.SizeBytes <= 0)
        {
            return NotPublishedReason;
        }
        if (NvidiaAfxRuntimePackageGates.IsPlaceholderDownloadUrl(package.DownloadUrl))
        {
            return $"package '{package.PackageId}' download URL is missing, non-HTTPS, or a placeholder";
        }
        if (package.PartCount is < 1 or > 1000)
        {
            return $"package '{package.PackageId}' PartCount must be between 1 and 1000";
        }
        if (string.IsNullOrWhiteSpace(package.RuntimeVersion) || string.IsNullOrWhiteSpace(package.LicenseUrl))
        {
            return $"package '{package.PackageId}' runtime version and license URL are required before download";
        }
        return $"package '{package.PackageId}' is not downloadable";
    }
}
