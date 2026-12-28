namespace Trackdub.Domain;

/// <summary>
/// Catalog description of an installable component package (a native runtime bundle rather than a
/// file-backed model). Hashes for the <c>nvidia-afx-runtime</c> installer live with that installer's own
/// manifest; <c>variant-archives</c> entries carry their packages inline.
/// </summary>
public sealed record ComponentPackageSpec(
    string ComponentId,
    string Installer,
    string? LicenseSetting,
    IReadOnlyList<string> RequiredPaths,
    IReadOnlyList<ComponentPackageFile> Packages)
{
    public const string NvidiaAfxRuntimeInstaller = "nvidia-afx-runtime";
    public const string VariantArchivesInstaller = "variant-archives";
}

/// <summary>One downloadable archive of a <c>variant-archives</c> component package.</summary>
public sealed record ComponentPackageFile(
    string PackageId,
    string Role,
    string Os,
    string Arch,
    int? Sm,
    string DownloadUrl,
    string Sha256,
    long SizeBytes,
    int PartCount,
    string RuntimeVersion,
    string LicenseUrl,
    string? NgcRef = null,
    IReadOnlyList<int>? CompatibleSms = null,
    string Distribution = ComponentPackageFile.DistributionDisabled)
{
    public const string LibsRole = "libs";
    public const string ModelsRole = "models";

    /// <summary>The package may be acquired: its redistribution rights are confirmed.</summary>
    public const string DistributionEnabled = "enabled";

    /// <summary>
    /// The package must not be acquired, for example because its redistribution rights are not
    /// confirmed. This is the default when a catalog entry does not say.
    /// </summary>
    public const string DistributionDisabled = "disabled";

    /// <summary>True only when the catalog explicitly enables distribution of this package.</summary>
    public bool IsDistributionEnabled =>
        string.Equals(Distribution, DistributionEnabled, StringComparison.OrdinalIgnoreCase);

    /// <summary>
    /// True when this models package serves a GPU with compute capability <paramref name="sm"/>:
    /// its own <see cref="Sm"/>, or an SM the vendor documents it for (for example NVIDIA's
    /// installer uses the Windows sm100 models for sm120 GPUs).
    /// </summary>
    public bool Serves(int sm) => Sm == sm || (CompatibleSms?.Contains(sm) ?? false);

    /// <summary>
    /// True when the archive is a gzip-compressed tar (<c>.tar.gz</c> / <c>.tgz</c>), which keeps the
    /// symbolic links Linux shared libraries rely on; otherwise it is a zip.
    /// </summary>
    public bool IsTarGzip =>
        Uri.TryCreate(DownloadUrl, UriKind.Absolute, out Uri? uri) &&
        (uri.AbsolutePath.EndsWith(".tar.gz", StringComparison.OrdinalIgnoreCase) ||
         uri.AbsolutePath.EndsWith(".tgz", StringComparison.OrdinalIgnoreCase));
}
