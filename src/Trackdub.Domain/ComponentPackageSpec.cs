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
    string? NgcRef = null)
{
    public const string LibsRole = "libs";
    public const string ModelsRole = "models";
}
