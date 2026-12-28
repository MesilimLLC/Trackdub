using System.Text.Json;
using Trackdub.Domain;

namespace Trackdub.Inference.Runtime.ModelManifest;

/// <summary>
/// Reads the optional <c>component_package</c> object of a manifest entry. An entry with a component package
/// is installed by a component installer instead of the per-file model downloader, so it carries no
/// <c>download_files</c>, <c>root_path</c> or <c>benchmark_entry</c>; hashes live per package.
/// </summary>
internal static class ModelManifestComponentPackageReader
{
    private const string PropertyName = "component_package";

    private static readonly string[] Installers =
    [
        ComponentPackageSpec.NvidiaAfxRuntimeInstaller,
        ComponentPackageSpec.VariantArchivesInstaller,
    ];

    private static readonly string[] Roles = [ComponentPackageFile.LibsRole, ComponentPackageFile.ModelsRole];
    private static readonly string[] OperatingSystems = ["windows", "linux"];
    private static readonly string[] Architectures = ["x64", "arm64"];
    private static readonly string[] Distributions = [ComponentPackageFile.DistributionEnabled, ComponentPackageFile.DistributionDisabled];

    public static ComponentPackageSpec? Read(JsonElement element, string path, string sourceName)
    {
        if (!element.TryGetProperty(PropertyName, out JsonElement specElement) ||
            specElement.ValueKind is JsonValueKind.Null)
        {
            return null;
        }

        string specPath = $"{path}.{PropertyName}";
        if (specElement.ValueKind is not JsonValueKind.Object)
        {
            throw Invalid(sourceName, specPath, "must be an object");
        }

        string componentId = ReadRequiredString(specElement, "component_id", specPath, sourceName);
        string installer = ReadEnumString(specElement, "installer", Installers, specPath, sourceName);
        string? licenseSetting = ReadOptionalString(specElement, "license_setting", specPath, sourceName);
        IReadOnlyList<string> requiredPaths = ReadRequiredPaths(specElement, specPath, sourceName);
        IReadOnlyList<ComponentPackageFile> packages = ReadPackages(specElement, specPath, sourceName);

        ValidateInstallerShape(installer, packages, specPath, sourceName);
        return new ComponentPackageSpec(componentId, installer, licenseSetting, requiredPaths, packages);
    }

    private static void ValidateInstallerShape(
        string installer,
        IReadOnlyList<ComponentPackageFile> packages,
        string specPath,
        string sourceName)
    {
        if (installer == ComponentPackageSpec.NvidiaAfxRuntimeInstaller)
        {
            if (packages.Count > 0)
            {
                throw Invalid(sourceName, $"{specPath}.packages",
                    $"must be omitted for installer '{installer}'; its packages are pinned by the installer's own manifest");
            }

            return;
        }

        foreach (string role in Roles)
        {
            if (!packages.Any(package => package.Role == role))
            {
                throw Invalid(sourceName, $"{specPath}.packages",
                    $"must contain at least one '{role}' package for installer '{installer}'");
            }
        }
    }

    private static IReadOnlyList<ComponentPackageFile> ReadPackages(JsonElement specElement, string specPath, string sourceName)
    {
        if (!specElement.TryGetProperty("packages", out JsonElement packagesElement) ||
            packagesElement.ValueKind is JsonValueKind.Null)
        {
            return [];
        }

        if (packagesElement.ValueKind is not JsonValueKind.Array)
        {
            throw Invalid(sourceName, $"{specPath}.packages", "must be an array");
        }

        var packages = new List<ComponentPackageFile>();
        var packageIds = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        int index = 0;
        foreach (JsonElement packageElement in packagesElement.EnumerateArray())
        {
            string packagePath = $"{specPath}.packages[{index}]";
            ComponentPackageFile package = ReadPackage(packageElement, packagePath, sourceName);
            if (!packageIds.Add(package.PackageId))
            {
                throw Invalid(sourceName, $"{specPath}.packages", $"contains duplicate package_id '{package.PackageId}'");
            }

            packages.Add(package);
            index++;
        }

        return packages;
    }

    private static ComponentPackageFile ReadPackage(JsonElement packageElement, string packagePath, string sourceName)
    {
        if (packageElement.ValueKind is not JsonValueKind.Object)
        {
            throw Invalid(sourceName, packagePath, "must be an object");
        }

        string downloadUrl = ReadRequiredString(packageElement, "download_url", packagePath, sourceName);
        ModelManifestLoader.ValidateMirrorUrl(downloadUrl, $"{packagePath}.download_url", sourceName);

        string sha256 = ReadRequiredString(packageElement, "sha256", packagePath, sourceName);
        if (!IsSha256(sha256))
        {
            throw Invalid(sourceName, $"{packagePath}.sha256", "must be a 64-character hex SHA-256");
        }

        return new ComponentPackageFile(
            PackageId: ReadRequiredString(packageElement, "package_id", packagePath, sourceName),
            Role: ReadEnumString(packageElement, "role", Roles, packagePath, sourceName),
            Os: ReadEnumString(packageElement, "os", OperatingSystems, packagePath, sourceName),
            Arch: ReadEnumString(packageElement, "arch", Architectures, packagePath, sourceName),
            Sm: ReadOptionalPositiveInt(packageElement, "sm", packagePath, sourceName),
            DownloadUrl: downloadUrl,
            Sha256: sha256.ToLowerInvariant(),
            SizeBytes: ReadNonNegativeLong(packageElement, "size_bytes", packagePath, sourceName),
            PartCount: ReadOptionalPositiveInt(packageElement, "part_count", packagePath, sourceName) ?? 1,
            RuntimeVersion: ReadRequiredString(packageElement, "runtime_version", packagePath, sourceName),
            LicenseUrl: ReadRequiredString(packageElement, "license_url", packagePath, sourceName),
            NgcRef: ReadOptionalString(packageElement, "ngc_ref", packagePath, sourceName),
            CompatibleSms: ReadOptionalPositiveIntArray(packageElement, "compatible_sms", packagePath, sourceName),
            Distribution: packageElement.TryGetProperty("distribution", out JsonElement distribution) &&
                distribution.ValueKind is not JsonValueKind.Null
                    ? ReadEnumString(packageElement, "distribution", Distributions, packagePath, sourceName)
                    : ComponentPackageFile.DistributionDisabled);
    }

    private static IReadOnlyList<string> ReadRequiredPaths(JsonElement specElement, string specPath, string sourceName)
    {
        if (!specElement.TryGetProperty("required_paths", out JsonElement pathsElement) ||
            pathsElement.ValueKind is JsonValueKind.Null)
        {
            return [];
        }

        if (pathsElement.ValueKind is not JsonValueKind.Array)
        {
            throw Invalid(sourceName, $"{specPath}.required_paths", "must be an array");
        }

        var paths = new List<string>();
        int index = 0;
        foreach (JsonElement pathElement in pathsElement.EnumerateArray())
        {
            string fieldPath = $"{specPath}.required_paths[{index}]";
            string value = pathElement.ValueKind is JsonValueKind.String
                ? pathElement.GetString()?.Trim() ?? string.Empty
                : throw Invalid(sourceName, fieldPath, "must be a string");
            string normalized = value.Replace('\\', '/');
            if (string.IsNullOrWhiteSpace(normalized) ||
                Path.IsPathRooted(normalized) ||
                normalized.StartsWith('/') ||
                normalized.Split('/').Any(static segment => segment == ".."))
            {
                throw Invalid(sourceName, fieldPath, $"value '{value}' must be a non-empty relative path without '..'");
            }

            paths.Add(normalized);
            index++;
        }

        return paths;
    }

    private static string ReadEnumString(
        JsonElement element,
        string propertyName,
        IReadOnlyList<string> allowed,
        string path,
        string sourceName)
    {
        string value = ReadRequiredString(element, propertyName, path, sourceName).ToLowerInvariant();
        if (!allowed.Contains(value, StringComparer.Ordinal))
        {
            throw Invalid(sourceName, $"{path}.{propertyName}",
                $"value '{value}' is invalid; expected one of: {string.Join(", ", allowed)}");
        }

        return value;
    }

    private static string ReadRequiredString(JsonElement element, string propertyName, string path, string sourceName)
    {
        if (!element.TryGetProperty(propertyName, out JsonElement property))
        {
            throw new ModelManifestValidationException(
                $"Manifest '{sourceName}' entry '{path}' is missing required field '{propertyName}'.");
        }

        if (property.ValueKind is not JsonValueKind.String)
        {
            throw Invalid(sourceName, $"{path}.{propertyName}", "must be a string");
        }

        string value = property.GetString()?.Trim() ?? string.Empty;
        return string.IsNullOrWhiteSpace(value)
            ? throw Invalid(sourceName, $"{path}.{propertyName}", "cannot be empty")
            : value;
    }

    private static string? ReadOptionalString(JsonElement element, string propertyName, string path, string sourceName)
    {
        if (!element.TryGetProperty(propertyName, out JsonElement property) ||
            property.ValueKind is JsonValueKind.Null)
        {
            return null;
        }

        string? value = property.ValueKind is JsonValueKind.String
            ? property.GetString()?.Trim()
            : throw Invalid(sourceName, $"{path}.{propertyName}", "must be a string or null");
        return string.IsNullOrWhiteSpace(value) ? null : value;
    }

    private static IReadOnlyList<int>? ReadOptionalPositiveIntArray(JsonElement element, string propertyName, string path, string sourceName)
    {
        if (!element.TryGetProperty(propertyName, out JsonElement property) ||
            property.ValueKind is JsonValueKind.Null)
        {
            return null;
        }

        if (property.ValueKind is not JsonValueKind.Array)
        {
            throw Invalid(sourceName, $"{path}.{propertyName}", "must be an array of positive integers");
        }

        return [.. property.EnumerateArray().Select(item =>
            item.ValueKind is JsonValueKind.Number && item.TryGetInt32(out int value) && value > 0
                ? value
                : throw Invalid(sourceName, $"{path}.{propertyName}", "must be an array of positive integers"))];
    }

    private static int? ReadOptionalPositiveInt(JsonElement element, string propertyName, string path, string sourceName)
    {
        if (!element.TryGetProperty(propertyName, out JsonElement property) ||
            property.ValueKind is JsonValueKind.Null)
        {
            return null;
        }

        return property.ValueKind is JsonValueKind.Number && property.TryGetInt32(out int value) && value > 0
            ? value
            : throw Invalid(sourceName, $"{path}.{propertyName}", "must be a positive integer");
    }

    private static long ReadNonNegativeLong(JsonElement element, string propertyName, string path, string sourceName)
    {
        if (!element.TryGetProperty(propertyName, out JsonElement property))
        {
            throw new ModelManifestValidationException(
                $"Manifest '{sourceName}' entry '{path}' is missing required field '{propertyName}'.");
        }

        return property.ValueKind is JsonValueKind.Number && property.TryGetInt64(out long value) && value >= 0
            ? value
            : throw Invalid(sourceName, $"{path}.{propertyName}", "must be a non-negative integer");
    }

    private static bool IsSha256(string value) =>
        value.Length == 64 && value.All(static c => c is >= '0' and <= '9' or >= 'a' and <= 'f' or >= 'A' and <= 'F');

    private static ModelManifestValidationException Invalid(string sourceName, string fieldPath, string problem) =>
        new($"Manifest '{sourceName}' field '{fieldPath}' {problem}.");
}
