namespace Trackdub.Inference.Runtime.ModelManifest;

/// <summary>
/// Selects which ONNX entry point and digest represent an installed manifest model when the
/// declared default benchmark file is absent or not published for download.
/// </summary>
public static class ManifestBenchmarkEntrySelection
{
    private static readonly string[] PreferredVariantAliases =
    [
        "default",
        "fp16",
        "q8f16",
        "int8",
        "windows-rtx",
        "quantized",
        "q4f16",
        "q4",
    ];

    public static string NormalizeRelativePath(BundledModelManifestEntry entry, string absoluteOrRelativePath)
    {
        ArgumentNullException.ThrowIfNull(entry);
        ArgumentException.ThrowIfNullOrWhiteSpace(absoluteOrRelativePath);

        if (!Path.IsPathRooted(absoluteOrRelativePath))
        {
            return absoluteOrRelativePath.Replace('\\', '/').Trim('/');
        }

        string relativePath = Path.GetRelativePath(entry.RootDirectory, absoluteOrRelativePath);
        return relativePath.Replace('\\', '/').Trim('/');
    }

    public static string GetDefaultBenchmarkRelativePath(BundledModelManifestEntry entry)
    {
        ArgumentNullException.ThrowIfNull(entry);
        return NormalizeRelativePath(entry, entry.DefaultBenchmarkEntryPath);
    }

    public static bool IsPublishedRelativeFile(BundledModelManifestEntry entry, string normalizedRelativePath)
    {
        ArgumentNullException.ThrowIfNull(entry);
        ArgumentException.ThrowIfNullOrWhiteSpace(normalizedRelativePath);

        if (entry.DownloadFileHashes.TryGetValue(normalizedRelativePath, out string? pinnedHash) &&
            !string.IsNullOrWhiteSpace(pinnedHash))
        {
            return true;
        }

        if (entry.DownloadFileSources.ContainsKey(normalizedRelativePath))
        {
            return true;
        }

        return entry.DownloadFiles.Contains(normalizedRelativePath, StringComparer.OrdinalIgnoreCase);
    }

    public static bool IsDefaultBenchmarkPublished(BundledModelManifestEntry entry) =>
        IsPublishedRelativeFile(entry, GetDefaultBenchmarkRelativePath(entry));

    public static bool ShouldRequireDefaultBenchmarkEntry(BundledModelManifestEntry entry)
    {
        string defaultRelativePath = GetDefaultBenchmarkRelativePath(entry);
        if (IsPublishedRelativeFile(entry, defaultRelativePath))
        {
            return true;
        }

        if (HasDefaultVariantForBenchmarkEntry(entry, defaultRelativePath))
        {
            return true;
        }

        // Optional published variants are not a substitute for the declared default.
        // Skip the default only when an explicit default variant points at another
        // published file, which is the unpublished-benchmark case.
        return !HasPublishedDefaultVariantSubstitute(entry, defaultRelativePath);
    }

    private static bool HasDefaultVariantForBenchmarkEntry(
        BundledModelManifestEntry entry,
        string defaultRelativePath) =>
        entry.Variants.Any(variant =>
            variant.IsDefault
            && NormalizeRelativePath(entry, variant.EntryPath)
                .Equals(defaultRelativePath, StringComparison.OrdinalIgnoreCase));

    private static bool HasPublishedDefaultVariantSubstitute(
        BundledModelManifestEntry entry,
        string defaultRelativePath)
    {
        foreach (BundledModelManifestVariant variant in entry.Variants)
        {
            if (!variant.IsDefault
                && !variant.Alias.Equals("default", StringComparison.OrdinalIgnoreCase))
            {
                continue;
            }

            string relativePath = NormalizeRelativePath(entry, variant.EntryPath);
            if (relativePath.Equals(defaultRelativePath, StringComparison.OrdinalIgnoreCase))
            {
                continue;
            }

            if (IsPublishedRelativeFile(entry, relativePath))
            {
                return true;
            }
        }

        return false;
    }

    public static string? ResolvePinnedSha256(BundledModelManifestEntry entry, string normalizedRelativePath)
    {
        ArgumentNullException.ThrowIfNull(entry);
        ArgumentException.ThrowIfNullOrWhiteSpace(normalizedRelativePath);

        if (entry.DownloadFileHashes.TryGetValue(normalizedRelativePath, out string? fileHash) &&
            !string.IsNullOrWhiteSpace(fileHash))
        {
            return fileHash;
        }

        return normalizedRelativePath.Equals(GetDefaultBenchmarkRelativePath(entry), StringComparison.OrdinalIgnoreCase)
            ? entry.Sha256
            : null;
    }

    public static string ResolveCacheIdentitySha256(BundledModelManifestEntry entry, string? verifiedFileSha256 = null)
    {
        ArgumentNullException.ThrowIfNull(entry);

        string defaultRelativePath = GetDefaultBenchmarkRelativePath(entry);
        if (IsPublishedRelativeFile(entry, defaultRelativePath))
        {
            string? defaultPinned = ResolvePinnedSha256(entry, defaultRelativePath);
            if (!string.IsNullOrWhiteSpace(defaultPinned))
            {
                return defaultPinned;
            }
        }

        if (!string.IsNullOrWhiteSpace(entry.Sha256))
        {
            return entry.Sha256;
        }

        foreach (string relativePath in EnumeratePreferredVariantRelativePaths(entry))
        {
            if (relativePath.Equals(defaultRelativePath, StringComparison.OrdinalIgnoreCase)
                || !IsPublishedRelativeFile(entry, relativePath))
            {
                continue;
            }

            string? pinned = ResolvePinnedSha256(entry, relativePath);
            if (!string.IsNullOrWhiteSpace(pinned))
            {
                return pinned;
            }
        }

        return verifiedFileSha256 ?? string.Empty;
    }

    public static string? TryResolveInstalledBenchmarkRelativePath(
        BundledModelManifestEntry entry,
        string modelRootDirectory,
        IReadOnlyCollection<string>? excludedRelativePaths = null)
    {
        ArgumentNullException.ThrowIfNull(entry);
        ArgumentException.ThrowIfNullOrWhiteSpace(modelRootDirectory);

        string defaultRelativePath = GetDefaultBenchmarkRelativePath(entry);
        if (!IsExcludedRelativePath(excludedRelativePaths, defaultRelativePath)
            && FileExistsUnderModelRoot(modelRootDirectory, defaultRelativePath))
        {
            return defaultRelativePath;
        }

        foreach (string relativePath in EnumeratePreferredVariantRelativePaths(entry))
        {
            // Unpinned or unpublished variants cannot stand in for the default. Verification
            // skips files with no expected digest, which would otherwise report HashMatch.
            if (!IsExcludedRelativePath(excludedRelativePaths, relativePath)
                && IsPinnedPublishedVariant(entry, relativePath)
                && FileExistsUnderModelRoot(modelRootDirectory, relativePath))
            {
                return relativePath;
            }
        }

        return null;
    }

    public static string? TryResolveInstalledBenchmarkAbsolutePath(
        BundledModelManifestEntry entry,
        string modelRootDirectory)
    {
        string? relativePath = TryResolveInstalledBenchmarkRelativePath(entry, modelRootDirectory);
        return relativePath is null
            ? null
            : Path.GetFullPath(Path.Join(modelRootDirectory, relativePath));
    }

    public static string? SelectPreferredVariantAlias(
        BundledModelManifestEntry entry,
        IEnumerable<string?> candidateVariantAliases)
    {
        ArgumentNullException.ThrowIfNull(entry);
        string[] available = candidateVariantAliases
            .Where(alias => !string.IsNullOrWhiteSpace(alias))
            .Select(alias => alias!.Trim())
            .Distinct(StringComparer.OrdinalIgnoreCase)
            .ToArray();
        if (available.Length == 0)
        {
            return null;
        }

        foreach (string preferredAlias in PreferredVariantAliases)
        {
            if (available.Any(alias => alias.Equals(preferredAlias, StringComparison.OrdinalIgnoreCase)))
            {
                return preferredAlias;
            }
        }

        return available
            .OrderBy(alias => alias, StringComparer.OrdinalIgnoreCase)
            .FirstOrDefault();
    }

    public static string? SelectPreferredCandidateKey(
        BundledModelManifestEntry entry,
        IReadOnlyList<BenchmarkModelCandidateSelection> candidates)
    {
        ArgumentNullException.ThrowIfNull(entry);
        if (candidates.Count == 0)
        {
            return null;
        }

        foreach (string preferredFileName in PreferredEntryFileNames)
        {
            foreach (BenchmarkModelCandidateSelection preferredCandidate in candidates)
            {
                if (Path.GetFileName(preferredCandidate.ModelPath).Equals(preferredFileName, StringComparison.OrdinalIgnoreCase))
                {
                    return preferredCandidate.CandidateKey;
                }
            }
        }

        string? preferredAlias = SelectPreferredVariantAlias(
            entry,
            candidates.Select(candidate => candidate.VariantAlias));
        if (preferredAlias is not null)
        {
            foreach (BenchmarkModelCandidateSelection aliasMatch in candidates)
            {
                if (string.Equals(aliasMatch.VariantAlias, preferredAlias, StringComparison.OrdinalIgnoreCase)
                    || aliasMatch.CandidateKey.Equals($"variant:{preferredAlias}", StringComparison.OrdinalIgnoreCase))
                {
                    return aliasMatch.CandidateKey;
                }
            }
        }

        return candidates.Count == 1 ? candidates[0].CandidateKey : null;
    }

    public static string? ResolveReportedArtifactSha256(
        BundledModelManifestEntry entry,
        string? resolvedVariantAlias,
        string? installedModelRootDirectory = null)
    {
        ArgumentNullException.ThrowIfNull(entry);

        if (!string.IsNullOrWhiteSpace(installedModelRootDirectory))
        {
            string? installedRelativePath = TryResolveInstalledBenchmarkRelativePath(entry, installedModelRootDirectory);
            if (installedRelativePath is not null)
            {
                return ResolvePinnedSha256(entry, installedRelativePath);
            }
        }

        if (!string.IsNullOrWhiteSpace(resolvedVariantAlias))
        {
            BundledModelManifestVariant? variant = entry.Variants.FirstOrDefault(candidate =>
                candidate.Alias.Equals(resolvedVariantAlias, StringComparison.OrdinalIgnoreCase));
            if (variant is not null)
            {
                string relativePath = NormalizeRelativePath(entry, variant.EntryPath);
                string? pinned = ResolvePinnedSha256(entry, relativePath);
                if (!string.IsNullOrWhiteSpace(pinned))
                {
                    return pinned;
                }
            }
        }

        return string.IsNullOrWhiteSpace(entry.Sha256) ? null : entry.Sha256;
    }

    private static IEnumerable<string> EnumeratePreferredVariantRelativePaths(BundledModelManifestEntry entry)
    {
        var seen = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        foreach (string preferredAlias in PreferredVariantAliases)
        {
            BundledModelManifestVariant? variant = entry.Variants.FirstOrDefault(candidate =>
                candidate.Alias.Equals(preferredAlias, StringComparison.OrdinalIgnoreCase));
            if (variant is null)
            {
                continue;
            }

            string relativePath = NormalizeRelativePath(entry, variant.EntryPath);
            if (seen.Add(relativePath))
            {
                yield return relativePath;
            }
        }

        foreach (BundledModelManifestVariant variant in entry.Variants.OrderBy(candidate => candidate.Alias, StringComparer.OrdinalIgnoreCase))
        {
            string relativePath = NormalizeRelativePath(entry, variant.EntryPath);
            if (seen.Add(relativePath))
            {
                yield return relativePath;
            }
        }
    }

    private static bool IsPinnedPublishedVariant(BundledModelManifestEntry entry, string relativePath) =>
        IsPublishedRelativeFile(entry, relativePath)
        && !string.IsNullOrWhiteSpace(ResolvePinnedSha256(entry, relativePath));

    private static bool FileExistsUnderModelRoot(string modelRootDirectory, string normalizedRelativePath)
    {
        string destinationPath = Path.GetFullPath(Path.Join(modelRootDirectory, normalizedRelativePath));
        return File.Exists(destinationPath);
    }

    private static bool IsExcludedRelativePath(
        IReadOnlyCollection<string>? excludedRelativePaths,
        string relativePath) =>
        excludedRelativePaths is not null
        && excludedRelativePaths.Contains(relativePath, StringComparer.OrdinalIgnoreCase);

    private static readonly string[] PreferredEntryFileNames =
    [
        "silero_vad.onnx",
        "encoder.onnx",
        "encoder_model.onnx",
        "model.onnx",
        "speech_encoder.onnx"
    ];
}

public readonly record struct BenchmarkModelCandidateSelection(
    string CandidateKey,
    string ModelPath,
    string? VariantAlias);
