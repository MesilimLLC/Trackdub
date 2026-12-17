using Trackdub.Domain;
using Trackdub.Inference.Onnx;
using Trackdub.Inference.Runtime.ModelManifest;
using Trackdub.Inference.Runtime.Planning;

namespace Trackdub.Composition.StarterPacks;

public sealed record CachedSmokeProviderTarget(TrtRtxSmokeCatalog.Target Target, string? SkipReason);

/// <summary>
/// Enumerates manifest-declared model variants that are actually present in the local cache,
/// independent of the hard-coded provider smoke catalogs.
/// </summary>
public static class CachedModelSmokeCatalog
{
    public static IReadOnlyList<TrtRtxSmokeCatalog.Target> Discover(
        BundledModelManifestRegistry registry,
        string? modelCacheDirectory,
        IReadOnlyList<string>? modelFilter = null,
        IReadOnlyList<string>? variantFilter = null) =>
        DiscoverForProvider(registry, modelCacheDirectory, provider: null, modelFilter, variantFilter)
            .Select(target => target.Target)
            .ToArray();

    public static IReadOnlyList<CachedSmokeProviderTarget> DiscoverForProvider(
        BundledModelManifestRegistry registry,
        string? modelCacheDirectory,
        ExecutionProviderKind? provider,
        IReadOnlyList<string>? modelFilter = null,
        IReadOnlyList<string>? variantFilter = null)
    {
        ArgumentNullException.ThrowIfNull(registry);

        if (string.IsNullOrWhiteSpace(modelCacheDirectory))
        {
            return [];
        }

        string cacheRoot = Path.GetFullPath(modelCacheDirectory);
        var resolver = new BenchmarkModelPathResolver(registry, cacheRoot);
        var targets = new List<CachedSmokeProviderTarget>();

        foreach (BundledModelManifestEntry entry in registry.Entries)
        {
            if (entry.Deprecated || !MatchesModelFilter(entry, modelFilter))
            {
                continue;
            }

            BenchmarkModelResolutionResult resolution;
            try
            {
                resolution = resolver.DiscoverCachedManifestEntries(entry.ModelId);
            }
            catch (Exception ex) when (ex is IOException or UnauthorizedAccessException or FileNotFoundException or InvalidOperationException)
            {
                continue;
            }

            Dictionary<string, BundledModelManifestVariant> variantsByAlias = entry.Variants
                .ToDictionary(variant => variant.Alias, StringComparer.OrdinalIgnoreCase);
            var seenPaths = new HashSet<string>(PathComparer);
            foreach (BenchmarkModelCandidate candidate in resolution.Candidates)
            {
                if (!IsUnderCache(candidate.ModelPath, cacheRoot))
                {
                    continue;
                }

                string variant = string.IsNullOrWhiteSpace(candidate.VariantAlias)
                    ? "default"
                    : candidate.VariantAlias;
                if (!MatchesVariantFilter(variant, variantFilter))
                {
                    continue;
                }

                // The cache resolver inserts the declared default first; keep it when a
                // manifest variant points at the same artifact. Filtering first ensures a
                // requested alias sharing the default's path can still be selected.
                if (!seenPaths.Add(candidate.ModelPath))
                {
                    continue;
                }

                string? skipReason = null;
                if (provider is ExecutionProviderKind providerKind)
                {
                    BundledModelManifestVariant? manifestVariant = null;
                    if (variantsByAlias.TryGetValue(variant, out BundledModelManifestVariant? namedVariant))
                    {
                        manifestVariant = namedVariant;
                    }
                    else if (variant == "default")
                    {
                        manifestVariant = entry.Variants.FirstOrDefault(candidateVariant =>
                            candidateVariant.IsDefault);
                    }

                    if (manifestVariant is not null
                        && !RuntimeProviderTokenCompatibility.IsVariantSupportedForProvider(
                            manifestVariant.SupportedProviders,
                            providerKind))
                    {
                        skipReason = $"variant '{variant}' is not supported by provider '{providerKind}'";
                    }
                }

                targets.Add(new CachedSmokeProviderTarget(
                    new TrtRtxSmokeCatalog.Target(
                        entry.ModelId,
                        variant == "default" ? null : variant,
                        $"{entry.ModelId}@{variant}",
                        candidate.ModelPath,
                        candidate.RootDirectory),
                    skipReason));
            }
        }

        return targets
            .GroupBy(
                target => target.Target.Label,
                StringComparer.OrdinalIgnoreCase)
            .Select(group => group.First())
            .OrderBy(target => target.Target.Label, StringComparer.OrdinalIgnoreCase)
            .ToArray();
    }

    private static bool PathCaseInsensitive { get; } = OperatingSystem.IsWindows() || OperatingSystem.IsMacOS();

    private static StringComparer PathComparer { get; } = PathCaseInsensitive
        ? StringComparer.OrdinalIgnoreCase
        : StringComparer.Ordinal;

    private static bool MatchesModelFilter(
        BundledModelManifestEntry entry,
        IReadOnlyList<string>? filters)
    {
        if (filters is null || filters.Count == 0)
        {
            return true;
        }

        return filters.Any(filter =>
            !string.IsNullOrWhiteSpace(filter)
            && (entry.ModelId.Contains(filter, StringComparison.OrdinalIgnoreCase)
                || entry.Aliases.Any(alias => alias.Contains(filter, StringComparison.OrdinalIgnoreCase))));
    }

    private static bool MatchesVariantFilter(string variant, IReadOnlyList<string>? filters)
    {
        if (filters is null || filters.Count == 0)
        {
            return true;
        }

        return filters.Any(filter =>
            !string.IsNullOrWhiteSpace(filter)
            && variant.Equals(filter.Trim(), StringComparison.OrdinalIgnoreCase));
    }

    private static bool IsUnderCache(string modelPath, string cacheRoot)
    {
        if (string.IsNullOrWhiteSpace(modelPath))
        {
            return false;
        }

        string fullPath = Path.GetFullPath(modelPath);
        string rootWithSeparator = cacheRoot
            .TrimEnd(Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar)
            + Path.DirectorySeparatorChar;

        return fullPath.StartsWith(
            rootWithSeparator,
            PathCaseInsensitive ? StringComparison.OrdinalIgnoreCase : StringComparison.Ordinal);
    }
}
