using Trackdub.Inference.Onnx;
using Trackdub.Inference.Runtime.ModelManifest;

namespace Trackdub.Composition.StarterPacks;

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
        IReadOnlyList<string>? variantFilter = null)
    {
        ArgumentNullException.ThrowIfNull(registry);

        if (string.IsNullOrWhiteSpace(modelCacheDirectory))
        {
            return [];
        }

        string cacheRoot = Path.GetFullPath(modelCacheDirectory);
        var resolver = new BenchmarkModelPathResolver(registry, cacheRoot);
        var targets = new List<TrtRtxSmokeCatalog.Target>();

        foreach (BundledModelManifestEntry entry in registry.Entries)
        {
            if (entry.Deprecated || !MatchesModelFilter(entry, modelFilter))
            {
                continue;
            }

            BenchmarkModelResolutionResult resolution;
            try
            {
                resolution = resolver.Discover(entry.ModelId);
            }
            catch (Exception ex) when (ex is IOException or UnauthorizedAccessException or FileNotFoundException or InvalidOperationException)
            {
                continue;
            }

            if (resolution.Candidates.Count == 0)
            {
                continue;
            }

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

                string label = $"{entry.ModelId}@{variant}";
                targets.Add(new TrtRtxSmokeCatalog.Target(
                    entry.ModelId,
                    variant == "default" ? null : variant,
                    label));
            }
        }

        return targets
            .GroupBy(
                target => $"{target.ModelReference}|{target.Variant ?? "default"}",
                StringComparer.OrdinalIgnoreCase)
            .Select(group => group.First())
            .OrderBy(target => target.Label, StringComparer.OrdinalIgnoreCase)
            .ToArray();
    }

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

        return fullPath.StartsWith(rootWithSeparator, StringComparison.OrdinalIgnoreCase);
    }
}
