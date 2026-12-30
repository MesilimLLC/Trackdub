namespace Trackdub.Inference.Runtime.ModelManifest;

/// <summary>Resolves the model metadata for an explicitly invoked shared visual tracker.
/// The worker must verify the pinned files and its own runtime/consent readiness before inference.</summary>
public static class VisualTrackerCatalog
{
    public const string PreferredTracker = "sam3";

    /// <summary>When no tracker has been specified, choose SAM3. Explicit invalid, unsupported,
    /// or unavailable choices must fail; do not silently substitute another tracker.</summary>
    public static BundledModelManifestEntry Resolve(BundledModelManifestRegistry registry, string? selection)
    {
        ArgumentNullException.ThrowIfNull(registry);
        string selected = selection ?? PreferredTracker;
        if (!registry.TryResolve(selected, out var resolution) || resolution is null)
        {
            throw new InvalidOperationException($"Visual tracker '{selected}' is not registered.");
        }

        var entry = resolution.Entry;
        if (entry.Task != "visual-tracking" ||
            !entry.Capabilities.Contains("video-mask-tracking", StringComparer.Ordinal) ||
            !entry.WorkerManagedAsset || !entry.ExplicitSelectionOnly || !entry.CommercialAllowed ||
            !entry.CommercialSafeMode || entry.Deprecated ||
            entry.Revision is not { Length: 40 } revision || !revision.All(char.IsAsciiHexDigit) ||
            !entry.DownloadFileHashes.TryGetValue("model.safetensors", out string? checkpoint) ||
            checkpoint.Length != 64 || !checkpoint.All(char.IsAsciiHexDigit) ||
            !string.Equals(entry.Sha256, checkpoint, StringComparison.OrdinalIgnoreCase) ||
            entry.DownloadFileHashes.Count < 2 || entry.DownloadMirrors.Count != 0 ||
            entry.DownloadFileMirrors.Count != 0)
        {
            throw new InvalidOperationException($"Model '{selected}' is not an eligible pinned visual-tracking worker asset.");
        }

        return entry;
    }
}
