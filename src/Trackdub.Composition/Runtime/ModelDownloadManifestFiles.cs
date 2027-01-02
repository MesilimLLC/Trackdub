using System.Diagnostics.CodeAnalysis;
using System.Globalization;
using Trackdub.Inference.Apple;
using Trackdub.Inference.Runtime.ModelManifest;

namespace Trackdub.Composition.Runtime;

internal static class ModelDownloadManifestFiles
{
    public const string DisableMirrorsEnv = "TRACKDUB_DISABLE_MODEL_MIRRORS";
    public const string MirrorBaseUrlOverrideEnv = "TRACKDUB_MODEL_MIRROR_BASE_URL";
    public const string MirrorLayoutOverrideEnv = "TRACKDUB_MODEL_MIRROR_LAYOUT";
    private const string DefaultMirrorLayout = "content-addressed-sha256";
    private const string CacheInstalledRevision = "cache-installed";
    private static readonly string[] MutableMirrorPathMarkers = ["/latest", "latest.txt", "/resolve/main/", "/resolve/master/"];

    internal sealed record ModelDownloadCandidate(
        Uri? SourceUri,
        string? HuggingFaceModelId,
        string? Revision,
        string Description,
        bool IsMirror);

    public static IReadOnlyList<string> ResolveRequiredFiles(BundledModelManifestEntry entry) =>
        ResolveRequiredFiles(entry, variantAlias: null);

    public static IReadOnlyList<string> ResolveRequiredFiles(
        BundledModelManifestEntry entry,
        string? variantAlias)
    {
        if (string.IsNullOrWhiteSpace(variantAlias))
        {
            var files = new List<string>();
            AddFiles(files, entry.DownloadFiles);

            foreach (BundledModelManifestVariant variant in ResolveDefaultDownloadVariants(entry))
            {
                AddFiles(files, variant.DownloadFiles);
                AddFiles(files, [Path.GetRelativePath(entry.RootDirectory, variant.EntryPath)]);
            }

            if (ManifestBenchmarkEntrySelection.ShouldRequireDefaultBenchmarkEntry(entry))
            {
                AddFiles(files, [Path.GetRelativePath(entry.RootDirectory, entry.DefaultBenchmarkEntryPath)]);
            }

            return files
                .Select(NormalizeRelativePath)
                .Distinct(StringComparer.OrdinalIgnoreCase)
                .ToArray();
        }

        return ResolveRequiredFilesForVariant(entry, variantAlias.Trim());
    }

    /// <summary>
    /// Required files for an existing cache. When the declared default benchmark file is
    /// absent and a published variant file is present, that installed variant stands in
    /// for the default so variant-only caches stay verifiable.
    /// </summary>
    public static IReadOnlyList<string> ResolveRequiredFilesForInstalledRoot(
        BundledModelManifestEntry entry,
        string modelRootDirectory,
        string? variantAlias = null)
    {
        ArgumentNullException.ThrowIfNull(entry);
        ArgumentException.ThrowIfNullOrWhiteSpace(modelRootDirectory);

        IReadOnlyList<string> requiredFiles = ResolveRequiredFiles(entry, variantAlias);
        if (!string.IsNullOrWhiteSpace(variantAlias))
        {
            return requiredFiles;
        }

        string defaultRelativePath = ManifestBenchmarkEntrySelection.GetDefaultBenchmarkRelativePath(entry);
        if (!requiredFiles.Contains(defaultRelativePath, StringComparer.OrdinalIgnoreCase)
            || File.Exists(Path.Join(modelRootDirectory, defaultRelativePath)))
        {
            return requiredFiles;
        }

        string? installedRelativePath = ManifestBenchmarkEntrySelection.TryResolveInstalledBenchmarkRelativePath(
            entry,
            modelRootDirectory);
        if (installedRelativePath is null
            || installedRelativePath.Equals(defaultRelativePath, StringComparison.OrdinalIgnoreCase))
        {
            return requiredFiles;
        }

        IReadOnlyList<string> substitutedFiles = ResolveInstalledVariantRequiredFiles(entry, installedRelativePath);

        // The installed variant stands in for the default variant, so drop the default
        // variant's complete file set (not just its benchmark entry) unless the
        // substituted variant also requires the file. Otherwise a DIN-only install
        // keeps the default variant's companion files (config, decoder, tokenizer)
        // in the required set and verification reports a complete install as corrupt.
        var substitutedSet = new HashSet<string>(substitutedFiles, StringComparer.OrdinalIgnoreCase);
        var excludedFiles = new HashSet<string>(StringComparer.OrdinalIgnoreCase) { defaultRelativePath };
        foreach (BundledModelManifestVariant defaultVariant in ResolveDefaultDownloadVariants(entry))
        {
            foreach (string file in defaultVariant.DownloadFiles)
            {
                excludedFiles.Add(NormalizeRelativePath(file));
            }

            excludedFiles.Add(NormalizeRelativePath(Path.GetRelativePath(entry.RootDirectory, defaultVariant.EntryPath)));
        }

        excludedFiles.ExceptWith(substitutedSet);

        return requiredFiles
            .Where(path => !excludedFiles.Contains(path))
            .Concat(substitutedFiles)
            .Distinct(StringComparer.OrdinalIgnoreCase)
            .ToArray();
    }

    private static IReadOnlyList<string> ResolveInstalledVariantRequiredFiles(
        BundledModelManifestEntry entry,
        string installedRelativePath)
    {
        BundledModelManifestVariant? variant = entry.Variants.FirstOrDefault(candidate =>
            ManifestBenchmarkEntrySelection.NormalizeRelativePath(entry, candidate.EntryPath)
                .Equals(installedRelativePath, StringComparison.OrdinalIgnoreCase));
        return variant is null
            ? [installedRelativePath]
            : ResolveRequiredFilesForVariant(entry, variant.Alias);
    }

    internal static IReadOnlyList<string> ResolveRequiredFilesForVariant(
        BundledModelManifestEntry entry,
        string variantAlias,
        string? entryRelativePathOverride = null)
    {
        var files = new List<string>();
        AddFiles(files, entry.DownloadFiles);

        BundledModelManifestVariant? variant = entry.Variants.FirstOrDefault(candidate =>
            candidate.Alias.Equals(variantAlias, StringComparison.OrdinalIgnoreCase));
        if (variant is not null)
        {
            AddFiles(files, variant.DownloadFiles);
            string entryPath = string.IsNullOrWhiteSpace(entryRelativePathOverride)
                ? Path.GetRelativePath(entry.RootDirectory, variant.EntryPath)
                : entryRelativePathOverride;
            AddFiles(files, [entryPath]);
        }
        else if (string.IsNullOrWhiteSpace(variantAlias) ||
                 variantAlias.Equals("default", StringComparison.OrdinalIgnoreCase))
        {
            // The synthetic "default" alias (emitted by RuntimePlanFactory for every model,
            // including those with no declared variants) resolves to the benchmark entry,
            // mirroring ResolveSelectedEntryRelativePath. Only genuinely unknown named
            // variants fall through to the throw below.
            string entryPath = string.IsNullOrWhiteSpace(entryRelativePathOverride)
                ? Path.GetRelativePath(entry.RootDirectory, entry.DefaultBenchmarkEntryPath)
                : entryRelativePathOverride;
            AddFiles(files, [entryPath]);
        }
        else
        {
            throw new InvalidOperationException(
                $"Manifest variant alias '{variantAlias}' is not defined for model '{entry.ModelId}'.");
        }

        return files
            .Select(NormalizeRelativePath)
            .Distinct(StringComparer.OrdinalIgnoreCase)
            .ToArray();
    }

    /// <summary>
    /// The generic model-manager gate: commercial use is allowed and verified or risk-accepted, and acquisition is not
    /// delegated to a native worker (MODEL_LICENSE_POLICY.md, accepted-risk exception).
    /// </summary>
    public static bool IsCommerciallyCleared(BundledModelManifestEntry entry) =>
        !entry.WorkerManagedAsset && entry.CommercialAllowed && entry.CommercialSafeMode;

    /// <summary>
    /// True when the entry is installed by its owning worker (worker-managed) or by the OS
    /// (OS-managed) rather than the generic downloader. Such assets may never flow through the
    /// generic download path — including mirrors — even when a license separately permits
    /// redistribution. Licensing rights are independent of the acquisition mechanism.
    /// </summary>
    public static bool IsManagedAsset(BundledModelManifestEntry entry) =>
        entry.OsManagedAsset || entry.WorkerManagedAsset;

    public static string DescribeGateRefusal(BundledModelManifestEntry entry) =>
        entry.OsManagedAsset
            ? $"Model '{entry.ModelId}' is managed and installed by the operating system and cannot be installed by the generic model downloader."
            : entry.WorkerManagedAsset
                ? $"Model '{entry.ModelId}' is acquired by its native worker and cannot be installed by the generic model downloader."
                : $"Model '{entry.ModelId}' is not cleared for commercial use (it needs commercial_allowed with commercial_use_verified or a recorded risk_acceptance); it cannot be downloaded.";

    public static bool CanAutoDownloadAll(BundledModelManifestEntry entry) =>
        !IsManagedAsset(entry) &&
        !IsAppleWorkerManaged(entry) &&
        IsCommerciallyCleared(entry) &&
        entry.RedistributionAllowed &&
        ResolveRequiredFiles(entry).All(relativePath => CanAutoDownloadFile(entry, relativePath));

    public static bool CanAutoDownloadFile(BundledModelManifestEntry entry, string relativePath,
        string? mirrorBaseUrlOverride = null, bool? disableMirrors = null)
    {
        if (IsManagedAsset(entry) || IsAppleWorkerManaged(entry) || !IsCommerciallyCleared(entry))
            return false;
        string relative = NormalizeRelativePath(relativePath);
        string? expected = ResolveExpectedSha256(entry, relative, NormalizeRelativePath(Path.GetRelativePath(entry.RootDirectory, entry.DefaultBenchmarkEntryPath)));
        // Derived artifacts may have no public upstream graph. Only advertise acquisition when
        // a concrete eligible mirror is configured; do not invent a repository-file fallback.
        return ResolveDownloadCandidates(entry, relative, expected, mirrorBaseUrlOverride, disableMirrors).Count > 0;
    }

    /// <summary>
    /// Apple-native engine families are acquired by the Apple worker, which maintains its own
    /// cache and pinned-file set. The generic downloader must not claim them.
    /// </summary>
    private static bool IsAppleWorkerManaged(BundledModelManifestEntry entry) =>
        string.Equals(entry.EngineFamily, AppleWorkerConstants.SpeechAnalyzerEngineFamily, StringComparison.OrdinalIgnoreCase) ||
        string.Equals(entry.EngineFamily, AppleWorkerConstants.FluidAudioEngineFamily, StringComparison.OrdinalIgnoreCase) ||
        string.Equals(entry.EngineFamily, AppleWorkerConstants.MlxQwen3TranslationEngineFamily, StringComparison.OrdinalIgnoreCase) ||
        string.Equals(entry.EngineFamily, AppleWorkerConstants.MlxQwen3TtsEngineFamily, StringComparison.OrdinalIgnoreCase);

    public static bool CanDownloadFromHuggingFace(BundledModelManifestEntry entry) =>
        !entry.Revision.Equals(CacheInstalledRevision, StringComparison.OrdinalIgnoreCase) &&
        Uri.TryCreate(entry.SourceUrl, UriKind.Absolute, out Uri? sourceUri) &&
        sourceUri.Host.Equals("huggingface.co", StringComparison.OrdinalIgnoreCase);

    public static string ResolveHuggingFaceModelId(BundledModelManifestEntry entry)
    {
        Uri.TryCreate(entry.SourceUrl, UriKind.Absolute, out Uri? sourceUri);
        return sourceUri!.AbsolutePath.TrimStart('/');
    }

    public static string ResolveDownloadSourceDescription(BundledModelManifestEntry entry, string relativePath) =>
        TryResolveExternalDownloadSource(entry, relativePath, out Uri? sourceUri)
            ? RedactUriForLog(sourceUri)
            : CanDownloadFromHuggingFace(entry)
                ? RedactUriForLog(new Uri(entry.SourceUrl))
                : "no configured downloadable source";

    /// <summary>
    /// Resolves the pinned SHA-256 for a required cache file.
    /// Per-file hashes cover optional variants (for example Kokoro fp16/q8f16).
    /// Sidecar files such as tokenizers and voice packs stay required on disk
    /// without a digest unless they are the hash-anchor entry.
    /// </summary>
    public static string? ResolveExpectedSha256(
        BundledModelManifestEntry entry,
        string normalizedRelativePath,
        string hashAnchorRelativePath)
    {
        ArgumentNullException.ThrowIfNull(entry);
        ArgumentException.ThrowIfNullOrWhiteSpace(normalizedRelativePath);
        ArgumentException.ThrowIfNullOrWhiteSpace(hashAnchorRelativePath);

        if (entry.DownloadFileHashes.TryGetValue(normalizedRelativePath, out string? fileHash) &&
            !string.IsNullOrWhiteSpace(fileHash))
        {
            return fileHash;
        }

        return normalizedRelativePath.Equals(hashAnchorRelativePath, StringComparison.OrdinalIgnoreCase)
            ? entry.Sha256
            : null;
    }

    /// <summary>
    /// Cache records store the manifest identity hash (benchmark entry), not the
    /// digest of whichever sidecar happened to be verified last.
    /// </summary>
    public static string ResolveCacheIdentitySha256(
        BundledModelManifestEntry entry,
        string? verifiedFileSha256 = null) =>
        ManifestBenchmarkEntrySelection.ResolveCacheIdentitySha256(entry, verifiedFileSha256);

    public static bool TryResolveExternalDownloadSource(
        BundledModelManifestEntry entry,
        string relativePath,
        [NotNullWhen(true)] out Uri? sourceUri)
    {
        sourceUri = null;
        string normalizedRelativePath = NormalizeRelativePath(relativePath);
        if (!entry.DownloadFileSources.TryGetValue(normalizedRelativePath, out string? source) ||
            !Uri.TryCreate(source, UriKind.Absolute, out Uri? uri) ||
            uri.Scheme is not ("http" or "https"))
        {
            return false;
        }

        sourceUri = uri;
        return true;
    }

    public static IReadOnlyList<ModelDownloadCandidate> ResolveDownloadCandidates(
        BundledModelManifestEntry entry,
        string relativePath,
        string? expectedSha256,
        string? mirrorBaseUrlOverride = null,
        bool? disableMirrors = null)
    {
        ArgumentNullException.ThrowIfNull(entry);
        if (IsManagedAsset(entry))
        {
            // Managed assets are installed by their owning worker; the generic downloader
            // must never resolve sources for them, whatever the mirror/redistribution settings say.
            return [];
        }

        string normalizedRelativePath = NormalizeRelativePath(relativePath);
        var candidates = new List<ModelDownloadCandidate>();
        var seenUris = new HashSet<string>(StringComparer.Ordinal);

        bool mirrorsDisabled = disableMirrors ?? IsEnvTruthy(Environment.GetEnvironmentVariable(DisableMirrorsEnv));
        string? effectiveOverride = string.IsNullOrWhiteSpace(mirrorBaseUrlOverride)
            ? Environment.GetEnvironmentVariable(MirrorBaseUrlOverrideEnv)
            : mirrorBaseUrlOverride;

        if (!mirrorsDisabled &&
            IsCommerciallyCleared(entry) &&
            entry.RedistributionAllowed &&
            !string.IsNullOrWhiteSpace(expectedSha256))
        {
            string shaLower = expectedSha256.Trim().ToLowerInvariant();
            bool validSha = shaLower.Length == 64 && shaLower.All(static c =>
                c is (>= '0' and <= '9') or (>= 'a' and <= 'f'));

            if (validSha &&
                entry.DownloadFileMirrors.TryGetValue(normalizedRelativePath, out IReadOnlyList<string>? explicitMirrors))
            {
                foreach (string mirrorUrl in explicitMirrors)
                {
                    if (TryValidateMirrorUri(mirrorUrl, out Uri? uri) && seenUris.Add(uri.AbsoluteUri))
                    {
                        candidates.Add(new ModelDownloadCandidate(uri, null, null, RedactUriForLog(uri), IsMirror: true));
                    }
                }
            }

            if (validSha)
            {
                ModelDownloadMirror[] enabledMirrors = entry.DownloadMirrors
                    .Where(static m => m.Enabled)
                    .OrderBy(static m => m.Priority)
                    .ToArray();

                if (enabledMirrors.Length > 0)
                {
                    foreach (ModelDownloadMirror mirror in enabledMirrors)
                    {
                        string baseUrl = !string.IsNullOrWhiteSpace(effectiveOverride)
                            ? effectiveOverride.Trim()
                            : mirror.BaseUrl;
                        string candidateUrl = FormatMirrorObjectUrl(baseUrl, mirror.Layout, shaLower);
                        if (TryValidateMirrorUri(candidateUrl, out Uri? uri) && seenUris.Add(uri.AbsoluteUri))
                        {
                            candidates.Add(new ModelDownloadCandidate(uri, null, null, RedactUriForLog(uri), IsMirror: true));
                        }
                    }
                }
                else if (!string.IsNullOrWhiteSpace(effectiveOverride))
                {
                    string? layout = Environment.GetEnvironmentVariable(MirrorLayoutOverrideEnv)?.Trim();
                    if (string.IsNullOrWhiteSpace(layout))
                    {
                        layout = DefaultMirrorLayout;
                    }

                    string candidateUrl = FormatMirrorObjectUrl(effectiveOverride.Trim(), layout, shaLower);
                    if (TryValidateMirrorUri(candidateUrl, out Uri? uri) && seenUris.Add(uri.AbsoluteUri))
                    {
                        candidates.Add(new ModelDownloadCandidate(uri, null, null, RedactUriForLog(uri), IsMirror: true));
                    }
                }
            }
        }

        if (TryResolveExternalDownloadSource(entry, normalizedRelativePath, out Uri? externalUri) &&
            seenUris.Add(externalUri.AbsoluteUri))
        {
            candidates.Add(new ModelDownloadCandidate(externalUri, null, null, RedactUriForLog(externalUri), IsMirror: false));
        }
        else if (CanDownloadFromHuggingFace(entry))
        {
            string hfModelId = ResolveHuggingFaceModelId(entry);
            string? revision = string.IsNullOrWhiteSpace(entry.Revision) ? null : entry.Revision;
            candidates.Add(new ModelDownloadCandidate(
                null,
                hfModelId,
                revision,
                RedactUriForLog(new Uri(entry.SourceUrl)),
                IsMirror: false));
        }

        return candidates;
    }

    internal static string FormatMirrorObjectUrl(string baseUrl, string layout, string sha256Lower)
    {
        string objectPath = layout.Equals("flat-sha256", StringComparison.OrdinalIgnoreCase)
            ? sha256Lower
            : $"{sha256Lower[..2]}/{sha256Lower}";
        if (!Uri.TryCreate(baseUrl, UriKind.Absolute, out Uri? baseUri))
        {
            return $"{baseUrl.TrimEnd('/')}/{objectPath}";
        }

        // The object path goes before any query or fragment on the base, so the request targets the object.
        var builder = new UriBuilder(baseUri) { Path = $"{baseUri.AbsolutePath.TrimEnd('/')}/{objectPath}" };
        return builder.Uri.AbsoluteUri;
    }

    /// <summary>
    /// Strips query strings and fragments (e.g. Azure Blob SAS tokens) before emitting a URI
    /// into logs, errors, or benchmark reports.
    /// </summary>
    internal static string RedactUriForLog(Uri uri)
    {
        ArgumentNullException.ThrowIfNull(uri);
        return uri.IsAbsoluteUri ? uri.GetComponents(UriComponents.SchemeAndServer | UriComponents.Path, UriFormat.UriEscaped) : "[relative URI]";
    }

    internal static bool TryValidateMirrorUri(string url, [NotNullWhen(true)] out Uri? uri)
    {
        uri = null;
        if (string.IsNullOrWhiteSpace(url) || !Uri.TryCreate(url, UriKind.Absolute, out Uri? candidate))
        {
            return false;
        }

        bool isHttps = string.Equals(candidate.Scheme, "https", StringComparison.OrdinalIgnoreCase);
        bool isLoopbackHttp = string.Equals(candidate.Scheme, "http", StringComparison.OrdinalIgnoreCase) &&
                              candidate.IsLoopback;
        if (!isHttps && !isLoopbackHttp)
        {
            return false;
        }

        string host = candidate.Host.ToLowerInvariant().TrimEnd('.');
        if (host == "r2.dev" || host.EndsWith(".r2.dev", StringComparison.Ordinal))
        {
            return false;
        }

        // A signed Azure Blob URL with a known expired expiry cannot serve any file.
        // Drop it before network probes, retries or staged downloads. Do not inspect or log the signature.
        if (host.EndsWith(".blob.core.windows.net", StringComparison.Ordinal) && HasExpiredAzureSas(candidate))
        {
            return false;
        }

        string pathLower = candidate.AbsolutePath.ToLowerInvariant();
        foreach (string marker in MutableMirrorPathMarkers)
        {
            if (pathLower.Contains(marker, StringComparison.Ordinal))
            {
                return false;
            }
        }

        uri = candidate;
        return true;
    }

    private static bool HasExpiredAzureSas(Uri uri)
    {
        string? expiry = null;
        bool hasSignature = false;
        foreach (string parameter in uri.Query.TrimStart('?').Split('&', StringSplitOptions.RemoveEmptyEntries))
        {
            int separator = parameter.IndexOf('=');
            string name = Uri.UnescapeDataString(separator >= 0 ? parameter[..separator] : parameter);
            if (separator <= 0)
            {
                if (name.Equals("sig", StringComparison.OrdinalIgnoreCase) ||
                    name.Equals("se", StringComparison.OrdinalIgnoreCase)) return false;
                continue;
            }
            if (name.Equals("sig", StringComparison.OrdinalIgnoreCase))
            {
                if (hasSignature || separator == parameter.Length - 1) return false;
                hasSignature = true;
            }
            else if (name.Equals("se", StringComparison.OrdinalIgnoreCase))
            {
                // Ambiguous duplicate fields or an unknown encoding must use normal server validation.
                if (expiry is not null) return false;
                expiry = Uri.UnescapeDataString(parameter[(separator + 1)..]);
            }
        }

        return hasSignature && expiry is not null &&
            DateTimeOffset.TryParseExact(expiry,
                ["yyyy-MM-dd'T'HH:mm:ss'Z'", "yyyy-MM-dd'T'HH:mm:ss.FFFFFFF'Z'",
                    "yyyy-MM-dd'T'HH:mm:sszzz", "yyyy-MM-dd'T'HH:mm:ss.FFFFFFFzzz"],
                CultureInfo.InvariantCulture,
                DateTimeStyles.AssumeUniversal | DateTimeStyles.AdjustToUniversal, out DateTimeOffset expiresAt) &&
            expiresAt <= DateTimeOffset.UtcNow;
    }

    private static bool IsEnvTruthy(string? value) =>
        value?.Trim().ToLowerInvariant() is "1" or "true" or "yes" or "on";

    private static IEnumerable<BundledModelManifestVariant> ResolveDefaultDownloadVariants(BundledModelManifestEntry entry)
    {
        // Only the variant marked as default augments base-model downloads. Model-lab / Olive
        // optimized variants (e.g. trt-rtx-fp16) are local-only and must not be pulled from HF.
        // Prefer the explicit IsDefault flag; fall back to the legacy "default" alias for
        // manifests that have not yet adopted the flag. ModelManifestLoader validates that at
        // most one variant sets IsDefault=true, so the selection is unambiguous.
        BundledModelManifestVariant? defaultVariant =
            entry.Variants.FirstOrDefault(variant => variant.IsDefault)
            ?? entry.Variants.FirstOrDefault(variant =>
                variant.Alias.Equals("default", StringComparison.OrdinalIgnoreCase));
        if (defaultVariant is not null)
        {
            yield return defaultVariant;
        }
    }

    private static void AddFiles(ICollection<string> files, IEnumerable<string> paths)
    {
        foreach (string path in paths)
        {
            if (!string.IsNullOrWhiteSpace(path))
            {
                files.Add(path);
            }
        }
    }

    private static string NormalizeRelativePath(string path)
    {
        string normalized = path.Replace('\\', '/').Trim('/');
        if (string.IsNullOrWhiteSpace(normalized))
        {
            throw new InvalidOperationException("Download file path is empty.");
        }

        if (Path.IsPathRooted(normalized))
        {
            throw new InvalidOperationException("Download file path must be relative.");
        }

        if (normalized.Split('/').Any(part => part is "." or ".." || string.IsNullOrWhiteSpace(part)))
        {
            throw new InvalidOperationException("Download file path must not contain '.' or '..' segments.");
        }

        return normalized;
    }
}
