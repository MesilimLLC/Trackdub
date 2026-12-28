using System.Security.Cryptography;
using System.Text;
using Trackdub.Composition.Runtime;
using Trackdub.Contracts;
using Trackdub.Contracts.Licensing;
using Trackdub.Domain;
using Trackdub.Inference.Runtime.ModelManifest;
using Trackdub.Infrastructure.Persistence.Repositories;
using Trackdub.Infrastructure.Settings;

namespace Trackdub.Composition.Tests;

public sealed class ModelDownloadMirrorFallbackTests : IDisposable
{
    private const string ModelId = "example/model";
    private const string ModelFile = "model.onnx";
    private const string MirrorBaseUrl = "https://models.trackdub.com/blobs/sha256";
    private const string PinnedRevision = "e71cae966052b992a7eca6b17738916ce0eca4ec";

    private static readonly byte[] ValidPayload = Encoding.UTF8.GetBytes("verified-model-bytes-for-mirror-test");
    private static readonly byte[] CorruptPayload = Encoding.UTF8.GetBytes("corrupt-model-bytes");
    private static readonly string ValidSha256 = Convert.ToHexString(SHA256.HashData(ValidPayload)).ToLowerInvariant();
    private static readonly string ExpectedMirrorUrl = $"{MirrorBaseUrl}/{ValidSha256[..2]}/{ValidSha256}";

    private readonly string tempRoot = Path.Join(
        Path.GetTempPath(),
        "Trackdub.ModelDownloadMirrorFallback.Tests",
        Guid.NewGuid().ToString("N"));

    [Fact]
    public async Task DownloadAsync_MirrorSucceedsWithValidHash_UsesMirrorWithoutCallingHuggingFace()
    {
        (BundledModelManifestRegistry registry, TrackdubStoragePaths storagePaths) = CreateRegistry();
        var downloader = new ScriptedDownloader(
            onDownloadUri: (uri, dest) =>
            {
                Assert.Equal(ExpectedMirrorUrl, uri.AbsoluteUri);
                File.WriteAllBytes(dest, ValidPayload);
                return true;
            },
            onDownloadHf: (_, _, _, _) => throw new InvalidOperationException("Hugging Face fallback should not be called."));

        using var orchestrator = new ModelDownloadOrchestrator(
            registry,
            new LocalModelCacheRecordStore(storagePaths),
            downloader,
            storagePaths);

        ModelDownloadResult result = await orchestrator.DownloadAsync(ModelId, cancellationToken: TestContext.Current.CancellationToken);

        Assert.True(result.Success, result.FailureReason);
        Assert.Equal(ModelCacheState.Installed, result.NewState);
        Assert.Equal(1, downloader.UriCalls);
        Assert.Equal(0, downloader.HfCalls);
        string destPath = Path.Join(storagePaths.ModelCacheDirectory, "example", "model", ModelFile);
        Assert.Equal(ValidPayload, await File.ReadAllBytesAsync(destPath, TestContext.Current.CancellationToken));
    }

    [Fact]
    public async Task DownloadAsync_MirrorReturnsCorruptBytes_RejectsStagedFileAndFallsBackToHuggingFace()
    {
        (BundledModelManifestRegistry registry, TrackdubStoragePaths storagePaths) = CreateRegistry();
        var downloader = new ScriptedDownloader(
            onDownloadUri: (_, dest) =>
            {
                File.WriteAllBytes(dest, CorruptPayload);
                return true;
            },
            onDownloadHf: (id, file, dest, rev) =>
            {
                Assert.Equal(ModelId, id);
                Assert.Equal(ModelFile, file);
                Assert.Equal(PinnedRevision, rev);
                File.WriteAllBytes(dest, ValidPayload);
                return true;
            });

        using var orchestrator = new ModelDownloadOrchestrator(
            registry,
            new LocalModelCacheRecordStore(storagePaths),
            downloader,
            storagePaths);

        ModelDownloadResult result = await orchestrator.DownloadAsync(ModelId, cancellationToken: TestContext.Current.CancellationToken);

        Assert.True(result.Success, result.FailureReason);
        Assert.Equal(1, downloader.UriCalls);
        Assert.Equal(1, downloader.HfCalls);
        string destPath = Path.Join(storagePaths.ModelCacheDirectory, "example", "model", ModelFile);
        Assert.Equal(ValidPayload, await File.ReadAllBytesAsync(destPath, TestContext.Current.CancellationToken));
        Assert.False(File.Exists($"{destPath}.staged"));
    }

    [Fact]
    public async Task DownloadAsync_AllSourcesReturnCorruptBytes_FailsCorruptWithoutPublishing()
    {
        (BundledModelManifestRegistry registry, TrackdubStoragePaths storagePaths) = CreateRegistry();
        var downloader = new ScriptedDownloader(
            onDownloadUri: (_, dest) =>
            {
                File.WriteAllBytes(dest, CorruptPayload);
                return true;
            },
            onDownloadHf: (_, _, dest, _) =>
            {
                File.WriteAllBytes(dest, CorruptPayload);
                return true;
            });

        using var orchestrator = new ModelDownloadOrchestrator(
            registry,
            new LocalModelCacheRecordStore(storagePaths),
            downloader,
            storagePaths);

        ModelDownloadResult result = await orchestrator.DownloadAsync(ModelId, cancellationToken: TestContext.Current.CancellationToken);

        Assert.False(result.Success);
        Assert.Equal(ModelCacheState.Corrupt, result.NewState);
        string destPath = Path.Join(storagePaths.ModelCacheDirectory, "example", "model", ModelFile);
        Assert.False(File.Exists(destPath));
        Assert.False(File.Exists($"{destPath}.staged"));
    }

    [Fact]
    public async Task DownloadAsync_MirrorUnavailable_FallsBackToPinnedHuggingFace()
    {
        (BundledModelManifestRegistry registry, TrackdubStoragePaths storagePaths) = CreateRegistry();
        var downloader = new ScriptedDownloader(
            onDownloadUri: (_, _) => false,
            onDownloadHf: (_, _, dest, rev) =>
            {
                Assert.Equal(PinnedRevision, rev);
                File.WriteAllBytes(dest, ValidPayload);
                return true;
            });

        using var orchestrator = new ModelDownloadOrchestrator(
            registry,
            new LocalModelCacheRecordStore(storagePaths),
            downloader,
            storagePaths);

        ModelDownloadResult result = await orchestrator.DownloadAsync(ModelId, cancellationToken: TestContext.Current.CancellationToken);

        Assert.True(result.Success, result.FailureReason);
        Assert.Equal(1, downloader.UriCalls);
        Assert.Equal(1, downloader.HfCalls);
    }

    [Fact]
    public async Task DownloadAsync_CacheHit_MakesZeroDownloadCalls()
    {
        (BundledModelManifestRegistry registry, TrackdubStoragePaths storagePaths) = CreateRegistry();
        var downloader = new ScriptedDownloader(
            onDownloadUri: (_, dest) =>
            {
                File.WriteAllBytes(dest, ValidPayload);
                return true;
            },
            onDownloadHf: (_, _, _, _) => false);

        using var orchestrator = new ModelDownloadOrchestrator(
            registry,
            new LocalModelCacheRecordStore(storagePaths),
            downloader,
            storagePaths);

        ModelDownloadResult first = await orchestrator.DownloadAsync(ModelId, cancellationToken: TestContext.Current.CancellationToken);
        Assert.True(first.Success, first.FailureReason);

        ModelDownloadResult second = await orchestrator.DownloadAsync(ModelId, cancellationToken: TestContext.Current.CancellationToken);
        Assert.True(second.Success, second.FailureReason);
        Assert.Equal(1, downloader.UriCalls);
        Assert.Equal(0, downloader.HfCalls);
    }

    [Fact]
    public async Task DownloadAsync_MissingAcrossAllSources_FailsCleanly()
    {
        (BundledModelManifestRegistry registry, TrackdubStoragePaths storagePaths) = CreateRegistry();
        var downloader = new ScriptedDownloader(
            onDownloadUri: (_, _) => false,
            onDownloadHf: (_, _, _, _) => false);

        using var orchestrator = new ModelDownloadOrchestrator(
            registry,
            new LocalModelCacheRecordStore(storagePaths),
            downloader,
            storagePaths);

        ModelDownloadResult result = await orchestrator.DownloadAsync(ModelId, cancellationToken: TestContext.Current.CancellationToken);

        Assert.False(result.Success);
        Assert.Equal(1, downloader.UriCalls);
        Assert.Equal(1, downloader.HfCalls);
        string destPath = Path.Join(storagePaths.ModelCacheDirectory, "example", "model", ModelFile);
        Assert.False(File.Exists(destPath));
    }

    [Fact]
    public void ResolveDownloadCandidates_excludes_worker_managed_assets_even_when_redistribution_is_allowed()
    {
        // Acquisition mechanism is independent of licensing rights: a worker-managed entry
        // whose license permits redistribution must still never reach the generic downloader.
        (BundledModelManifestRegistry registry, _) = CreateRegistry(redistributionAllowed: true, workerManaged: true, includeMirrors: false);
        BundledModelManifestEntry entry = Assert.Single(registry.Entries);
        Assert.True(entry.WorkerManagedAsset);
        Assert.True(entry.RedistributionAllowed);

        Assert.Empty(ModelDownloadManifestFiles.ResolveDownloadCandidates(entry, ModelFile, ValidSha256));
    }

    [Fact]
    public void ResolveDownloadCandidates_excludes_os_managed_assets()
    {
        // An OS-managed entry with an HF source URL would otherwise produce a direct
        // download candidate; the generic downloader must never offer it.
        (BundledModelManifestRegistry registry, _) = CreateOsManagedRegistry();
        BundledModelManifestEntry entry = Assert.Single(registry.Entries);
        Assert.True(entry.OsManagedAsset);

        Assert.Empty(ModelDownloadManifestFiles.ResolveDownloadCandidates(entry, "model.onnx", ValidSha256));
    }

    [Fact]
    public void CanAutoDownload_excludes_managed_assets_even_when_redistribution_is_allowed()
    {
        (BundledModelManifestRegistry registry, _) = CreateRegistry(redistributionAllowed: true, workerManaged: true, includeMirrors: false);
        BundledModelManifestEntry entry = Assert.Single(registry.Entries);

        Assert.True(ModelDownloadManifestFiles.IsManagedAsset(entry));
        Assert.False(ModelDownloadManifestFiles.CanAutoDownloadAll(entry));
        Assert.False(ModelDownloadManifestFiles.CanAutoDownloadFile(entry, ModelFile));
    }

    [Fact]
    public void ResolveDownloadCandidates_RejectsNonRedistributableAndMutableAndR2DevMirrors()
    {
        (BundledModelManifestRegistry registry, _) = CreateRegistry(redistributionAllowed: false);
        BundledModelManifestEntry entry = Assert.Single(registry.Entries);
        IReadOnlyList<ModelDownloadManifestFiles.ModelDownloadCandidate> candidates =
            ModelDownloadManifestFiles.ResolveDownloadCandidates(entry, ModelFile, ValidSha256);

        Assert.DoesNotContain(candidates, c => c.IsMirror);
        Assert.False(ModelDownloadManifestFiles.TryValidateMirrorUri("https://pub-123.r2.dev/blobs/sha256/aa/bb", out _));
        Assert.False(ModelDownloadManifestFiles.TryValidateMirrorUri("https://models.trackdub.com/models/latest.txt", out _));
        Assert.False(ModelDownloadManifestFiles.TryValidateMirrorUri("http://models.trackdub.com/blobs/sha256/aa/bb", out _));
        Assert.True(ModelDownloadManifestFiles.TryValidateMirrorUri("http://127.0.0.1:8080/blobs/sha256/aa/bb", out _));
    }

    [Fact]
    public void FormatMirrorObjectUrl_places_the_object_path_before_base_query_and_fragment()
    {
        Assert.Equal(
            $"https://models.trackdub.com/blobs/{ValidSha256}?token=abc",
            ModelDownloadManifestFiles.FormatMirrorObjectUrl(
                "https://models.trackdub.com/blobs?token=abc", "flat-sha256", ValidSha256));
        Assert.Equal(
            $"https://models.trackdub.com/blobs/sha256/{ValidSha256[..2]}/{ValidSha256}?token=abc",
            ModelDownloadManifestFiles.FormatMirrorObjectUrl(
                "https://models.trackdub.com/blobs/sha256/?token=abc", "content-addressed-sha256", ValidSha256));
        Assert.Equal(
            $"https://models.trackdub.com/blobs/{ValidSha256}#frag",
            ModelDownloadManifestFiles.FormatMirrorObjectUrl(
                "https://models.trackdub.com/blobs#frag", "flat-sha256", ValidSha256));
    }

    [Fact]
    public void TryValidateMirrorUri_rejects_r2_dev_hosts_written_with_a_trailing_dot()
    {
        Assert.False(ModelDownloadManifestFiles.TryValidateMirrorUri("https://pub-123.r2.dev./blobs/sha256/aa/bb", out _));
        Assert.False(ModelDownloadManifestFiles.TryValidateMirrorUri("https://r2.dev./blobs/sha256/aa/bb", out _));
    }

    [Fact]
    public void ResolveDownloadCandidates_rejects_a_malformed_mirror_override_without_throwing()
    {
        (BundledModelManifestRegistry registry, _) = CreateRegistry();
        BundledModelManifestEntry entry = Assert.Single(registry.Entries);

        IReadOnlyList<ModelDownloadManifestFiles.ModelDownloadCandidate> candidates =
            ModelDownloadManifestFiles.ResolveDownloadCandidates(
                entry, ModelFile, ValidSha256, mirrorBaseUrlOverride: "not a url");

        Assert.DoesNotContain(candidates, c => c.IsMirror);
        Assert.Contains(candidates, c => c.HuggingFaceModelId is not null);
    }

    [Fact]
    public void ResolveDownloadCandidates_keeps_case_distinct_file_mirrors_and_drops_exact_duplicates()
    {
        const string fileMirrorsJson = """
              ,
              "download_file_mirrors": {
                "model.onnx": [
                  "https://mirror.example/Model.onnx",
                  "https://mirror.example/model.onnx",
                  "https://mirror.example/Model.onnx"
                ]
              }
            """;
        (BundledModelManifestRegistry registry, _) = CreateRegistry(extraModelJson: fileMirrorsJson);
        BundledModelManifestEntry entry = Assert.Single(registry.Entries);

        string[] mirrorUris = ModelDownloadManifestFiles.ResolveDownloadCandidates(entry, ModelFile, ValidSha256)
            .Where(c => c.IsMirror)
            .Select(c => c.SourceUri!.AbsoluteUri)
            .ToArray();

        string[] expected =
        [
            "https://mirror.example/Model.onnx",
            "https://mirror.example/model.onnx",
            ExpectedMirrorUrl,
        ];
        Assert.Equal(expected, mirrorUris);
    }

    [Fact]
    public void ResolveDownloadCandidates_applies_mirror_override_when_entry_has_no_mirrors_and_redacts_sas_token()
    {
        (BundledModelManifestRegistry registry, _) = CreateRegistry(includeMirrors: false);
        BundledModelManifestEntry entry = Assert.Single(registry.Entries);
        const string azureOverride = "https://trackdubmodels.blob.core.windows.net/models/blobs/sha256?sv=2024-08-04&sig=secretToken";

        IReadOnlyList<ModelDownloadManifestFiles.ModelDownloadCandidate> candidates =
            ModelDownloadManifestFiles.ResolveDownloadCandidates(
                entry, ModelFile, ValidSha256, mirrorBaseUrlOverride: azureOverride, disableMirrors: false);

        ModelDownloadManifestFiles.ModelDownloadCandidate mirror = Assert.Single(candidates, c => c.IsMirror);
        Assert.Equal(
            $"https://trackdubmodels.blob.core.windows.net/models/blobs/sha256/{ValidSha256[..2]}/{ValidSha256}?sv=2024-08-04&sig=secretToken",
            mirror.SourceUri!.AbsoluteUri);
        Assert.DoesNotContain("secretToken", mirror.Description, StringComparison.OrdinalIgnoreCase);
        Assert.DoesNotContain("?", mirror.Description, StringComparison.Ordinal);
        Assert.Contains(candidates, c => c.HuggingFaceModelId is not null);
    }

    [Fact]
    public void ResolveDownloadCandidates_skips_malformed_override_when_entry_has_no_mirrors()
    {
        (BundledModelManifestRegistry registry, _) = CreateRegistry(includeMirrors: false);
        BundledModelManifestEntry entry = Assert.Single(registry.Entries);

        IReadOnlyList<ModelDownloadManifestFiles.ModelDownloadCandidate> candidates =
            ModelDownloadManifestFiles.ResolveDownloadCandidates(
                entry, ModelFile, ValidSha256, mirrorBaseUrlOverride: "not a valid url", disableMirrors: false);

        Assert.DoesNotContain(candidates, c => c.IsMirror);
        Assert.Contains(candidates, c => c.HuggingFaceModelId is not null);
    }

    [Fact]
    public void ResolveDownloadCandidates_disable_mirrors_suppresses_override_on_empty_mirrors()
    {
        (BundledModelManifestRegistry registry, _) = CreateRegistry(includeMirrors: false);
        BundledModelManifestEntry entry = Assert.Single(registry.Entries);
        const string azureOverride = "https://trackdubmodels.blob.core.windows.net/models/blobs/sha256?sv=2024-08-04&sig=secret";

        IReadOnlyList<ModelDownloadManifestFiles.ModelDownloadCandidate> candidates =
            ModelDownloadManifestFiles.ResolveDownloadCandidates(
                entry, ModelFile, ValidSha256, mirrorBaseUrlOverride: azureOverride, disableMirrors: true);

        Assert.DoesNotContain(candidates, c => c.IsMirror);
        Assert.Contains(candidates, c => c.HuggingFaceModelId is not null);
    }

    public void Dispose()
    {
        if (Directory.Exists(tempRoot))
        {
            Directory.Delete(tempRoot, recursive: true);
        }
    }

    private (BundledModelManifestRegistry Registry, TrackdubStoragePaths StoragePaths) CreateRegistry(
        bool redistributionAllowed = true,
        string extraModelJson = "",
        bool includeMirrors = true,
        bool workerManaged = false)
    {
        TrackdubStoragePaths storagePaths = new(tempRoot);
        string manifestPath = Path.Join(tempRoot, "manifest", "bundled-models.manifest.json");
        Directory.CreateDirectory(Path.GetDirectoryName(manifestPath)!);
        Directory.CreateDirectory(Path.Join(storagePaths.ModelCacheDirectory, "example", "model"));

        string mirrorJson = redistributionAllowed && includeMirrors
            ? $$"""
              ,
                  "download_mirrors": [
                    {
                      "provider": "r2",
                      "base_url": "{{MirrorBaseUrl}}",
                      "layout": "content-addressed-sha256",
                      "priority": 10,
                      "enabled": true
                    }
                  ]
              """
            : string.Empty;

        string managedJson = workerManaged
            ? """
              ,
                  "worker_managed_asset": true,
                  "explicit_selection_only": true,
                  "commercial_license_evidence_url": "https://example.invalid/license"
              """
            : string.Empty;

        string json = $$"""
            {
              "models": [
                {
                  "model_id": "{{ModelId}}",
                  "task": "vad",
                  "engine_family": "example",
                  "license": "MIT",
                  "commercial_allowed": true,
                  "redistribution_allowed": {{(redistributionAllowed ? "true" : "false")}},
                  "requires_attribution": false,
                  "requires_user_consent": false,
                  "voice_cloning": false,
                  "commercial_use_verified": true,
                  "source_url": "https://huggingface.co/{{ModelId}}",
                  "revision": "{{PinnedRevision}}",
                  "sha256": "{{ValidSha256}}",
                  "aliases": ["example-model"],
                  "root_path": "../../../../models/example",
                  "benchmark_entry": "{{ModelFile}}",
                  "download_files": ["{{ModelFile}}"],
                  "download_file_hashes": {
                    "{{ModelFile}}": "{{ValidSha256}}"
                  },
                  "hash_verification": {
                    "mode": "required"
                  }{{mirrorJson}}{{managedJson}}{{extraModelJson}}
                }
              ]
            }
            """;

        File.WriteAllText(manifestPath, json);
        return (BundledModelManifestRegistry.Load(manifestPath), storagePaths);
    }

    private (BundledModelManifestRegistry Registry, TrackdubStoragePaths StoragePaths) CreateOsManagedRegistry()
    {
        TrackdubStoragePaths storagePaths = new(tempRoot);
        string manifestPath = Path.Join(tempRoot, "manifest", "os-managed.json");
        Directory.CreateDirectory(Path.GetDirectoryName(manifestPath)!);
        Directory.CreateDirectory(Path.Join(storagePaths.ModelCacheDirectory, "os-managed-model"));

        string json = $$"""
            {
              "models": [
                {
                  "model_id": "{{ModelId}}",
                  "task": "vad",
                  "engine_family": "os-service",
                  "license": "MIT",
                  "commercial_allowed": true,
                  "redistribution_allowed": false,
                  "requires_attribution": false,
                  "requires_user_consent": false,
                  "voice_cloning": false,
                  "commercial_use_verified": true,
                  "os_managed_asset": true,
                  "explicit_selection_only": true,
                  "commercial_license_evidence_url": "https://example.invalid/license",
                  "source_url": "https://huggingface.co/{{ModelId}}",
                  "revision": "{{PinnedRevision}}",
                  "root_path": "../../../models/os-managed",
                  "benchmark_entry": "apple-managed-asset",
                  "aliases": [ "os-managed" ]
                }
              ]
            }
            """;

        File.WriteAllText(manifestPath, json);
        return (BundledModelManifestRegistry.Load(manifestPath), storagePaths);
    }

    private sealed class ScriptedDownloader(
        Func<Uri, string, bool> onDownloadUri,
        Func<string, string, string, string?, bool> onDownloadHf) : IModelDownloaderContract
    {
        public int UriCalls { get; private set; }
        public int HfCalls { get; private set; }

        public Task<bool> DownloadAsync(
            string modelId,
            string fileName,
            string destinationPath,
            IProgress<ModelDownloadProgress>? progress = null,
            CancellationToken cancellationToken = default,
            string? revision = null)
        {
            HfCalls++;
            return Task.FromResult(onDownloadHf(modelId, fileName, destinationPath, revision));
        }

        public Task<bool> DownloadUriAsync(
            Uri sourceUri,
            string destinationPath,
            IProgress<ModelDownloadProgress>? progress = null,
            CancellationToken cancellationToken = default)
        {
            UriCalls++;
            return Task.FromResult(onDownloadUri(sourceUri, destinationPath));
        }

        public async Task<bool> VerifyHashAsync(
            string filePath,
            string expectedHash,
            CancellationToken cancellationToken = default)
        {
            byte[] bytes = await File.ReadAllBytesAsync(filePath, cancellationToken).ConfigureAwait(false);
            string actual = Convert.ToHexString(SHA256.HashData(bytes)).ToLowerInvariant();
            return string.Equals(actual, expectedHash, StringComparison.OrdinalIgnoreCase);
        }
    }
}
