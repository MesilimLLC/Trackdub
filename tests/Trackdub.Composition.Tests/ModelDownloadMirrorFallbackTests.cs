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
    public async Task DownloadAsync_does_not_return_credentials_from_failed_direct_source()
    {
        const string sourceJson = """
            ,"download_file_sources":{"model.onnx":"https://example.test/model.onnx?sig=synthetic-source-secret"}
            """;
        var (registry, storagePaths) = CreateRegistry(includeMirrors: false, extraModelJson: sourceJson);
        var downloader = new ScriptedDownloader(
            (uri, _) => throw new HttpRequestException($"Synthetic network failure for {uri}"),
            (_, _, _, _) => false);
        using var orchestrator = new ModelDownloadOrchestrator(registry,
            new LocalModelCacheRecordStore(storagePaths), downloader, storagePaths);
        var result = await orchestrator.DownloadAsync(ModelId, cancellationToken: TestContext.Current.CancellationToken);

        Assert.False(result.Success);
        Assert.Contains("HttpRequestException", result.FailureReason, StringComparison.Ordinal);
        Assert.DoesNotContain("synthetic-source-secret", result.FailureReason, StringComparison.Ordinal);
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

    [Theory]
    [InlineData("2000-01-01T00%3A00%3A00Z", false)]
    [InlineData("2099-01-01T00%3A00%3A00Z", true)]
    [InlineData("invalid", true)]
    public void ResolveDownloadCandidates_skips_only_definitely_expired_Azure_SAS(string expiry, bool expectMirror)
    {
        (BundledModelManifestRegistry registry, _) = CreateRegistry(includeMirrors: false);
        BundledModelManifestEntry entry = Assert.Single(registry.Entries);
        string url = $"https://archive.blob.core.windows.net/models/blobs/sha256?sv=2024-11-04&se={expiry}&sig=fake";
        var candidates = ModelDownloadManifestFiles.ResolveDownloadCandidates(entry, ModelFile, ValidSha256, url, disableMirrors: false);
        Assert.Equal(expectMirror, candidates.Any(c => c.IsMirror));
        Assert.Contains(candidates, c => c.HuggingFaceModelId == ModelId);
        Assert.All(candidates, c => Assert.DoesNotContain("sig=", c.Description, StringComparison.OrdinalIgnoreCase));
    }

    [Theory]
    [InlineData("se=2000-01-01&sig=test")]
    [InlineData("se=2000-01-01T00%3A00%3A00Z&sig=test&sig=another")]
    [InlineData("se=2000-01-01T00%3A00%3A00Z&sig=test&sig")]
    [InlineData("se=2000-01-01T00%3A00%3A00Z&sig=test&%73ig=another")]
    [InlineData("se=2000-01-01T00%3A00%3A00Z&se=2099-01-01T00%3A00%3A00Z&sig=test")]
    public void TryValidateMirrorUri_keeps_ambiguous_or_malformed_sas_for_server_validation(string query)
    {
        Assert.True(ModelDownloadManifestFiles.TryValidateMirrorUri(
            $"https://archive.blob.core.windows.net/models/model.onnx?{query}", out _));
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
        bool workerManaged = false, bool includeSidecar = false)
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
                  "download_files": [{{(includeSidecar ? "\"config.json\"," : "")}}"{{ModelFile}}"],
                  "download_file_hashes": {
                    "{{ModelFile}}": "{{ValidSha256}}"{{(includeSidecar ? ",\"config.json\":\"4bf5122f344554c53bde2ebb8cd2b7e3d1600ad631c385a5d7cce23c7785459a\"" : "")}}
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

    [Fact]
    public async Task DownloadAsync_exposes_file_transfer_verification_and_installation_phases()
    {
        var (registry, storagePaths) = CreateRegistry();
        var downloader = new ScriptedDownloader(
            (uri, dest) => { File.WriteAllBytes(dest, ValidPayload); return true; },
            (_, _, _, _) => false);
        var progress = new RecordingProgress();
        using var orchestrator = new ModelDownloadOrchestrator(registry,
            new LocalModelCacheRecordStore(storagePaths), downloader, storagePaths);
        var result = await orchestrator.DownloadAsync(ModelId, progress, TestContext.Current.CancellationToken);
        Assert.True(result.Success, result.FailureReason);
        Assert.Collection(progress.Reports.Where(p => p.Message is not null && (p.Message.Contains("Checking download sizes") || p.Message.Contains("Verifying downloaded model files") || p.Message.Contains("Finishing model installation"))),
            p => Assert.Contains("Checking download sizes", p.Message),
            p => Assert.Contains("Verifying downloaded model files", p.Message),
            p => Assert.Contains("Finishing model installation", p.Message));
    }

    [Fact]
    public async Task DownloadAsync_installs_when_optional_size_probes_throw()
    {
        var (registry, storagePaths) = CreateRegistry();
        var downloader = new ScriptedDownloader(
            (_, dest) => { File.WriteAllBytes(dest, ValidPayload); return true; },
            (_, _, _, _) => false, throwSizeProbe: true);
        var progress = new RecordingProgress();
        using var orchestrator = new ModelDownloadOrchestrator(registry,
            new LocalModelCacheRecordStore(storagePaths), downloader, storagePaths);
        var result = await orchestrator.DownloadAsync(ModelId, progress, TestContext.Current.CancellationToken);

        Assert.True(result.Success, result.FailureReason);
        Assert.Equal(1, downloader.UriCalls);
        Assert.Contains(progress.Reports, p => p.TotalBytes is null);
        Assert.Contains(progress.Reports, p => p.TotalBytes == ValidPayload.Length && p.PercentComplete == 100);
    }

    [Fact]
    public async Task DownloadAsync_honors_user_cancellation_during_optional_size_probe()
    {
        var (registry, storagePaths) = CreateRegistry();
        using var cts = CancellationTokenSource.CreateLinkedTokenSource(TestContext.Current.CancellationToken);
        var downloader = new ScriptedDownloader(
            (_, dest) => { File.WriteAllBytes(dest, ValidPayload); return true; },
            (_, _, _, _) => false, onSizeProbe: cts.Cancel);
        using var orchestrator = new ModelDownloadOrchestrator(registry,
            new LocalModelCacheRecordStore(storagePaths), downloader, storagePaths);
        var result = await orchestrator.DownloadAsync(ModelId, new RecordingProgress(), cts.Token);
        Assert.True(result.Cancelled);
        Assert.Equal(0, downloader.UriCalls);
        Assert.Equal(0, downloader.HfCalls);
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public async Task DownloadAsync_reports_exact_package_bytes_not_equal_file_weights(bool bulkMetadata)
    {
        var (registry, storagePaths) = CreateRegistry(includeMirrors: false, includeSidecar: true);
        var downloader = new ScriptedDownloader(
            (uri, dest) => { File.WriteAllBytes(dest, ValidPayload); return true; },
            (_, file, dest, _) => { File.WriteAllBytes(dest, file == "config.json" ? [1] : ValidPayload); return true; },
            reportBytes: true, probeSizes: !bulkMetadata, probeBulkSizes: bulkMetadata);
        var progress = new RecordingProgress();
        using var orchestrator = new ModelDownloadOrchestrator(registry,
            new LocalModelCacheRecordStore(storagePaths), downloader, storagePaths);
        var result = await orchestrator.DownloadAsync(ModelId, progress, TestContext.Current.CancellationToken);
        Assert.True(result.Success, result.FailureReason);
        long total = ValidPayload.Length + 1L;
        Assert.Equal(1, downloader.BulkSizeCalls);
        Assert.Contains(progress.Reports, p => p.BytesDownloaded == 1 && p.TotalBytes == total &&
            p.PercentComplete == (int)(100d / total));
        Assert.Contains(progress.Reports, p => p.BytesDownloaded == total && p.TotalBytes == total &&
            p.PercentComplete == 100 && p.Message!.Contains("Verifying"));
        Assert.DoesNotContain(progress.Reports, p => p.BytesDownloaded > 0 && p.BytesDownloaded < total &&
            p.PercentComplete == 50);
    }

    [Fact]
    public void Byte_progress_keeps_unknown_total_indeterminate_and_ignores_late_file_callbacks()
    {
        var recorded = new RecordingProgress();
        var tracker = new ModelDownloadByteProgress(recorded, ["small.json", "big.onnx"], [1, null]);
        var small = tracker.BeginFile(0);
        small.Report(new(1, 1, 100, null));
        tracker.FinishFile(0, 1);
        Assert.Null(recorded.Reports[^1].TotalBytes);
        Assert.Equal(1, recorded.Reports[^1].BytesDownloaded);
        Assert.Equal(0, recorded.Reports[^1].PercentComplete);
        var big = tracker.BeginFile(1);
        big.Report(new(9, 99, 9, null));
        Assert.Equal(10, recorded.Reports[^1].BytesDownloaded);
        Assert.Equal(100, recorded.Reports[^1].TotalBytes);
        Assert.Equal(10, recorded.Reports[^1].PercentComplete);
        small.Report(new(0, 1, 0, null));
        Assert.Equal(10, recorded.Reports[^1].BytesDownloaded);
        big.Report(new(0, null, 0, null)); // discarded attempt
        Assert.Equal(1, recorded.Reports[^1].BytesDownloaded);
        tracker.FinishFile(1, 99);
        tracker.ReportPhase("Verifying");
        Assert.Equal(100, recorded.Reports[^1].TotalBytes);
        Assert.Equal(100, recorded.Reports[^1].PercentComplete);
    }

    [Fact]
    public void Byte_progress_discards_rejected_attempt_size_and_late_same_file_callbacks()
    {
        var recorded = new RecordingProgress();
        var tracker = new ModelDownloadByteProgress(recorded, ["model.onnx"], [100]);
        var rejected = tracker.BeginFile(0);
        rejected.Report(new(40, 40, 100, null)); // mirror bytes fail the hash check
        var replacement = tracker.BeginFile(0);
        Assert.Equal(0, recorded.Reports[^1].BytesDownloaded);
        Assert.Null(recorded.Reports[^1].TotalBytes);
        replacement.Report(new(5, 100, 5, null));
        rejected.Report(new(40, 40, 100, null)); // late progress from discarded mirror
        Assert.Equal(5, recorded.Reports[^1].BytesDownloaded);
        Assert.Equal(100, recorded.Reports[^1].TotalBytes);
    }

    private sealed class RecordingProgress : IProgress<ModelDownloadProgress>
    {
        public List<ModelDownloadProgress> Reports { get; } = [];
        public void Report(ModelDownloadProgress value) => Reports.Add(value);
    }

    private sealed class ScriptedDownloader(
        Func<Uri, string, bool> onDownloadUri,
        Func<string, string, string, string?, bool> onDownloadHf, bool reportBytes = false, bool probeSizes = false, bool probeBulkSizes = false,
        bool throwSizeProbe = false, Action? onSizeProbe = null) : IModelDownloaderContract, IModelDownloadSizeProbe
    {
        public int UriCalls { get; private set; }
        public int HfCalls { get; private set; }
        public int BulkSizeCalls { get; private set; }

        public Task<bool> DownloadAsync(
            string modelId,
            string fileName,
            string destinationPath,
            IProgress<ModelDownloadProgress>? progress = null,
            CancellationToken cancellationToken = default,
            string? revision = null)
        {
            HfCalls++;
            bool ok = onDownloadHf(modelId, fileName, destinationPath, revision);
            if (ok && reportBytes) ReportBytes(destinationPath, progress);
            return Task.FromResult(ok);
        }

        public Task<bool> DownloadUriAsync(
            Uri sourceUri,
            string destinationPath,
            IProgress<ModelDownloadProgress>? progress = null,
            CancellationToken cancellationToken = default)
        {
            UriCalls++;
            bool ok = onDownloadUri(sourceUri, destinationPath);
            if (ok && reportBytes) ReportBytes(destinationPath, progress);
            return Task.FromResult(ok);
        }

        public Task<IReadOnlyDictionary<string, long>?> TryGetPinnedHubSizesAsync(string modelId, string revision, CancellationToken token)
        {
            BulkSizeCalls++;
            onSizeProbe?.Invoke();
            token.ThrowIfCancellationRequested();
            if (throwSizeProbe) throw new HttpRequestException("Simulated metadata request failure");
            return Task.FromResult<IReadOnlyDictionary<string, long>?>(probeBulkSizes
                ? new Dictionary<string, long> { ["config.json"] = 1, [ModelFile] = ValidPayload.Length } : null);
        }

        public Task<long?> TryGetSizeAsync(Uri sourceUri, CancellationToken token) =>
            throwSizeProbe ? throw new IOException("Simulated size probe failure") : Task.FromResult<long?>(probeSizes ? ValidPayload.Length : null);

        public Task<long?> TryGetSizeAsync(string modelId, string fileName, string? revision, CancellationToken token) =>
            throwSizeProbe ? throw new IOException("Simulated size probe failure") : Task.FromResult<long?>(probeSizes ? fileName == "config.json" ? 1 : ValidPayload.Length : null);

        private static void ReportBytes(string path, IProgress<ModelDownloadProgress>? progress)
        {
            long size = new FileInfo(path).Length;
            progress?.Report(new(size, size, 100, null));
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
