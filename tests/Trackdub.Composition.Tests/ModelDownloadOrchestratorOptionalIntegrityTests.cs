using Trackdub.Composition.Runtime;
using Trackdub.Domain;
using Trackdub.Inference.Runtime.ModelManifest;
using Trackdub.Infrastructure.Persistence.Repositories;
using Trackdub.Infrastructure.Settings;
using Trackdub.TestDoubles;

namespace Trackdub.Composition.Tests;

public sealed partial class ModelDownloadOrchestratorTests
{
    [Fact]
    public async Task Offline_optional_hash_failure_keeps_default_runnable_until_the_variant_is_repaired()
    {
        const string defaultPath = "onnx/model.onnx";
        const string optionalPath = "onnx/model_fp16.onnx";
        const string optionalContents = "correct optional graph";
        const string modelId = "example/model";
        var ct = TestContext.Current.CancellationToken;
        string defaultHash = Sha256Hex("hello");
        var (registry, storagePaths) = CreateRegistryWithOptionalVariantHashes(defaultHash, Sha256Hex(optionalContents));
        string root = Path.Join(storagePaths.ModelCacheDirectory, "example", "model");
        Directory.CreateDirectory(Path.Join(root, "onnx"));
        await File.WriteAllTextAsync(Path.Join(root, defaultPath), "hello", ct);
        await File.WriteAllTextAsync(Path.Join(root, optionalPath), "stale optional graph", ct);
        await File.WriteAllTextAsync(Path.Join(root, "tokenizer.json"), "{}", ct);
        var store = new LocalModelCacheRecordStore(storagePaths);
        await store.SaveAsync([new LocalModelCacheRecord(modelId, root, "main", defaultHash, DateTimeOffset.UtcNow)], ct);
        var settings = new FakeStudioSettingsService();
        await settings.SaveAsync(StudioSettings.Default with { OfflineMode = true }, ct);
        var downloader = new CaptureDestinationDownloader();
        using var orchestrator = new ModelDownloadOrchestrator(registry, store, downloader, storagePaths, settingsService: settings);

        var result = await orchestrator.DownloadAsync(modelId, "fp16", progress: null, cancellationToken: ct);

        Assert.False(result.Success);
        Assert.Contains("Offline", result.FailureReason, StringComparison.Ordinal);
        Assert.Empty(downloader.Destinations);
        var rejected = Assert.Single(await store.LoadAsync(ct));
        Assert.False(rejected.IntegrityFailed);
        Assert.Equal(optionalPath, Assert.Single(rejected.FailedOptionalArtifactPaths!));
        Assert.Null(ModelArtifactIntegrity.DescribeFailure(rejected, [defaultPath]));
        Assert.NotNull(ModelArtifactIntegrity.DescribeFailure(rejected, [optionalPath]));

        Assert.True((await orchestrator.DownloadAsync(modelId, cancellationToken: ct)).Success);
        Assert.Equal(optionalPath, Assert.Single(Assert.Single(await store.LoadAsync(ct)).FailedOptionalArtifactPaths!));

        await File.WriteAllTextAsync(Path.Join(root, optionalPath), optionalContents, ct);
        Assert.True((await orchestrator.DownloadAsync(modelId, "fp16", progress: null, cancellationToken: ct)).Success);
        Assert.Null(Assert.Single(await store.LoadAsync(ct)).FailedOptionalArtifactPaths);
        Assert.Empty(downloader.Destinations);
    }

    [Fact]
    public async Task Offline_mixed_hash_failure_blocks_default_even_when_the_optional_file_is_first()
    {
        const string modelId = "example/model";
        const string defaultPath = "onnx/model.onnx";
        const string optionalPath = "onnx/model_fp16.onnx";
        var ct = TestContext.Current.CancellationToken;
        string defaultHash = Sha256Hex("expected default");
        var (registry, paths) = CreateRegistryWithOptionalVariantHashes(defaultHash, Sha256Hex("expected optional"),
            includeDefaultGraphInVariant: true);
        var requiredFiles = ModelDownloadManifestFiles.ResolveRequiredFiles(registry.Entries.Single(), "fp16");
        Assert.Equal(["tokenizer.json", optionalPath, defaultPath], requiredFiles);

        string root = Path.Join(paths.ModelCacheDirectory, "example", "model");
        Directory.CreateDirectory(Path.Join(root, "onnx"));
        await File.WriteAllTextAsync(Path.Join(root, defaultPath), "damaged default", ct);
        await File.WriteAllTextAsync(Path.Join(root, optionalPath), "damaged optional", ct);
        await File.WriteAllTextAsync(Path.Join(root, "tokenizer.json"), "{}", ct);
        var store = new LocalModelCacheRecordStore(paths);
        await store.SaveAsync([new LocalModelCacheRecord(modelId, root, "main", defaultHash, DateTimeOffset.UtcNow)], ct);
        var settings = new FakeStudioSettingsService();
        await settings.SaveAsync(StudioSettings.Default with { OfflineMode = true }, ct);
        var downloader = new CaptureDestinationDownloader();
        using var orchestrator = new ModelDownloadOrchestrator(registry, store, downloader, paths, settingsService: settings);

        var result = await orchestrator.DownloadAsync(modelId, "fp16", progress: null, cancellationToken: ct);

        Assert.False(result.Success);
        Assert.Empty(downloader.Destinations);
        var rejected = Assert.Single(await store.LoadAsync(ct));
        Assert.True(rejected.IntegrityFailed);
        Assert.NotNull(ModelArtifactIntegrity.DescribeFailure(rejected, [defaultPath]));
    }

    [Fact]
    public async Task Incomplete_hash_verification_never_clears_a_cached_optional_failure()
    {
        const string modelId = "example/model";
        const string optionalPath = "onnx/model_fp16.onnx";
        var ct = TestContext.Current.CancellationToken;
        string defaultHash = Sha256Hex("hello");
        var (registry, storagePaths) = CreateRegistryWithOptionalVariantHashes(defaultHash, Sha256Hex("correct"));
        string root = Path.Join(storagePaths.ModelCacheDirectory, "example", "model");
        Directory.CreateDirectory(Path.Join(root, "onnx"));
        await File.WriteAllTextAsync(Path.Join(root, "onnx/model.onnx"), "hello", ct);
        await File.WriteAllTextAsync(Path.Join(root, optionalPath), "damaged", ct);
        await File.WriteAllTextAsync(Path.Join(root, "tokenizer.json"), "{}", ct);
        var store = new LocalModelCacheRecordStore(storagePaths);
        await store.SaveAsync([new LocalModelCacheRecord(modelId, root, "main", defaultHash, DateTimeOffset.UtcNow)
        {
            FailedOptionalArtifactPaths = [optionalPath]
        }], ct);
        var downloader = new CaptureDestinationDownloader();
        using var orchestrator = new ModelDownloadOrchestrator(registry, store, downloader, storagePaths,
            hashVerifier: new IncompleteHashVerifier());

        var result = await orchestrator.DownloadAsync(modelId, "fp16", progress: null, cancellationToken: ct);

        Assert.False(result.Success);
        Assert.Equal(IncompleteHashVerifier.Failure, result.FailureReason);
        Assert.Equal(optionalPath, Assert.Single(Assert.Single(await store.LoadAsync(ct)).FailedOptionalArtifactPaths!));
        Assert.Empty(downloader.Destinations);
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public async Task Targeted_optional_repair_never_replaces_healthy_shared_files(bool repairSucceeds)
    {
        const string modelId = "example/model";
        const string optionalPath = "onnx/model_fp16.onnx";
        string replacement = repairSucceeds ? $"downloaded:{modelId}:{optionalPath}" : "correct optional graph";
        var ct = TestContext.Current.CancellationToken;
        string defaultHash = Sha256Hex("hello");
        var (registry, paths) = CreateRegistryWithOptionalVariantHashes(defaultHash, Sha256Hex(replacement));
        string root = Path.Join(paths.ModelCacheDirectory, "example", "model");
        Directory.CreateDirectory(Path.Join(root, "onnx"));
        await File.WriteAllTextAsync(Path.Join(root, "onnx/model.onnx"), "hello", ct);
        await File.WriteAllTextAsync(Path.Join(root, optionalPath), "corrupt", ct);
        await File.WriteAllTextAsync(Path.Join(root, "tokenizer.json"), "existing tokenizer", ct);
        var store = new LocalModelCacheRecordStore(paths);
        await store.SaveAsync([new LocalModelCacheRecord(modelId, root, "main", defaultHash, DateTimeOffset.UtcNow)], ct);
        var downloader = new CaptureDestinationDownloader();
        using var orchestrator = new ModelDownloadOrchestrator(registry, store, downloader, paths);

        var result = await orchestrator.DownloadAsync(modelId, "fp16", progress: null, cancellationToken: ct);

        Assert.Equal(repairSucceeds, result.Success);
        Assert.Equal(optionalPath, Assert.Single(downloader.HubDownloads));
        Assert.Equal("existing tokenizer", await File.ReadAllTextAsync(Path.Join(root, "tokenizer.json"), ct));
        var record = Assert.Single(await store.LoadAsync(ct));
        Assert.False(record.IntegrityFailed);
        if (repairSucceeds)
        {
            Assert.Null(record.FailedOptionalArtifactPaths);
        }
        else
        {
            Assert.Equal(optionalPath, Assert.Single(record.FailedOptionalArtifactPaths!));
        }
    }

    [Fact]
    public async Task Delta_download_hash_mismatch_on_optional_file_keeps_default_runnable()
    {
        const string modelId = "example/model";
        const string defaultPath = "onnx/model.onnx";
        const string optionalPath = "onnx/model_fp16.onnx";
        var ct = TestContext.Current.CancellationToken;
        string defaultHash = Sha256Hex("hello");
        var (registry, paths) = CreateRegistryWithOptionalVariantHashes(defaultHash, Sha256Hex("correct optional graph"));
        string root = Path.Join(paths.ModelCacheDirectory, "example", "model");
        Directory.CreateDirectory(Path.Join(root, "onnx"));
        await File.WriteAllTextAsync(Path.Join(root, defaultPath), "hello", ct);
        await File.WriteAllTextAsync(Path.Join(root, "tokenizer.json"), "{}", ct);
        var store = new LocalModelCacheRecordStore(paths);
        await store.SaveAsync([new LocalModelCacheRecord(modelId, root, "main", defaultHash, DateTimeOffset.UtcNow)], ct);
        var downloader = new CaptureDestinationDownloader();
        using var orchestrator = new ModelDownloadOrchestrator(registry, store, downloader, paths);

        var result = await orchestrator.DownloadAsync(modelId, "fp16", progress: null, cancellationToken: ct);

        Assert.False(result.Success);
        Assert.Contains("Hash verification failed", result.FailureReason, StringComparison.Ordinal);
        Assert.Equal(optionalPath, Assert.Single(downloader.HubDownloads));
        var record = Assert.Single(await store.LoadAsync(ct));
        Assert.False(record.IntegrityFailed);
        Assert.Equal(optionalPath, Assert.Single(record.FailedOptionalArtifactPaths!));
        Assert.True((await orchestrator.DownloadAsync(modelId, cancellationToken: ct)).Success);
        Assert.Equal(optionalPath, Assert.Single(downloader.HubDownloads));
    }

    private (BundledModelManifestRegistry Registry, TrackdubStoragePaths StoragePaths) CreateRegistryWithOptionalVariantHashes(
        string sha256,
        string optionalVariantHash, bool includeDefaultGraphInVariant = false)
    {
        TrackdubStoragePaths storagePaths = new(tempRoot);
        string manifestPath = Path.Join(storagePaths.ModelCacheDirectory, "_orch", "manifest-optional-hashes.json");
        Directory.CreateDirectory(Path.GetDirectoryName(manifestPath)!);
        Directory.CreateDirectory(Path.Join(storagePaths.ModelCacheDirectory, "example-model"));
        string variantDownloadFiles = includeDefaultGraphInVariant
            ? """ "download_files": [ "onnx/model_fp16.onnx", "onnx/model.onnx" ], """
            : string.Empty;
        File.WriteAllText(
            manifestPath,
            $$"""
            {
              "models": [
                {
                  "model_id": "example/model",
                  "task": "tts",
                  "engine_family": "example-tts",
                  "capabilities": [ "tts" ],
                  "language_coverage": {
                    "target_languages": [ "en" ]
                  },
                  "tier": "balanced",
                  "license": "MIT",
                  "commercial_allowed": true,
                  "redistribution_allowed": true,
                  "requires_attribution": false,
                  "requires_user_consent": false,
                  "voice_cloning": false,
                  "commercial_use_verified": true,
                  "source_url": "https://huggingface.co/example/model",
                  "revision": "main",
                  "sha256": "{{sha256}}",
                  "aliases": [ "example" ],
                  "root_path": "../example-model",
                  "benchmark_entry": "onnx/model.onnx",
                  "download_files": [ "tokenizer.json" ],
                  "download_file_hashes": {
                    "onnx/model_fp16.onnx": "{{optionalVariantHash}}"
                  },
                  "variants": [
                    {
                      "alias": "default",
                      "entry_path": "onnx/model.onnx",
                      "is_default": true
                    },
                    {
                      "alias": "fp16", {{variantDownloadFiles}}
                      "entry_path": "onnx/model_fp16.onnx"
                    }
                  ]
                }
              ]
            }
            """);

        return (ClearedManifestRegistry.Load(manifestPath), storagePaths);
    }

    private sealed class IncompleteHashVerifier : IModelHashVerifier
    {
        public const string Failure = "Required model file is no longer available.";

        public Task<HashVerificationResult> VerifyAsync(ModelManifest manifest, string filePath, CancellationToken cancellationToken = default) =>
            VerifyAsync(manifest.Sha256, filePath, cancellationToken);

        public Task<HashVerificationResult> VerifyAsync(string? expectedSha256, string filePath, CancellationToken cancellationToken = default) =>
            Task.FromResult(new HashVerificationResult(false, false, expectedSha256, null, Failure));
    }
}
