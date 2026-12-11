using Trackdub.Composition.Runtime;
using Trackdub.Domain;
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
}
