using System.Reflection;
using Trackdub.Infrastructure.Settings;
using Trackdub.Composition.Runtime;
using Trackdub.Contracts;
using Trackdub.Contracts.Licensing;
using Trackdub.Domain;
using Trackdub.Infrastructure.Persistence.Repositories;
using Trackdub.Inference.Runtime.ModelManifest;
using Trackdub.TestDoubles;

namespace Trackdub.Composition.Tests;

/// <summary>
/// The commercial gate on download and model-manager paths (MODEL_LICENSE_POLICY.md, accepted-risk exception): a model is
/// downloadable and auto-downloadable only when commercial use is allowed and it is verified or carries a risk acceptance.
/// </summary>
public sealed class ModelDownloadGateTests : IDisposable
{
    private const string Sha256 = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
    private const string RefusalText = "not cleared for commercial use";

    private readonly string tempRoot = Path.Join(Path.GetTempPath(), "Trackdub.ModelDownloadGate.Tests", Guid.NewGuid().ToString("N"));

    public enum Standing
    {
        Verified,
        RiskAccepted,
        Neither,
        VerifiedButNotCommercial,
    }

    [Theory]
    [InlineData(Standing.Verified, true)]
    [InlineData(Standing.RiskAccepted, true)]
    [InlineData(Standing.Neither, false)]
    [InlineData(Standing.VerifiedButNotCommercial, false)]
    public void Gate_clears_only_verified_or_risk_accepted_commercial_models(Standing standing, bool cleared)
    {
        (BundledModelManifestRegistry registry, _) = CreateRegistry(standing);
        BundledModelManifestEntry entry = Assert.Single(registry.Entries);

        Assert.Equal(cleared, ModelDownloadManifestFiles.IsCommerciallyCleared(entry));
        Assert.Equal(cleared, ModelDownloadManifestFiles.CanAutoDownloadAll(entry));
        Assert.Equal(cleared, ModelDownloadManifestFiles.CanAutoDownloadFile(entry, "model.onnx"));
    }

    [Theory]
    [InlineData("sepformer-libri3mix")]
    [InlineData("av-mossformer2")]
    public void DerivedGraph_requires_a_configured_authorized_mirror(string alias)
    {
        Assert.True(BundledModelManifestRegistry.TryLoadDefault(out var registry, out var error), error);
        Assert.True(registry!.TryResolve(alias, out var selected));
        var entry = selected!.Entry;
        Assert.False(ModelDownloadManifestFiles.CanDownloadFromHuggingFace(entry));
        Assert.False(ModelDownloadManifestFiles.CanAutoDownloadFile(entry, "model.onnx", "https://example.invalid/blobs/sha256", disableMirrors: true));
        Assert.True(ModelDownloadManifestFiles.CanAutoDownloadFile(entry, "model.onnx", "https://example.invalid/blobs/sha256", disableMirrors: false));
        Assert.False(ModelDownloadManifestFiles.CanAutoDownloadFile(entry, "not-pinned.onnx", "https://example.invalid/blobs/sha256", disableMirrors: false));
    }

    [Theory]
    [InlineData("sam3")]
    [InlineData("sam2.1")]
    public void VisualTrackerWorkerAssetsNeverEnterGenericDownloadOrCacheReadiness(string selection)
    {
        Assert.True(BundledModelManifestRegistry.TryLoadDefault(out var registry, out var error), error);
        var entry = VisualTrackerCatalog.Resolve(registry!, selection);
        Assert.True(entry.CommercialSafeMode);
        Assert.True(ModelDownloadManifestFiles.IsManagedAsset(entry));
        Assert.False(ModelDownloadManifestFiles.IsCommerciallyCleared(entry));
        Assert.False(ModelDownloadManifestFiles.CanAutoDownloadAll(entry));
        Assert.False(ModelDownloadManifestFiles.CanAutoDownloadFile(entry, "model.safetensors"));
        Assert.Equal(ModelCacheState.WorkerManaged, ModelInventoryService.DetermineState(entry, null));
    }

    [Fact]
    public async Task Download_refuses_worker_managed_assets_before_using_the_generic_cache_or_downloader()
    {
        (BundledModelManifestRegistry registry, TrackdubStoragePaths storagePaths) = CreateRegistry(
            Standing.Verified,
            workerManaged: true);
        BundledModelManifestEntry entry = Assert.Single(registry.Entries);
        IModelDownloaderContract downloader = DispatchProxy.Create<IModelDownloaderContract, CountingDownloader>();
        using ModelDownloadOrchestrator orchestrator = new(
            registry,
            new LocalModelCacheRecordStore(storagePaths),
            downloader,
            storagePaths);

        Assert.True(entry.CommercialSafeMode);
        Assert.False(ModelDownloadManifestFiles.IsCommerciallyCleared(entry));
        Assert.False(ModelDownloadManifestFiles.CanAutoDownloadAll(entry));
        Assert.False(ModelDownloadManifestFiles.CanAutoDownloadFile(entry, "model.onnx"));

        Directory.CreateDirectory(entry.RootDirectory);
        await File.WriteAllTextAsync(
            entry.DefaultBenchmarkEntryPath,
            "partial generic cache",
            TestContext.Current.CancellationToken);
        LocalModelCacheRecordStore cacheStore = new(storagePaths);
        await cacheStore.MutateAsync(
            _ => [new LocalModelCacheRecord(entry.ModelId, entry.RootDirectory, entry.Revision, entry.Sha256, DateTimeOffset.UtcNow)],
            TestContext.Current.CancellationToken);
        ModelInventoryEntry inventory = Assert.Single(await new ModelInventoryService(registry, cacheStore, storagePaths)
            .GetAllAsync(TestContext.Current.CancellationToken));

        Assert.Equal(ModelCacheState.WorkerManaged, inventory.State);
        Assert.True(inventory.CommercialClearance);
        Assert.False(inventory.CanAutoDownload);
        Assert.Contains("native worker", inventory.FailureReason, StringComparison.OrdinalIgnoreCase);

        ModelDownloadResult result = await orchestrator.DownloadAsync(
            entry.ModelId,
            cancellationToken: TestContext.Current.CancellationToken);

        Assert.Contains("native worker", result.FailureReason, StringComparison.OrdinalIgnoreCase);
        Assert.Equal(0, ((CountingDownloader)downloader).Calls);
    }

    [Fact]
    public async Task VerifyAllAsync_skips_worker_managed_entries()
    {
        (BundledModelManifestRegistry registry, TrackdubStoragePaths storagePaths) = CreateRegistry(
            Standing.Verified,
            workerManaged: true);
        IModelDownloaderContract downloader = DispatchProxy.Create<IModelDownloaderContract, CountingDownloader>();
        using ModelDownloadOrchestrator orchestrator = new(
            registry,
            new LocalModelCacheRecordStore(storagePaths),
            downloader,
            storagePaths);

        IReadOnlyList<ModelVerificationResult> results = await orchestrator.VerifyAllAsync(
            cancellationToken: TestContext.Current.CancellationToken);

        Assert.Empty(results);
    }

    [Theory]
    [InlineData(Standing.Neither, true)]
    [InlineData(Standing.VerifiedButNotCommercial, true)]
    [InlineData(Standing.RiskAccepted, false)]
    public async Task Download_is_refused_for_uncleared_models_before_anything_is_fetched(Standing standing, bool refused)
    {
        (BundledModelManifestRegistry registry, TrackdubStoragePaths storagePaths) = CreateRegistry(standing);
        IModelDownloaderContract downloader = DispatchProxy.Create<IModelDownloaderContract, CountingDownloader>();
        using ModelDownloadOrchestrator orchestrator = new(registry, new LocalModelCacheRecordStore(storagePaths), downloader, storagePaths);

        ModelDownloadResult result = await orchestrator.DownloadAsync("example/model", cancellationToken: TestContext.Current.CancellationToken);

        Assert.Equal(refused, result.FailureReason?.Contains(RefusalText, StringComparison.Ordinal) ?? false);
        Assert.Equal(refused, ((CountingDownloader)downloader).Calls == 0);
    }

    [Theory]
    [InlineData(Standing.Neither, false)]
    [InlineData(Standing.RiskAccepted, true)]
    public async Task Inventory_offers_auto_download_only_to_cleared_models(Standing standing, bool offered)
    {
        (BundledModelManifestRegistry registry, TrackdubStoragePaths storagePaths) = CreateRegistry(standing);
        ModelInventoryService service = new(registry, new LocalModelCacheRecordStore(storagePaths), storagePaths);

        ModelInventoryEntry? entry = await service.GetByModelIdAsync("example/model", TestContext.Current.CancellationToken);

        Assert.NotNull(entry);
        Assert.Equal(offered, entry!.CanAutoDownload);
        Assert.Equal(offered, entry.CommercialClearance);
        Assert.Equal(!offered, entry.FailureReason?.Contains(RefusalText, StringComparison.Ordinal) ?? false);
    }

    public void Dispose()
    {
        if (Directory.Exists(tempRoot))
        {
            Directory.Delete(tempRoot, recursive: true);
        }
    }

    [Fact]
    public async Task Download_refuses_os_managed_assets_with_os_managed_message()
    {
        (BundledModelManifestRegistry registry, TrackdubStoragePaths storagePaths) = CreateRegistry(
            Standing.Verified,
            osManaged: true);
        IModelDownloaderContract downloader = DispatchProxy.Create<IModelDownloaderContract, CountingDownloader>();
        using ModelDownloadOrchestrator orchestrator = new(
            registry,
            new LocalModelCacheRecordStore(storagePaths),
            downloader,
            storagePaths);

        ModelDownloadResult result = await orchestrator.DownloadAsync(
            "example/model",
            cancellationToken: TestContext.Current.CancellationToken);

        Assert.False(result.Success);
        Assert.Contains("operating system", result.FailureReason, StringComparison.OrdinalIgnoreCase);
        Assert.DoesNotContain(RefusalText, result.FailureReason ?? string.Empty, StringComparison.OrdinalIgnoreCase);
        Assert.Equal(0, ((CountingDownloader)downloader).Calls);
    }

    private (BundledModelManifestRegistry Registry, TrackdubStoragePaths StoragePaths) CreateRegistry(
        Standing standing,
        bool workerManaged = false,
        bool osManaged = false)
    {
        TrackdubStoragePaths storagePaths = new(tempRoot);
        string manifestPath = Path.Join(tempRoot, "manifest", "bundled-models.manifest.json");
        Directory.CreateDirectory(Path.GetDirectoryName(manifestPath)!);
        Directory.CreateDirectory(Path.Join(storagePaths.ModelCacheDirectory, "example-model"));
        File.WriteAllText(manifestPath, ManifestJson(standing, workerManaged, osManaged));
        return (BundledModelManifestRegistry.Load(manifestPath), storagePaths);
    }

    private static string ManifestJson(Standing standing, bool workerManaged, bool osManaged)
    {
        string risk = standing is Standing.RiskAccepted
            ? """
              ,
                  "risk_acceptance": {
                    "decision_record": "test decision",
                    "owner": "owner",
                    "date": "2026-11-19",
                    "accepted_risks": [ "licence indemnity", "termination", "terms change", "provenance" ]
                  }
              """
            : string.Empty;
        bool verified = standing is Standing.Verified or Standing.VerifiedButNotCommercial;
        bool commercial = standing is not Standing.VerifiedButNotCommercial;
        string assetFields = osManaged
            ? """
                  "redistribution_allowed": false,
                  "os_managed_asset": true,
                  "explicit_selection_only": true,
                  "download_files": [],
              """
            : $$"""
                  "redistribution_allowed": true,
                  "worker_managed_asset": {{(workerManaged ? "true" : "false")}},
                  "explicit_selection_only": {{(workerManaged ? "true" : "false")}},
                  "sha256": "{{Sha256}}",
                  "download_files": [ "model.onnx" ],
              """;
        return $$"""
            {
              "models": [
                {
                  "model_id": "example/model",
                  "task": "separation",
                  "engine_family": "example",
                  "license": "custom",
                  "commercial_allowed": {{(commercial ? "true" : "false")}},
                  "requires_attribution": false,
                  "requires_user_consent": false,
                  "voice_cloning": false,
                  "commercial_use_verified": {{(verified ? "true" : "false")}},
                  "commercial_license_evidence_url": "https://example.invalid/license",
                  "source_url": "https://huggingface.co/example/model",
                  "revision": "main",
                  "aliases": [ "example" ],
                  "root_path": "../example-model",
                  "benchmark_entry": "model.onnx",
            {{assetFields}}
                  "variants": []{{risk}}
                }
              ]
            }
            """;
    }

    /// <summary>Counts every call made on the downloader contract and fails each one, so a refused download shows no fetch.</summary>
    public class CountingDownloader : DispatchProxy
    {
        public int Calls { get; private set; }

        protected override object? Invoke(MethodInfo? targetMethod, object?[]? args)
        {
            Calls++;
            return Task.FromResult(false);
        }
    }
}
