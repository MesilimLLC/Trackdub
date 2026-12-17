using System.Text.Json;

using Trackdub.Composition.StarterPacks;
using Trackdub.Domain;
using Trackdub.Inference.Onnx;
using Trackdub.Inference.Runtime.ModelManifest;

namespace Trackdub.Sdk.Tests;

public sealed class CachedModelSmokeCatalogTests : IDisposable
{
    private readonly string _root;
    private readonly string _manifestPath;
    private readonly string _cacheDirectory;

    public CachedModelSmokeCatalogTests()
    {
        _root = Path.Join(Path.GetTempPath(), "TrackdubTests", Guid.NewGuid().ToString("N"));
        string manifestDirectory = Path.Join(_root, "manifest");
        string modelRoot = Path.Join(_root, "models", "whisper");
        string cacheModelDirectory = Path.Join(_root, "cache", "whisper", "onnx");

        Directory.CreateDirectory(manifestDirectory);
        Directory.CreateDirectory(modelRoot);
        Directory.CreateDirectory(cacheModelDirectory);

        _manifestPath = Path.Join(manifestDirectory, "bundled-models.manifest.json");
        _cacheDirectory = Path.Join(_root, "cache");

        File.WriteAllText(Path.Join(cacheModelDirectory, "model.onnx"), "");
        File.WriteAllText(Path.Join(cacheModelDirectory, "model_fp16.onnx"), "");
        File.WriteAllText(Path.Join(cacheModelDirectory, "model_extra.onnx"), "");

        File.WriteAllText(_manifestPath, """
        {
          "models": [
            {
              "model_id": "whisper",
              "task": "asr",
              "engine_family": "whisper",
              "capabilities": ["asr"],
              "tier": "test",
              "license": "MIT",
              "commercial_allowed": true,
              "redistribution_allowed": true,
              "requires_attribution": false,
              "requires_user_consent": false,
              "voice_cloning": false,
              "commercial_use_verified": true,
              "source_url": "https://example.com/whisper",
              "revision": "test",
              "sha256": "0000000000000000000000000000000000000000000000000000000000000000",
              "aliases": ["whisper"],
              "root_path": "../models/whisper",
              "benchmark_entry": "onnx/model.onnx",
              "variants": [
                { "alias": "fp16", "entry_path": "onnx/model_fp16.onnx", "supported_providers": ["cpu"] },
                { "alias": "fp16-default", "entry_path": "onnx/model.onnx", "is_default": true, "supported_providers": ["cpu"] }
              ]
            },
            {
              "model_id": "uncached-model",
              "task": "asr",
              "engine_family": "whisper",
              "capabilities": [],
              "tier": "test",
              "license": "MIT",
              "commercial_allowed": true,
              "redistribution_allowed": true,
              "requires_attribution": false,
              "requires_user_consent": false,
              "voice_cloning": false,
              "commercial_use_verified": true,
              "source_url": "https://example.com/uncached",
              "revision": "test",
              "sha256": "0000000000000000000000000000000000000000000000000000000000000000",
              "aliases": ["uncached-model"],
              "root_path": "../models/uncached-model",
              "benchmark_entry": "model.onnx",
              "variants": []
            }
          ]
        }
        """);
    }

    public void Dispose()
    {
        try
        {
            if (Directory.Exists(_root))
            {
                Directory.Delete(_root, recursive: true);
            }
        }
        catch
        {
            // Best-effort temp cleanup.
        }
    }

    [Fact]
    public void Discover_ReturnsOnlyCachedManifestVariants()
    {
        BundledModelManifestRegistry registry = BundledModelManifestRegistry.Load(_manifestPath);

        IReadOnlyList<TrtRtxSmokeCatalog.Target> targets =
            CachedModelSmokeCatalog.Discover(registry, _cacheDirectory);

        Assert.Equal(2, targets.Count);
        Assert.Contains(targets, target =>
            target.ModelReference == "whisper" && target.Variant is null);
        Assert.Contains(targets, target =>
            target.ModelReference == "whisper" && target.Variant == "fp16");
        Assert.DoesNotContain(targets, target => target.ModelReference == "uncached-model");
        Assert.DoesNotContain(targets, target => target.Variant == "fp16-default");
    }

    [Fact]
    public void Discover_UsesCacheManifestEntriesWhenSourceFilesAlsoExist()
    {
        string sourceDirectory = Path.Join(_root, "models", "whisper", "onnx");
        Directory.CreateDirectory(sourceDirectory);
        File.WriteAllText(Path.Join(sourceDirectory, "model.onnx"), "");
        File.WriteAllText(Path.Join(sourceDirectory, "model_fp16.onnx"), "");

        BundledModelManifestRegistry registry = BundledModelManifestRegistry.Load(_manifestPath);

        IReadOnlyList<TrtRtxSmokeCatalog.Target> targets =
            CachedModelSmokeCatalog.Discover(registry, _cacheDirectory);

        Assert.Equal(2, targets.Count);
        Assert.Contains(targets, target =>
            target.ModelReference == "whisper" && target.Variant is null);
        Assert.Contains(targets, target =>
            target.ModelReference == "whisper" && target.Variant == "fp16");
    }

    [Fact]
    public void DiscoverForProvider_ReportsUnsupportedVariantsAsSkipped()
    {
        BundledModelManifestRegistry registry = BundledModelManifestRegistry.Load(_manifestPath);

        IReadOnlyList<CachedSmokeProviderTarget> cpuTargets =
            CachedModelSmokeCatalog.DiscoverForProvider(
                registry,
                _cacheDirectory,
                ExecutionProviderKind.Cpu);
        Assert.All(cpuTargets, target => Assert.Null(target.SkipReason));

        IReadOnlyList<CachedSmokeProviderTarget> trtTargets =
            CachedModelSmokeCatalog.DiscoverForProvider(
                registry,
                _cacheDirectory,
                ExecutionProviderKind.TensorRTRtx);
        CachedSmokeProviderTarget fp16 = Assert.Single(
            trtTargets,
            target => target.Target.Variant == "fp16");
        Assert.NotNull(fp16.SkipReason);
        Assert.Contains("tensorrt", fp16.SkipReason, StringComparison.OrdinalIgnoreCase);
    }

    [Fact]
    public void Discover_AppliesModelAndVariantFilters()
    {
        BundledModelManifestRegistry registry = BundledModelManifestRegistry.Load(_manifestPath);

        IReadOnlyList<TrtRtxSmokeCatalog.Target> fp16Only =
            CachedModelSmokeCatalog.Discover(registry, _cacheDirectory, variantFilter: ["fp16"]);
        Assert.Single(fp16Only);
        Assert.Equal("fp16", fp16Only[0].Variant);

        IReadOnlyList<TrtRtxSmokeCatalog.Target> modelMatch =
            CachedModelSmokeCatalog.Discover(registry, _cacheDirectory, modelFilter: ["whisper"]);
        Assert.Equal(2, modelMatch.Count);

        IReadOnlyList<TrtRtxSmokeCatalog.Target> noMatch =
            CachedModelSmokeCatalog.Discover(registry, _cacheDirectory, modelFilter: ["does-not-match"]);
        Assert.Empty(noMatch);

        IReadOnlyList<TrtRtxSmokeCatalog.Target> sharedPathAlias =
            CachedModelSmokeCatalog.Discover(registry, _cacheDirectory, variantFilter: ["fp16-default"]);
        TrtRtxSmokeCatalog.Target sharedPathTarget = Assert.Single(sharedPathAlias);
        Assert.Equal("fp16-default", sharedPathTarget.Variant);
    }

    [Fact]
    public void DiscoverForProvider_AppliesIsDefaultVariantSupportToSyntheticDefault()
    {
        BundledModelManifestRegistry registry = BundledModelManifestRegistry.Load(_manifestPath);

        IReadOnlyList<CachedSmokeProviderTarget> trtTargets =
            CachedModelSmokeCatalog.DiscoverForProvider(
                registry,
                _cacheDirectory,
                ExecutionProviderKind.TensorRTRtx);

        CachedSmokeProviderTarget defaultTarget = Assert.Single(
            trtTargets,
            target => target.Target.Variant is null);
        Assert.NotNull(defaultTarget.SkipReason);
        Assert.Contains("tensorrt", defaultTarget.SkipReason, StringComparison.OrdinalIgnoreCase);
    }

    [Fact]
    public void Resolver_ResolvesCachedDefaultAndVariantCandidates()
    {
        BundledModelManifestRegistry registry = BundledModelManifestRegistry.Load(_manifestPath);
        var resolver = new BenchmarkModelPathResolver(registry, _cacheDirectory);

        BenchmarkModelResolutionResult discovery = resolver.Discover("whisper");
        // Resolver discovery also exposes directory-discovered ONNX files; the smoke catalog
        // filters those out, but the raw resolver intentionally reports them.
        Assert.Equal(4, discovery.Candidates.Count);

        BenchmarkModelCandidate fp16 = resolver.ResolveSingle("whisper", "fp16");
        Assert.Equal("fp16", fp16.VariantAlias);
        Assert.EndsWith("model_fp16.onnx", fp16.ModelPath, StringComparison.OrdinalIgnoreCase);

        BenchmarkModelCandidate defaultCandidate = resolver.ResolveSingle("whisper");
        Assert.Equal("default", defaultCandidate.VariantAlias);
        Assert.EndsWith("model.onnx", defaultCandidate.ModelPath, StringComparison.OrdinalIgnoreCase);
    }
}
