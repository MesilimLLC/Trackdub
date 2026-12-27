using Trackdub.Contracts;
using Trackdub.Contracts.Pipeline;
using Trackdub.Contracts.Translation;
using Trackdub.Inference.Onnx.Translation;
using Trackdub.Inference.Runtime.ModelManifest;
using static Trackdub.Inference.Tests.TranslationRouterManifestSpecs;
using static Trackdub.Inference.Tests.TranslationLanguageRouterTestSetup;

namespace Trackdub.Inference.Tests;

public sealed partial class TranslationLanguageRouterTests
{
    [Fact]
    public async Task ResolveRouteAsync_WhenOpusAutoHasNoCoverage_NeverFallsThroughToMadlad()
    {
        using var workspace = CreateWorkspace();
        BundledModelManifestRegistry registry = workspace.WriteManifest(CreateMadladSpec());
        TranslationLanguageRouter router = CreateMadladRouter(workspace, registry);

        TranslationRouteSelection route = await router.ResolveRouteAsync(
            "en", "sw", CancellationToken.None, preferredModelAlias: OpusMtAutoModel.Alias);

        Assert.False(route.IsAvailable);
        Assert.Equal(TranslationRoutingKind.Unavailable, route.RoutingKind);
        Assert.Equal("none", route.ProviderName);
        Assert.Equal(
            "Opus MT has no model for English to Swahili. Choose a different target language or a cloud provider.",
            route.UnavailableReason);
    }

    [Fact]
    public async Task ResolveRouteAsync_WhenOpusAutoDownloadsOff_ReportsDownloadsOff()
    {
        using var workspace = CreateWorkspace();
        BundledModelManifestRegistry registry = workspace.WriteManifest(
            CreateTranslationSpec("test/opus-mt-en-de", ["opus-en-de"], "manifest-models/en-de", new ManifestLanguagePairSpec("en", "de")));
        TranslationLanguageRouter router = CreateRouter(
            registry,
            new RouterSettings(StudioSettings.Default with { OfflineMode = true, AutoDownloadTranslationModels = true }));

        TranslationRouteSelection route = await router.ResolveRouteAsync(
            "en", "de", CancellationToken.None, preferredModelAlias: OpusMtAutoModel.Alias);

        Assert.False(route.IsAvailable);
        Assert.Equal(
            "Opus MT needs the English to German model, but automatic model downloads are turned off. You can download it in Settings under Models.",
            route.UnavailableReason);
    }

    [Fact]
    public async Task ResolveRouteAsync_WhenOpusAutoPairIsInstalled_SelectsDirectRoute()
    {
        using var workspace = CreateWorkspace();
        BundledModelManifestRegistry registry = workspace.WriteManifest(
            CreateTranslationSpec(
                "Helsinki-NLP/opus-mt-en-es",
                ["opus-en-es", "helsinki-opus-en-es"],
                "manifest-models/opus-en-es"),
            CreateMadladSpec());
        TranslationLanguageRouter router = CreateDirectAndPivotRouter(workspace, registry);

        TranslationRouteSelection route = await router.ResolveRouteAsync(
            "en", "es", CancellationToken.None, preferredModelAlias: OpusMtAutoModel.Alias);

        Assert.True(route.IsAvailable);
        Assert.Equal(TranslationRoutingKind.Direct, route.RoutingKind);
        Assert.Equal("Helsinki-NLP/opus-mt-en-es", route.ModelId);
    }

    [Fact]
    public async Task ResolveRouteAsync_WhenOpusAutoPairIsDownloadable_ReportsDownloadRequired()
    {
        using var workspace = CreateWorkspace();
        BundledModelManifestRegistry registry = workspace.WriteManifest(CreateTranslationSpec("test/dynamic", ["dynamic"], "dynamic"));
        BundledModelManifestEntry original = registry.Entries.Single();
        registry.AddCatalogEntries([original with {
            ModelId = "test/xx-yy", Aliases = ["xx-yy"],
            LanguageCoverage = new ModelLanguageCoverage([], [], [new Trackdub.Inference.Runtime.ModelManifest.ModelLanguagePair("xx", "yy")]),
            CommercialAllowed = true, CommercialUseVerified = true, DownloadFiles = ["onnx/encoder_model.onnx"]
        }]);
        TranslationLanguageRouter router = CreateRouter(
            registry,
            new RouterSettings(StudioSettings.Default with { OfflineMode = false, AutoDownloadTranslationModels = true }));

        TranslationRouteSelection route = await router.ResolveRouteAsync(
            "xx", "yy", CancellationToken.None, preferredModelAlias: OpusMtAutoModel.Alias);

        Assert.Equal(TranslationPreparationStatus.DownloadRequired, route.Status);
        Assert.Equal("test/xx-yy", route.ModelId);
    }

    [Fact]
    public async Task ResolveRouteAsync_WhenCachedIncompleteSinglePairExists_SelectsUncachedMultiPairDownload()
    {
        using var workspace = CreateWorkspace();
        BundledModelManifestRegistry registry = workspace.WriteManifest(
            CreateTranslationSpec("test/opus-mt-en-es", ["en-es"], "manifest-models/en-es"));
        BundledModelManifestEntry singlePair = registry.Entries.Single();
        registry.AddCatalogEntries(
        [
            singlePair with
            {
                ModelId = "test/opus-mt-en-ROMANCE",
                Aliases = ["en-romance"],
                LanguageCoverage = new ModelLanguageCoverage([], [],
                [
                    new Trackdub.Inference.Runtime.ModelManifest.ModelLanguagePair("en", "es"),
                    new Trackdub.Inference.Runtime.ModelManifest.ModelLanguagePair("en", "fr")
                ]),
                CommercialAllowed = true,
                CommercialUseVerified = true,
                DownloadFiles = ["onnx/encoder_model.onnx"]
            }
        ]);
        string incompleteRoot = workspace.CreateCacheRoot("test/opus-mt-en-es");
        workspace.WriteCacheFile(incompleteRoot, "onnx/encoder_model.onnx");
        TranslationLanguageRouter router = CreateRouter(
            registry,
            new RouterSettings(StudioSettings.Default with { OfflineMode = false, AutoDownloadTranslationModels = true }),
            ("test/opus-mt-en-es", incompleteRoot));

        TranslationRouteSelection route = await router.ResolveRouteAsync(
            "en", "es", CancellationToken.None, preferredModelAlias: OpusMtAutoModel.Alias);

        Assert.Equal(TranslationPreparationStatus.DownloadRequired, route.Status);
        Assert.Equal("test/opus-mt-en-ROMANCE", route.ModelId);
    }

    [Fact]
    public async Task ResolveRouteAsync_WhenOpusAutoSourceUnknown_ReportsTranscribeFirst()
    {
        using var workspace = CreateWorkspace();
        BundledModelManifestRegistry registry = workspace.WriteManifest(CreateMadladSpec());
        TranslationLanguageRouter router = CreateMadladRouter(workspace, registry);

        TranslationRouteSelection route = await router.ResolveRouteAsync(
            "auto", "de", CancellationToken.None, preferredModelAlias: OpusMtAutoModel.Alias);

        Assert.False(route.IsAvailable);
        Assert.Equal("Transcribe first so the source language is known.", route.UnavailableReason);
        Assert.Equal(TranslationPreparationStatus.SourceUnresolved, route.Status);
    }
    [Fact]
    public async Task OptInPrecisionVariantIsNotSelectedAutomaticallyButCanBeRequested()
    {
        using var workspace = CreateWorkspace();
        BundledModelManifestRegistry registry = workspace.WriteManifest(
            CreateTranslationSpec("test/opus-en-es", ["opus-en-es"], "manifest-models/base"));
        BundledModelManifestEntry baseline = registry.Entries.Single();
        registry.AddCatalogEntries([baseline with
        {
            ModelId = "test/opus-en-es-int8", Aliases = ["opus-en-es-int8"], ExplicitSelectionOnly = true
        }]);
        string optInRoot = workspace.CreateCacheRoot("test/opus-en-es-int8");
        workspace.WriteOpusCacheFiles(optInRoot);
        TranslationLanguageRouter router = CreateRouter(registry, settings: null, ("test/opus-en-es-int8", optInRoot));
        TranslationRouteSelection automatic = await router.ResolveRouteAsync("en", "es", CancellationToken.None, preferredModelAlias: OpusMtAutoModel.Alias);
        Assert.NotEqual("test/opus-en-es-int8", automatic.ModelId);
        TranslationRouteSelection explicitRoute = await router.ResolveRouteAsync("en", "es", CancellationToken.None, preferredModelAlias: "opus-en-es-int8");
        Assert.True(explicitRoute.IsAvailable);
        Assert.Equal("test/opus-en-es-int8", explicitRoute.ModelId);
    }

}
