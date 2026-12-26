using System.Runtime.CompilerServices;
using Trackdub.Contracts.Pipeline;
using Trackdub.Contracts.Translation;
using Trackdub.Domain;
using Trackdub.Domain.Translation;
using Trackdub.Inference.Onnx.QwenTextRefinement;
using Trackdub.Inference.Pipelines.TextRefinement;
using Trackdub.Inference.Pipelines.Translation;
using Trackdub.Inference.Runtime.Routing;

namespace Trackdub.Inference.Tests;

public sealed class NeutralRoutingCharacterizationTests
{
    private static readonly TextRefinementInputSegment[] RefinementSegments =
        [new(0, 0, 1, "hello world")];

    private static readonly CondensationInputSegment[] CondensationSegments =
        [new(0, "draft text that is long", "source text", HardMax: 20, TargetBudget: 15)];

    [Fact]
    public async Task RoutedTranslationEngine_ProvisionerRunsBeforeRouterAndForwardsOptions_Batch()
    {
        List<string> callOrder = [];
        var provisioner = new RecordingProvisioner(callOrder, "provisioned-alias");
        var route = CreateAvailableRoute("madlad");
        var router = new RecordingTranslationLanguageRouter(callOrder, route);
        var adapter = new RecordingTranslationAdapter("madlad");
        var engine = new RoutedTranslationEngine(router, [adapter], provisioner);

        TranslationRequest request = new(
            "en",
            "fr",
            [new TranslationInputSegment(0, 0, 1, "hello")],
            PreferredModelAlias: "user-alias",
            PreferredModelVariantAlias: "int4",
            PreferredExecutionProvider: "cuda");

        IReadOnlyList<TranslatedTextSegment> result = await engine.TranslateAsync(request, CancellationToken.None);

        Assert.Single(result);
        Assert.Equal(["provision", "route"], callOrder);
        Assert.Equal("user-alias", provisioner.LastPreferredModelAlias);
        Assert.Equal("int4", provisioner.LastPreferredModelVariantAlias);
        Assert.Equal("cuda", provisioner.LastPreferredExecutionProvider);
        Assert.Equal("provisioned-alias", router.LastPreferredModelAlias);
    }

    [Fact]
    public async Task RoutedTranslationEngine_ProvisionerRunsBeforeRouterAndForwardsOptions_Stream()
    {
        List<string> callOrder = [];
        var provisioner = new RecordingProvisioner(callOrder, "provisioned-stream-alias");
        var route = CreateAvailableRoute("madlad");
        var router = new RecordingTranslationLanguageRouter(callOrder, route);
        var adapter = new RecordingStreamingTranslationAdapter("madlad");
        var engine = new RoutedTranslationEngine(router, [adapter], provisioner);

        TranslationRequest request = new(
            "en",
            "fr",
            [new TranslationInputSegment(0, 0, 1, "hello")],
            PreferredModelAlias: "user-stream-alias",
            PreferredModelVariantAlias: "fp16",
            PreferredExecutionProvider: "cpu");

        List<PipelineStreamItem<TranslatedTextSegment>> items = [];
        await foreach (PipelineStreamItem<TranslatedTextSegment> item in engine.TranslateStreamAsync(
            request,
            Guid.NewGuid(),
            "snap-1",
            Guid.NewGuid(),
            CancellationToken.None))
        {
            items.Add(item);
        }

        Assert.Single(items);
        Assert.Equal(["provision", "route"], callOrder);
        Assert.Equal("user-stream-alias", provisioner.LastPreferredModelAlias);
        Assert.Equal("fp16", provisioner.LastPreferredModelVariantAlias);
        Assert.Equal("cpu", provisioner.LastPreferredExecutionProvider);
        Assert.Equal("provisioned-stream-alias", router.LastPreferredModelAlias);
    }

    [Fact]
    public async Task RoutedTranslationEngine_MetadataUsesAdapterProvenanceAndRouteFallbacks_BatchAndStream()
    {
        var routeProvenance = new TranslationModelProvenance("org/route-model", "route-rev", "sha-route", new Dictionary<string, string>(), null, "1");
        var adapterProvenance = new TranslationModelProvenance("org/adapter-model", "adapter-rev", "sha-adapter", new Dictionary<string, string>(), null, "1");
        var route = CreateAvailableRoute(
            "madlad",
            modelId: "route-model-id",
            preferredModelAlias: "route-alias",
            provenance: routeProvenance);
        var router = new RecordingTranslationLanguageRouter([], route);

        var batchAdapter = new MetadataTranslationAdapter("madlad", summary: null, adapterProvenance);
        var batchEngine = new RoutedTranslationEngine(router, [batchAdapter]);
        await batchEngine.TranslateAsync(
            new TranslationRequest("en", "fr", [new TranslationInputSegment(0, 0, 1, "hello")]),
            CancellationToken.None);

        Assert.Null(batchEngine.LastExecutionSummary);
        Assert.Equal("route-model-id", batchEngine.LastExecutionMetadata?.ModelId);
        Assert.Equal("route-alias", batchEngine.LastExecutionMetadata?.ModelAlias);
        Assert.Equal(adapterProvenance, batchEngine.LastExecutionMetadata?.ModelProvenance);

        var streamAdapter = new RecordingStreamingTranslationAdapter("madlad", summary: null, adapterProvenance);
        var streamEngine = new RoutedTranslationEngine(router, [streamAdapter]);
        await foreach (PipelineStreamItem<TranslatedTextSegment> item in streamEngine.TranslateStreamAsync(
            new TranslationRequest("en", "fr", [new TranslationInputSegment(0, 0, 1, "hello")]),
            Guid.NewGuid(),
            "snap-2",
            Guid.NewGuid(),
            CancellationToken.None))
        {
            // Drain stream to populate LastExecutionMetadata on the routed engine.
            _ = item;
        }

        Assert.Null(streamEngine.LastExecutionSummary);
        Assert.Equal("route-model-id", streamEngine.LastExecutionMetadata?.ModelId);
        Assert.Equal("route-alias", streamEngine.LastExecutionMetadata?.ModelAlias);
        Assert.Equal(adapterProvenance, streamEngine.LastExecutionMetadata?.ModelProvenance);
    }

    [Fact]
    public async Task RoutedTranslationEngine_UnavailableRoute_ThrowsReasonOrDefaultMessage()
    {
        var explicitReason = new TranslationRouteSelection(
            "en", "ja", TranslationRoutingKind.Direct, IsAvailable: false,
            ProviderName: "none", RouteDetail: "missing", UnavailableReason: "Custom missing reason.");
        var explicitEngine = new RoutedTranslationEngine(
            new RecordingTranslationLanguageRouter([], explicitReason),
            [new RecordingTranslationAdapter("madlad")]);
        InvalidOperationException explicitEx = await Assert.ThrowsAsync<InvalidOperationException>(() =>
            explicitEngine.TranslateAsync(
                new TranslationRequest("en", "ja", [new TranslationInputSegment(0, 0, 1, "hi")]),
                CancellationToken.None));
        Assert.Equal("Custom missing reason.", explicitEx.Message);

        var defaultReason = new TranslationRouteSelection(
            "en", "ko", TranslationRoutingKind.Direct, IsAvailable: false,
            ProviderName: "none", RouteDetail: "missing", UnavailableReason: null);
        var defaultEngine = new RoutedTranslationEngine(
            new RecordingTranslationLanguageRouter([], defaultReason),
            [new RecordingTranslationAdapter("madlad")]);
        InvalidOperationException defaultEx = await Assert.ThrowsAsync<InvalidOperationException>(() =>
            defaultEngine.TranslateAsync(
                new TranslationRequest("en", "ko", [new TranslationInputSegment(0, 0, 1, "hi")]),
                CancellationToken.None));
        Assert.Equal("Translation route en -> ko is not available.", defaultEx.Message);
    }

    [Fact]
    public async Task RoutedTranslationEngine_InvalidAdapterSetsAndEngineFamily_Throw()
    {
        var available = CreateAvailableRoute("madlad");
        var router = new RecordingTranslationLanguageRouter([], available);

        var emptyAdapters = new RoutedTranslationEngine(router, []);
        InvalidOperationException emptyEx = await Assert.ThrowsAsync<InvalidOperationException>(() =>
            emptyAdapters.TranslateAsync(
                new TranslationRequest("en", "fr", [new TranslationInputSegment(0, 0, 1, "hi")]),
                CancellationToken.None));
        Assert.Equal("No translation inference adapters are registered.", emptyEx.Message);

        var missingFamilyRoute = CreateAvailableRoute("   ");
        var missingFamilyEngine = new RoutedTranslationEngine(
            new RecordingTranslationLanguageRouter([], missingFamilyRoute),
            [new RecordingTranslationAdapter("madlad")]);
        InvalidOperationException missingFamilyEx = await Assert.ThrowsAsync<InvalidOperationException>(() =>
            missingFamilyEngine.TranslateAsync(
                new TranslationRequest("en", "fr", [new TranslationInputSegment(0, 0, 1, "hi")]),
                CancellationToken.None));
        Assert.Equal("Translation route en -> fr did not specify an engine family.", missingFamilyEx.Message);

        var unregisteredEngine = new RoutedTranslationEngine(
            router,
            [new RecordingTranslationAdapter("opus-mt")]);
        InvalidOperationException unregisteredEx = await Assert.ThrowsAsync<InvalidOperationException>(() =>
            unregisteredEngine.TranslateAsync(
                new TranslationRequest("en", "fr", [new TranslationInputSegment(0, 0, 1, "hi")]),
                CancellationToken.None));
        Assert.Equal("No translation inference adapter is registered for engine family 'madlad'.", unregisteredEx.Message);
    }

    [Theory]
    [InlineData(null)]
    [InlineData("")]
    [InlineData("   ")]
    public async Task RoutedTextRefinementEngine_BlankAlias_UsesDefaultPolicyFamily(string? alias)
    {
        var qwen = new FakeTextRefinementEngine("qwen-instruct", withReporter: true);
        var gemini = new FakeTextRefinementEngine("gemini-refinement-cloud", withReporter: true);
        var router = new RoutedTextRefinementEngine([gemini, qwen]);

        IReadOnlyList<RefinedTextSegment> result = await router.RefineAsync(
            new TextRefinementRequest(RefinementSegments, PreferredModelAlias: alias),
            CancellationToken.None);

        Assert.Equal("qwen-instruct", Assert.Single(result).RefinedText);
        Assert.Equal(qwen.LastExecutionSummary, router.LastExecutionSummary);
    }

    [Fact]
    public async Task RoutedTextRefinementEngine_ExactAndGeminiPrefixMatch_AndUnknownFallback()
    {
        var qwen = new FakeTextRefinementEngine("qwen-instruct", withReporter: false);
        var gemini = new FakeTextRefinementEngine("gemini-refinement-cloud", withReporter: true);
        var other = new FakeTextRefinementEngine("apple-foundation", withReporter: true);
        var router = new RoutedTextRefinementEngine([other, gemini, qwen]);

        await router.RefineAsync(
            new TextRefinementRequest(RefinementSegments, PreferredModelAlias: "APPLE-FOUNDATION"),
            CancellationToken.None);
        Assert.Equal(1, other.RefineCalls);
        Assert.Equal(other.LastExecutionSummary, router.LastExecutionSummary);

        await router.RefineAsync(
            new TextRefinementRequest(RefinementSegments, PreferredModelAlias: "GEMINI-3.8-FLASH"),
            CancellationToken.None);
        Assert.Equal(1, gemini.RefineCalls);
        Assert.Equal(gemini.LastExecutionSummary, router.LastExecutionSummary);

        await router.RefineAsync(
            new TextRefinementRequest(RefinementSegments, PreferredModelAlias: "unmatched"),
            CancellationToken.None);
        Assert.Equal(1, qwen.RefineCalls);
        Assert.Null(router.LastExecutionSummary);
    }

    [Fact]
    public async Task RoutedTextRefinementEngine_MissingDefaultFallsBackToFirstEngine_AndCustomPolicyOverrides()
    {
        var first = new FakeTextRefinementEngine("first-engine", withReporter: true);
        var second = new FakeTextRefinementEngine("second-engine", withReporter: true);
        var fallbackRouter = new RoutedTextRefinementEngine([first, second]);

        IReadOnlyList<RefinedTextSegment> fallbackResult = await fallbackRouter.RefineAsync(
            new TextRefinementRequest(RefinementSegments),
            CancellationToken.None);
        Assert.Equal("first-engine", Assert.Single(fallbackResult).RefinedText);

        var customPolicy = new DefaultTextRefinementRoutingPolicy("second-engine", ["local"]);
        var customRouter = new RoutedTextRefinementEngine([first, second], customPolicy);

        IReadOnlyList<RefinedTextSegment> defaultResult = await customRouter.RefineAsync(
            new TextRefinementRequest(RefinementSegments),
            CancellationToken.None);
        Assert.Equal("second-engine", Assert.Single(defaultResult).RefinedText);

        IReadOnlyList<RefinedTextSegment> prefixResult = await customRouter.RefineAsync(
            new TextRefinementRequest(RefinementSegments, PreferredModelAlias: "local-custom"),
            CancellationToken.None);
        Assert.Equal("second-engine", Assert.Single(prefixResult).RefinedText);
    }

    [Fact]
    public async Task RoutedTextRefinementEngine_EmptyEngines_ThrowsExactMessage()
    {
        var router = new RoutedTextRefinementEngine([]);
        InvalidOperationException ex = await Assert.ThrowsAsync<InvalidOperationException>(() =>
            router.RefineAsync(new TextRefinementRequest(RefinementSegments), CancellationToken.None));
        Assert.Equal("No text refinement inference engines are registered.", ex.Message);
    }

    [Fact]
    public async Task RoutedTextRefinementEngine_CondenseAsync_RoutesAndRejectsNonCondensingEngines()
    {
        var defaultEngine = new FakeCondensingRefinementEngine("qwen-instruct");
        var customEngine = new FakeCondensingRefinementEngine("custom-condenser");
        var refineOnlyEngine = new FakeTextRefinementEngine("refine-only", withReporter: true);
        var router = new RoutedTextRefinementEngine([refineOnlyEngine, customEngine, defaultEngine]);

        IReadOnlyList<CondensedTextSegment> defaultResult = await router.CondenseAsync(
            new CondensationRequest(CondensationSegments, "es"),
            CancellationToken.None);
        Assert.Equal("qwen-instruct", Assert.Single(defaultResult).Text);
        Assert.Equal(defaultEngine.LastExecutionSummary, router.LastExecutionSummary);

        IReadOnlyList<CondensedTextSegment> aliasResult = await router.CondenseAsync(
            new CondensationRequest(CondensationSegments, "es", PreferredModelAlias: "custom-condenser"),
            CancellationToken.None);
        Assert.Equal("custom-condenser", Assert.Single(aliasResult).Text);
        Assert.Equal(customEngine.LastExecutionSummary, router.LastExecutionSummary);

        NotSupportedException ex = await Assert.ThrowsAsync<NotSupportedException>(() =>
            router.CondenseAsync(
                new CondensationRequest(CondensationSegments, "es", PreferredModelAlias: "refine-only"),
                CancellationToken.None));
        Assert.Contains("refine-only", ex.Message, StringComparison.Ordinal);
    }

    [Fact]
    public void QwenTextRefinementEngine_ImplementsNeutralRefinementAndCondensationAdapters()
    {
        Assert.True(typeof(ITextRefinementEngineAdapter).IsAssignableFrom(typeof(QwenTextRefinementEngine)));
        Assert.True(typeof(ITextCondensationEngineAdapter).IsAssignableFrom(typeof(QwenTextRefinementEngine)));
    }

    private static TranslationRouteSelection CreateAvailableRoute(
        string engineFamily,
        string? modelId = "madlad-model",
        string? preferredModelAlias = "madlad400-mt",
        TranslationModelProvenance? provenance = null) =>
        new(
            "en",
            "fr",
            TranslationRoutingKind.Pivot,
            IsAvailable: true,
            ProviderName: "madlad400",
            RouteDetail: "MADLAD-400 pivot",
            ModelId: modelId,
            PreferredModelAlias: preferredModelAlias,
            EngineFamily: engineFamily,
            ModelProvenance: provenance);

    private sealed class RecordingProvisioner(List<string> callOrder, string? returnedAlias) : ITranslationModelProvisioner
    {
        public string? LastPreferredModelAlias { get; private set; }
        public string? LastPreferredModelVariantAlias { get; private set; }
        public string? LastPreferredExecutionProvider { get; private set; }

        public Task RefreshAsync(CancellationToken cancellationToken) => Task.CompletedTask;

        public Task<string?> EnsureAsync(
            string sourceLanguage,
            string targetLanguage,
            string? preferredModelAlias,
            CancellationToken cancellationToken,
            IProgress<string>? preparationProgress = null,
            string? preferredModelVariantAlias = null,
            string? preferredExecutionProvider = null)
        {
            callOrder.Add("provision");
            LastPreferredModelAlias = preferredModelAlias;
            LastPreferredModelVariantAlias = preferredModelVariantAlias;
            LastPreferredExecutionProvider = preferredExecutionProvider;
            return Task.FromResult(returnedAlias);
        }
    }

    private sealed class RecordingTranslationLanguageRouter(List<string> callOrder, TranslationRouteSelection route)
        : ITranslationLanguageRouter
    {
        public string? LastPreferredModelAlias { get; private set; }

        public Task<IReadOnlyList<TranslationTargetLanguageOption>> GetSupportedTargetLanguagesAsync(
            string sourceLanguage,
            CancellationToken cancellationToken) =>
            Task.FromResult<IReadOnlyList<TranslationTargetLanguageOption>>([]);

        public Task<TranslationRouteSelection> ResolveRouteAsync(
            string sourceLanguage,
            string targetLanguage,
            CancellationToken cancellationToken,
            string? preferredModelAlias = null)
        {
            callOrder.Add("route");
            LastPreferredModelAlias = preferredModelAlias;
            return Task.FromResult(route);
        }
    }

    private sealed class RecordingTranslationAdapter(string engineFamily) : ITranslationEngineAdapter
    {
        public string EngineFamily => engineFamily;

        public Task<IReadOnlyList<TranslatedTextSegment>> TranslateAsync(
            TranslationRequest request,
            CancellationToken cancellationToken) =>
            Task.FromResult<IReadOnlyList<TranslatedTextSegment>>(
                request.Segments.Select(s => new TranslatedTextSegment(s.Index, s.StartSeconds, s.EndSeconds, s.Text)).ToArray());
    }

    private sealed class MetadataTranslationAdapter(
        string engineFamily,
        StageRuntimeExecutionSummary? summary,
        TranslationModelProvenance? provenance)
        : ITranslationEngineAdapter, IStageRuntimeExecutionReporter, ITranslationExecutionMetadataReporter
    {
        public string EngineFamily => engineFamily;

        public StageRuntimeExecutionSummary? LastExecutionSummary => summary;

        public TranslationExecutionMetadata? LastExecutionMetadata =>
            new("adapter-provider", null, null, null, TranslationRoutingKind.Pivot, provenance);

        public Task<IReadOnlyList<TranslatedTextSegment>> TranslateAsync(
            TranslationRequest request,
            CancellationToken cancellationToken) =>
            Task.FromResult<IReadOnlyList<TranslatedTextSegment>>(
                request.Segments.Select(s => new TranslatedTextSegment(s.Index, s.StartSeconds, s.EndSeconds, s.Text)).ToArray());
    }

    private sealed class RecordingStreamingTranslationAdapter(
        string engineFamily,
        StageRuntimeExecutionSummary? summary = null,
        TranslationModelProvenance? provenance = null)
        : IStreamingTranslationEngineAdapter, IStageRuntimeExecutionReporter, ITranslationExecutionMetadataReporter
    {
        public string EngineFamily => engineFamily;

        public StageRuntimeExecutionSummary? LastExecutionSummary => summary;

        public TranslationExecutionMetadata? LastExecutionMetadata =>
            provenance is null
                ? null
                : new TranslationExecutionMetadata("adapter-provider", null, null, null, TranslationRoutingKind.Pivot, provenance);

        public Task<IReadOnlyList<TranslatedTextSegment>> TranslateAsync(
            TranslationRequest request,
            CancellationToken cancellationToken) =>
            throw new NotSupportedException();

        public async IAsyncEnumerable<PipelineStreamItem<TranslatedTextSegment>> TranslateStreamAsync(
            TranslationRequest request,
            Guid runId,
            string snapshotId,
            Guid sourceRevisionId,
            [EnumeratorCancellation] CancellationToken cancellationToken)
        {
            await Task.Yield();
            long seq = 0;
            foreach (TranslationInputSegment seg in request.Segments)
            {
                yield return PipelineStreamItemFactory.CreateTranslation(
                    new TranslatedTextSegment(seg.Index, seg.StartSeconds, seg.EndSeconds, seg.Text),
                    runId,
                    snapshotId,
                    sourceRevisionId,
                    seq++);
            }
        }
    }

    private sealed class FakeTextRefinementEngine(string family, bool withReporter)
        : ITextRefinementEngine, IStageRuntimeExecutionReporter
    {
        public int RefineCalls { get; private set; }

        public string EngineFamily => family;

        public StageRuntimeExecutionSummary? LastExecutionSummary =>
            withReporter ? new StageRuntimeExecutionSummary("req-" + family, "sel-" + family) : null;

        public Task<IReadOnlyList<RefinedTextSegment>> RefineAsync(
            TextRefinementRequest request,
            CancellationToken cancellationToken)
        {
            RefineCalls++;
            return Task.FromResult<IReadOnlyList<RefinedTextSegment>>(
            [
                new RefinedTextSegment(0, 0, 1, "hello world", family, family, true, TextRefinementGuardStatus.Accepted, [])
            ]);
        }
    }

    private sealed class FakeCondensingRefinementEngine(string family)
        : ITextRefinementEngine, ITextCondensationEngine, IStageRuntimeExecutionReporter
    {
        public string EngineFamily => family;

        public StageRuntimeExecutionSummary? LastExecutionSummary { get; } =
            new("req-" + family, "sel-" + family);

        public Task<IReadOnlyList<RefinedTextSegment>> RefineAsync(
            TextRefinementRequest request,
            CancellationToken cancellationToken) =>
            Task.FromResult<IReadOnlyList<RefinedTextSegment>>([]);

        public Task<IReadOnlyList<CondensedTextSegment>> CondenseAsync(
            CondensationRequest request,
            CancellationToken cancellationToken) =>
            Task.FromResult<IReadOnlyList<CondensedTextSegment>>(
            [
                new CondensedTextSegment(0, family, true, TextRefinementGuardStatus.Accepted, [])
            ]);
    }
}
