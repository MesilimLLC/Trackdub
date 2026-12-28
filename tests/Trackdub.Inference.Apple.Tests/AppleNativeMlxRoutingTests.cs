using Trackdub.Contracts.Pipeline;
using Trackdub.Domain;
using Trackdub.Inference.Apple;
using Trackdub.Inference.Pipelines.Translation;
using Trackdub.Inference.Runtime.ModelManifest;
using Trackdub.Inference.Runtime.Planning;

namespace Trackdub.Inference.Apple.Tests;

/// <summary>
/// Verifies the MLX translation/TTS manifest entries, the Apple plan-contributor gates for the
/// Translation and Tts stages, and the Apple translation route contributor. All worker interaction
/// is faked; no macOS host is required.
/// </summary>
public sealed class AppleNativeMlxRoutingTests
{
    private const string TranslationAlias = "mlx-qwen3-translation";
    private const string TtsAlias = "mlx-qwen3-tts";

    [Theory]
    [InlineData(RuntimeStage.Asr, "fluid-audio-parakeet", "fluid-audio-parakeet", null, null, "en_US")]
    [InlineData(RuntimeStage.Asr, "whisperkit", "whisperkit", null, AppleWorkerConstants.WhisperKitDefaultQuantizedTurboVariant, "en_US")]
    [InlineData(RuntimeStage.Asr, "whisperkit-base", "whisperkit", null, AppleWorkerConstants.WhisperKitBaseVariant, "en_US")]
    [InlineData(RuntimeStage.Asr, "whisperkit", "whisperkit", "small", AppleWorkerConstants.WhisperKitSmallVariant, "en_US")]
    [InlineData(RuntimeStage.Tts, "fluid-audio-kokoro", "fluid-audio-kokoro", null, null, "es_ES")]
    public async Task RuntimeManagedAppleModels_AreSelectableWithoutSyntheticHashes(
        RuntimeStage stage, string alias, string engineFamily, string? preferredVariant, string? expectedVariant, string expectedLocale)
    {
        BundledModelManifestRegistry registry = LoadRegistry();
        Assert.True(registry.TryResolve(alias, out BundledModelManifestResolution? entry));
        Assert.True(entry!.Entry.RuntimeManagedAsset);
        Assert.True(entry.Entry.CommercialUseVerified);
        Assert.True(entry.Entry.ExplicitSelectionOnly);
        Assert.Empty(entry.Entry.Sha256);
        Assert.Empty(entry.Entry.DownloadFiles);
        Assert.False(entry.Entry.RedistributionAllowed);
        foreach (string status in new[] { "installed", "not_installed" })
        {
            var fallback = new ManifestPlannerStub();
            var worker = new FakeMlxWorkerClient(status);
            var planner = CreatePlanner(fallback, worker, registry);
            StageRuntimePlan plan = await planner.PlanAsync(new StageRuntimePlanningRequest(stage, alias,
                SourceLanguage: "en", TargetLanguage: "es", RequirePreferredModelAlias: true, PreferredModelVariantAlias: preferredVariant),
                TestContext.Current.CancellationToken);
            Assert.Equal(status == "installed" ? StageRuntimePlanStatus.Ready : StageRuntimePlanStatus.DownloadRequired, plan.Status);
            Assert.Equal(engineFamily, plan.EngineFamily);
            Assert.Equal(RuntimeBackendIds.AppleNative, plan.BackendId);
            Assert.Equal(expectedVariant, plan.Variant);
            Assert.Equal(expectedVariant, worker.LastProbeVariant);
            Assert.Equal(expectedLocale, worker.LastProbeLocale);
            Assert.Null(fallback.LastRequest);
            if (status == "installed") Assert.Equal(RuntimeModelIntegrityStatus.Skipped, plan.ModelIntegrityStatus);
        }
    }

    [Fact]
    public async Task WhisperKit_RejectsUnknownVariantWithoutProbing()
    {
        var worker = new FakeMlxWorkerClient("installed");
        var planner = CreatePlanner(new ManifestPlannerStub(), worker, LoadRegistry());
        var plan = await planner.PlanAsync(new StageRuntimePlanningRequest(RuntimeStage.Asr, "whisperkit",
            SourceLanguage: "en", RequirePreferredModelAlias: true, PreferredModelVariantAlias: "unknown-repo-variant"), TestContext.Current.CancellationToken);
        Assert.Equal(StageRuntimePlanStatus.Blocked, plan.Status);
        Assert.Equal(RuntimePlanFallbackCode.NoCompatibleVariant, plan.Fallback?.Code);
        Assert.Equal(0, worker.ProbeCount);
    }

    [Fact]
    public void BundledManifest_DeclaresMlxEntriesWithVerifiedGovernanceMetadata()
    {
        BundledModelManifestRegistry registry = LoadRegistry();

        Assert.True(registry.TryResolve(TranslationAlias, out BundledModelManifestResolution? translation));
        Assert.Equal(AppleWorkerConstants.MlxQwen3TranslationModelId, translation!.Entry.ModelId);
        Assert.Equal("translation", translation.Entry.Task);
        Assert.Equal(AppleWorkerConstants.MlxQwen3TranslationEngineFamily, translation.Entry.EngineFamily);
        Assert.Equal("Apache-2.0", translation.Entry.License);
        Assert.True(translation.Entry.CommercialAllowed);
        Assert.True(translation.Entry.CommercialUseVerified);
        Assert.True(translation.Entry.ExplicitSelectionOnly);
        Assert.False(translation.Entry.VoiceCloning);
        Assert.Equal(AppleWorkerConstants.MlxQwen3TranslationModelRevision, translation.Entry.Revision);
        Assert.Equal(AppleWorkerConstants.MlxQwen3TranslationWeightsSha256, translation.Entry.Sha256);

        Assert.True(registry.TryResolve(TtsAlias, out BundledModelManifestResolution? tts));
        Assert.Equal(AppleWorkerConstants.MlxQwen3TtsModelId, tts!.Entry.ModelId);
        Assert.Equal("tts", tts.Entry.Task);
        Assert.Equal(AppleWorkerConstants.MlxQwen3TtsEngineFamily, tts.Entry.EngineFamily);
        Assert.Equal("Apache-2.0", tts.Entry.License);
        Assert.True(tts.Entry.CommercialAllowed);
        Assert.True(tts.Entry.CommercialUseVerified);
        Assert.True(tts.Entry.ExplicitSelectionOnly);
        // The MLX TTS engine treats reference audio as voice cloning, so the entry must carry
        // the consent requirement the loader enforces for cloning models.
        Assert.True(tts.Entry.VoiceCloning);
        Assert.True(tts.Entry.RequiresUserConsent);
        Assert.Equal(AppleWorkerConstants.MlxQwen3TtsModelRevision, tts.Entry.Revision);
        Assert.Equal(AppleWorkerConstants.MlxQwen3TtsWeightsSha256, tts.Entry.Sha256);

        // The model id itself must resolve as a reference (registry ModelId fallback).
        Assert.True(registry.TryResolve(AppleWorkerConstants.MlxQwen3TranslationModelId, out BundledModelManifestResolution? byId));
        Assert.Equal(AppleWorkerConstants.MlxQwen3TranslationEngineFamily, byId!.Entry.EngineFamily);
    }

    [Fact]
    public async Task MlxTts_ExplicitAliasWithInstalledAsset_ProducesReadyApplePlan()
    {
        var fallback = new ManifestPlannerStub();
        var planner = CreatePlanner(fallback, new FakeMlxWorkerClient(installStatus: "installed"), LoadRegistry());

        StageRuntimePlan plan = await planner.PlanAsync(
            new StageRuntimePlanningRequest(RuntimeStage.Tts, TtsAlias, SourceLanguage: "en", RequirePreferredModelAlias: true),
            TestContext.Current.CancellationToken);

        Assert.Equal(StageRuntimePlanStatus.Ready, plan.Status);
        Assert.Equal(RuntimeBackendIds.AppleNative, plan.BackendId);
        Assert.Equal(AppleWorkerConstants.MlxQwen3TtsEngineFamily, plan.EngineFamily);
        Assert.Equal(AppleWorkerConstants.MlxQwen3TtsModelId, plan.ModelId);
        Assert.Null(fallback.LastRequest);
    }

    [Fact]
    public async Task MlxTranslation_ExplicitAliasWithInstalledAsset_ProducesReadyApplePlan()
    {
        var fallback = new ManifestPlannerStub();
        var planner = CreatePlanner(fallback, new FakeMlxWorkerClient(installStatus: "installed"), LoadRegistry());

        StageRuntimePlan plan = await planner.PlanAsync(
            new StageRuntimePlanningRequest(RuntimeStage.Translation, TranslationAlias, SourceLanguage: "en", TargetLanguage: "es", RequirePreferredModelAlias: true),
            TestContext.Current.CancellationToken);

        Assert.Equal(StageRuntimePlanStatus.Ready, plan.Status);
        Assert.Equal(RuntimeBackendIds.AppleNative, plan.BackendId);
        Assert.Equal(AppleWorkerConstants.MlxQwen3TranslationEngineFamily, plan.EngineFamily);
        Assert.Equal(AppleWorkerConstants.MlxQwen3TranslationModelId, plan.ModelId);
        Assert.Null(fallback.LastRequest);
    }

    [Theory]
    [InlineData(RuntimeStage.Tts, TtsAlias)]
    [InlineData(RuntimeStage.Translation, TranslationAlias)]
    public async Task MlxExplicitAlias_WithoutInstalledAsset_ProducesDownloadRequiredPlan(RuntimeStage stage, string alias)
    {
        var fallback = new ManifestPlannerStub();
        var planner = CreatePlanner(fallback, new FakeMlxWorkerClient(installStatus: "not_installed"), LoadRegistry());

        StageRuntimePlan plan = await planner.PlanAsync(
            new StageRuntimePlanningRequest(stage, alias, SourceLanguage: "en", RequirePreferredModelAlias: true),
            TestContext.Current.CancellationToken);

        Assert.Equal(StageRuntimePlanStatus.DownloadRequired, plan.Status);
        Assert.Equal(RuntimePlanFallbackCode.ModelNotCached, plan.Fallback?.Code);
        Assert.Null(fallback.LastRequest);
    }

    [Fact]
    public async Task MlxTranslation_ExplicitAliasWithUnavailableWorker_IsBlocked()
    {
        var fallback = new ManifestPlannerStub();
        var planner = CreatePlanner(fallback, new FakeMlxWorkerClient(installStatus: "installed", isWorkerAvailable: false), LoadRegistry());

        StageRuntimePlan plan = await planner.PlanAsync(
            new StageRuntimePlanningRequest(RuntimeStage.Translation, TranslationAlias, SourceLanguage: "en", RequirePreferredModelAlias: true),
            TestContext.Current.CancellationToken);

        Assert.Equal(StageRuntimePlanStatus.Blocked, plan.Status);
        Assert.Equal(RuntimePlanFallbackCode.ProviderUnavailable, plan.Fallback?.Code);
        Assert.Null(fallback.LastRequest);
    }

    [Fact]
    public async Task MlxAliasOnWrongStage_FallsThroughToManifestPlanner()
    {
        var fallback = new ManifestPlannerStub();
        var planner = CreatePlanner(fallback, new FakeMlxWorkerClient(installStatus: "installed"), LoadRegistry());
        var request = new StageRuntimePlanningRequest(RuntimeStage.Translation, TtsAlias, SourceLanguage: "en");

        await planner.PlanAsync(request, TestContext.Current.CancellationToken);

        Assert.Same(request, fallback.LastRequest);
    }

    [Theory]
    [InlineData(RuntimeStage.Tts)]
    [InlineData(RuntimeStage.Translation)]
    public async Task MlxFamilies_AutomaticSelection_FallsThroughToManifestPlanner(RuntimeStage stage)
    {
        var fallback = new ManifestPlannerStub();
        var planner = CreatePlanner(fallback, new FakeMlxWorkerClient(installStatus: "installed"), LoadRegistry());
        var request = new StageRuntimePlanningRequest(stage, SourceLanguage: "en");

        await planner.PlanAsync(request, TestContext.Current.CancellationToken);

        Assert.Same(request, fallback.LastRequest);
    }

    [Fact]
    public async Task MlxTranslationRoute_InstalledAlias_ProducesAvailableAppleRoute()
    {
        var contributor = new AppleNativeTranslationRouteContributor(
            new FakeMlxWorkerClient(installStatus: "installed"), LoadRegistry());

        TranslationRouteSelection route = await contributor.ResolveRouteAsync(
            "en", "es", TestContext.Current.CancellationToken, TranslationAlias);

        Assert.True(route.IsAvailable);
        Assert.Equal(TranslationRoutingKind.Direct, route.RoutingKind);
        Assert.Equal(TranslationPreparationStatus.Ready, route.PreparationStatus);
        Assert.Equal(RuntimeBackendIds.AppleNative, route.ProviderName);
        Assert.Equal(AppleWorkerConstants.MlxQwen3TranslationEngineFamily, route.EngineFamily);
        Assert.Equal(AppleWorkerConstants.MlxQwen3TranslationModelId, route.ModelId);
        Assert.Equal(TranslationAlias, route.PreferredModelAlias);
    }

    [Fact]
    public async Task MlxTranslationRoute_NotInstalledAsset_ProducesSelectableDownloadRequiredRoute()
    {
        var contributor = new AppleNativeTranslationRouteContributor(
            new FakeMlxWorkerClient(installStatus: "not_installed"), LoadRegistry());

        TranslationRouteSelection route = await contributor.ResolveRouteAsync(
            "en", "es", TestContext.Current.CancellationToken, TranslationAlias);

        Assert.False(route.IsAvailable);
        Assert.True(route.IsSelectable);
        Assert.Equal(TranslationPreparationStatus.DownloadRequired, route.PreparationStatus);
        Assert.Equal(AppleWorkerConstants.MlxQwen3TranslationEngineFamily, route.EngineFamily);
        Assert.Contains("Apple worker", route.UnavailableReason, StringComparison.OrdinalIgnoreCase);
    }

    [Fact]
    public async Task MlxTranslationRoute_UnavailableWorker_ProducesExplicitUnavailableRoute()
    {
        var contributor = new AppleNativeTranslationRouteContributor(
            new FakeMlxWorkerClient(installStatus: "installed", isWorkerAvailable: false), LoadRegistry());

        TranslationRouteSelection route = await contributor.ResolveRouteAsync(
            "en", "es", TestContext.Current.CancellationToken, TranslationAlias);

        Assert.False(route.IsAvailable);
        Assert.False(route.IsSelectable);
        Assert.Contains("worker is unavailable", route.UnavailableReason, StringComparison.OrdinalIgnoreCase);
    }

    [Theory]
    [InlineData(null)]
    [InlineData("")]
    [InlineData("opus-en-es")]
    [InlineData("no-such-model")]
    public async Task MlxTranslationRoute_NonAppleAlias_DoesNotClaim(string? alias)
    {
        var contributor = new AppleNativeTranslationRouteContributor(
            new FakeMlxWorkerClient(installStatus: "installed"), LoadRegistry());

        TranslationRouteSelection route = await contributor.ResolveRouteAsync(
            "en", "es", TestContext.Current.CancellationToken, alias);

        Assert.False(route.IsAvailable);
        Assert.Equal("none", route.ProviderName);
        Assert.Null(route.ModelId);
        Assert.Null(route.EngineFamily);
    }

    [Fact]
    public async Task MlxTranslationRoute_ModelIdReference_IsClaimed()
    {
        var contributor = new AppleNativeTranslationRouteContributor(
            new FakeMlxWorkerClient(installStatus: "installed"), LoadRegistry());

        TranslationRouteSelection route = await contributor.ResolveRouteAsync(
            "en", "es", TestContext.Current.CancellationToken, AppleWorkerConstants.MlxQwen3TranslationModelId);

        Assert.True(route.IsAvailable);
        Assert.Equal(AppleWorkerConstants.MlxQwen3TranslationEngineFamily, route.EngineFamily);
    }

    [Theory]
    [InlineData("unknown", true, "license is unknown")]
    [InlineData("Apache-2.0", false, "does not allow commercial use")]
    public async Task MlxTranslationRoute_UnsafeLicense_FailsClosedWithoutProbing(
        string license, bool commercialAllowed, string expectedReason)
    {
        var worker = new FakeMlxWorkerClient(installStatus: "installed");
        var contributor = new AppleNativeTranslationRouteContributor(
            worker, LoadMlxTranslationRegistry(license, commercialAllowed));

        TranslationRouteSelection route = await contributor.ResolveRouteAsync(
            "en", "es", TestContext.Current.CancellationToken, TranslationAlias);

        Assert.False(route.IsAvailable);
        Assert.False(route.IsSelectable);
        Assert.Contains(expectedReason, route.UnavailableReason, StringComparison.OrdinalIgnoreCase);
        Assert.Equal(0, worker.ProbeCount);
    }

    [Fact]
    public async Task MlxTranslationRoute_UnverifiedCommercialUse_FailsClosedWithoutProbing()
    {
        var worker = new FakeMlxWorkerClient(installStatus: "installed");
        var contributor = new AppleNativeTranslationRouteContributor(
            worker, LoadMlxTranslationRegistry("Apache-2.0", commercialAllowed: true));

        TranslationRouteSelection route = await contributor.ResolveRouteAsync(
            "en", "es", TestContext.Current.CancellationToken, TranslationAlias);

        Assert.False(route.IsAvailable);
        Assert.False(route.IsSelectable);
        Assert.Contains("not verified", route.UnavailableReason, StringComparison.OrdinalIgnoreCase);
        Assert.Equal(0, worker.ProbeCount);
    }

    [Theory]
    [InlineData("tts", "translation")]
    [InlineData("translation", "tts")]
    public async Task MlxTranslationRoute_IncompatibleManifestMetadata_FailsClosed(string task, string capability)
    {
        var worker = new FakeMlxWorkerClient(installStatus: "installed");
        var contributor = new AppleNativeTranslationRouteContributor(worker,
            LoadMlxTranslationRegistry("Apache-2.0", commercialAllowed: true, commercialUseVerified: true, task: task, capability: capability));

        TranslationRouteSelection route = await contributor.ResolveRouteAsync(
            "en", "es", TestContext.Current.CancellationToken, TranslationAlias);

        Assert.False(route.IsAvailable);
        Assert.False(route.IsSelectable);
        Assert.Contains("required task and capability", route.UnavailableReason, StringComparison.OrdinalIgnoreCase);
        Assert.Equal(0, worker.ProbeCount);
    }

    [Fact]
    public async Task CompositeRouter_MlxAlias_PrefersAvailableAppleRouteOverOnnxUnavailable()
    {
        var onnxRoute = new TranslationRouteSelection(
            "en", "es", TranslationRoutingKind.Unavailable, IsAvailable: false,
            ProviderName: "none", RouteDetail: "Unavailable",
            UnavailableReason: $"Selected translation model '{TranslationAlias}' is not available for this language pair.");
        var router = new CompositeTranslationLanguageRouter(
        [
            new StubRouteContributor("onnx", 100, onnxRoute),
            new AppleNativeTranslationRouteContributor(new FakeMlxWorkerClient(installStatus: "installed"), LoadRegistry()),
        ]);

        TranslationRouteSelection route = await router.ResolveRouteAsync(
            "en", "es", TestContext.Current.CancellationToken, TranslationAlias);

        Assert.True(route.IsAvailable);
        Assert.Equal(AppleWorkerConstants.MlxQwen3TranslationEngineFamily, route.EngineFamily);
    }

    [Fact]
    public async Task CompositeRouter_AutomaticRequest_KeepsOnnxRoute()
    {
        var onnxRoute = new TranslationRouteSelection(
            "en", "es", TranslationRoutingKind.Direct, IsAvailable: true,
            ProviderName: "opus-mt", RouteDetail: "Ready",
            ModelId: "onnx-community/opus-mt-en-es", EngineFamily: "opus-mt",
            PreparationStatus: TranslationPreparationStatus.Ready);
        var router = new CompositeTranslationLanguageRouter(
        [
            new StubRouteContributor("onnx", 100, onnxRoute),
            new AppleNativeTranslationRouteContributor(new FakeMlxWorkerClient(installStatus: "installed"), LoadRegistry()),
        ]);

        TranslationRouteSelection route = await router.ResolveRouteAsync(
            "en", "es", TestContext.Current.CancellationToken);

        Assert.Same(onnxRoute, route);
    }

    [Fact]
    public async Task CompositeRouter_MlxAliasNotInstalled_ReturnsSelectableAppleDownloadRoute()
    {
        var onnxRoute = new TranslationRouteSelection(
            "en", "es", TranslationRoutingKind.Unavailable, IsAvailable: false,
            ProviderName: "none", RouteDetail: "Unavailable",
            UnavailableReason: $"Selected translation model '{TranslationAlias}' is not available for this language pair.");
        var router = new CompositeTranslationLanguageRouter(
        [
            new StubRouteContributor("onnx", 100, onnxRoute),
            new AppleNativeTranslationRouteContributor(new FakeMlxWorkerClient(installStatus: "not_installed"), LoadRegistry()),
        ]);

        TranslationRouteSelection route = await router.ResolveRouteAsync(
            "en", "es", TestContext.Current.CancellationToken, TranslationAlias);

        Assert.False(route.IsAvailable);
        Assert.True(route.IsSelectable);
        Assert.Equal(TranslationPreparationStatus.DownloadRequired, route.PreparationStatus);
        Assert.Equal(AppleWorkerConstants.MlxQwen3TranslationEngineFamily, route.EngineFamily);
    }

    private static BundledModelManifestRegistry LoadRegistry()
    {
        Assert.True(
            BundledModelManifestRegistry.TryLoadDefault(out BundledModelManifestRegistry? registry, out string? error),
            error);
        return registry!;
    }

    private static BundledModelManifestRegistry LoadMlxTranslationRegistry(
        string license, bool commercialAllowed, bool commercialUseVerified = false,
        string task = "translation", string capability = "translation")
    {
        string dir = Path.Join(Path.GetTempPath(), $"trackdub-mlx-manifest-{Guid.NewGuid():N}");
        Directory.CreateDirectory(dir);
        string path = Path.Join(dir, "test.manifest.json");
        File.WriteAllText(path, $$"""
            {"models":[{"model_id":"mlx-community/Qwen3-4B-Instruct-2507-4bit","task":"{{task}}","engine_family":"mlx-qwen3-translation",
            "capabilities":["{{capability}}"],"license":"{{license}}","commercial_allowed":{{(commercialAllowed ? "true" : "false")}},
            "redistribution_allowed":false,"requires_attribution":false,"requires_user_consent":false,
            "voice_cloning":false,"commercial_use_verified":{{(commercialUseVerified ? "true" : "false")}},"root_path":"models/x","benchmark_entry":"x",
            "sha256":"0000000000000000000000000000000000000000000000000000000000000000",
            "aliases":["mlx-qwen3-translation"]}]}
            """);
        return BundledModelManifestRegistry.Load(path);
    }

    private static CompositeRuntimePlanner CreatePlanner(
        IRuntimePlanner fallback,
        IAppleWorkerClient worker,
        BundledModelManifestRegistry registry) =>
        new(fallback, [new AppleNativeRuntimePlanContributor(worker, registry)]);

    private sealed class ManifestPlannerStub : IRuntimePlanner
    {
        public StageRuntimePlanningRequest? LastRequest { get; private set; }

        public Task<StageRuntimePlan> PlanAsync(
            StageRuntimePlanningRequest request, CancellationToken cancellationToken = default)
        {
            LastRequest = request;
            return Task.FromResult(new StageRuntimePlan { Stage = request.Stage, Status = StageRuntimePlanStatus.Ready });
        }

        public void InvalidatePlanCache()
        {
        }
    }

    private sealed class StubRouteContributor(string backendId, int priority, TranslationRouteSelection route)
        : ITranslationRouteContributor
    {
        public string BackendId => backendId;

        public int Priority => priority;

        public Task<IReadOnlyList<TranslationTargetLanguageOption>> GetSupportedTargetLanguagesAsync(
            string sourceLanguage, CancellationToken cancellationToken) =>
            Task.FromResult<IReadOnlyList<TranslationTargetLanguageOption>>([]);

        public Task<TranslationRouteSelection> ResolveRouteAsync(
            string sourceLanguage,
            string targetLanguage,
            CancellationToken cancellationToken,
            string? preferredModelAlias = null) =>
            Task.FromResult(route);
    }

    private sealed class FakeMlxWorkerClient(string installStatus, bool isWorkerAvailable = true) : IAppleWorkerClient
    {
        public bool IsWorkerAvailable => isWorkerAvailable;

        public int ProbeCount { get; private set; }
        public string? LastProbeVariant { get; private set; }
        public string? LastProbeLocale { get; private set; }

        public Task<AppleWorkerResponse> ProbeEngineVariantAsync(string engineFamily, string? modelVariant = null,
            string? locale = null, string? modelDirectory = null, string? requestedAcceleration = null,
            bool allowUnquantizedTurbo = false, CancellationToken cancellationToken = default)
        {
            LastProbeVariant = modelVariant;
            LastProbeLocale = locale;
            return ProbeEngineAsync(engineFamily, locale, modelDirectory, requestedAcceleration, cancellationToken);
        }


        public Task<AppleWorkerResponse> AcquireAsync(
            string locale,
            int? timeoutSeconds = null,
            double? maxCacheGb = null,
            CancellationToken cancellationToken = default) =>
            throw new NotSupportedException();

        public Task<AppleWorkerResponse> TranscribeAsync(
            string audioPath,
            string locale,
            string? requestedAcceleration = null,
            bool includeVolatileResults = true,
            bool failOnEmptyFinal = true,
            int? timeoutSeconds = null,
            CancellationToken cancellationToken = default) =>
            throw new NotSupportedException();

        public Task<AppleWorkerResponse> ProbeAsync(
            string? locale = null,
            string? requestedAcceleration = null,
            CancellationToken cancellationToken = default) =>
            ProbeEngineAsync(AppleWorkerConstants.MlxQwen3TranslationEngineFamily, locale, cancellationToken: cancellationToken);

        public Task<AppleWorkerResponse> ProbeEngineAsync(
            string engineFamily,
            string? locale = null,
            string? modelDirectory = null,
            string? requestedAcceleration = null,
            CancellationToken cancellationToken = default)
        {
            ProbeCount++;
            return Task.FromResult(new AppleWorkerResponse(
                Id: "probe-mlx",
                ProtocolVersion: AppleWorkerConstants.ProtocolVersion,
                WorkerVersion: AppleWorkerConstants.DefaultWorkerVersion,
                BackendId: RuntimeBackendIds.AppleNative,
                Ok: true,
                Probe: new AppleProbePayload(
                    Available: true,
                    EngineFamily: engineFamily,
                    OsVersion: "27.3.0",
                    OsBuild: "26C62",
                    ChipModel: "Apple M1",
                    Reason: null,
                    FluidAudioModels: new AppleFluidAudioModelMetadata(
                        ModelRepo: engineFamily,
                        ModelRevision: "pinned",
                        PackageRevision: "1.0",
                        ModelsDirectory: modelDirectory,
                        InstallStatus: installStatus,
                        DownloadDurationMs: null,
                        CompilationDurationMs: null,
                        CacheHit: string.Equals(installStatus, "installed", StringComparison.OrdinalIgnoreCase),
                        ExcludedModels: [],
                        Bundles: []))));
        }
    }
}
