using Trackdub.Contracts.Pipeline;
using Trackdub.Domain;
using Trackdub.Inference.Apple;
using Trackdub.Inference.Runtime.ModelManifest;
using Trackdub.Inference.Runtime.Planning;

namespace Trackdub.Inference.Apple.Tests;

public sealed class SpeechAnalyzerEngineTests
{
    [Theory]
    [InlineData("speech-analyzer", "installed", StageRuntimePlanStatus.Ready)]
    [InlineData("apple/speech-analyzer", "supported", StageRuntimePlanStatus.DownloadRequired)]
    [InlineData("apple/speech-analyzer", "unsupported", StageRuntimePlanStatus.Blocked)]
    public async Task ExplicitSpeechAnalyzer_UsesWorkerReadiness(
        string alias, string installStatus, StageRuntimePlanStatus expectedStatus)
    {
        var planner = CreatePlanner(new ManifestPlannerStub(), new FakeAppleWorkerClient(
            probeHandler: (locale, _) =>
            {
                Assert.Equal("es_ES", locale);
                return Task.FromResult(CreateProbeResponse(available: true, installStatus: installStatus, assetVersion: null));
            }), LoadSpeechAnalyzerRegistry("custom", commercialAllowed: true));

        StageRuntimePlan plan = await planner.PlanAsync(
            new StageRuntimePlanningRequest(RuntimeStage.Asr, alias, SourceLanguage: "es-ES", RequirePreferredModelAlias: true),
            TestContext.Current.CancellationToken);

        Assert.Equal(expectedStatus, plan.Status);
        Assert.Equal(RuntimeBackendIds.AppleNative, plan.BackendId);
        Assert.Equal(AppleWorkerConstants.SpeechAnalyzerModelId, plan.ModelId);
        Assert.Null(plan.ExecutionProvider);
        Assert.Null(plan.VerifiedAcceleration);
    }

    [Fact]
    public async Task ExplicitFluidAudio_IdentifiesUnavailableWorkerAndLeavesAutomaticSelectionToManifestPlanner()
    {
        var fallback = new ManifestPlannerStub();
        var planner = CreatePlanner(fallback, new FakeAppleWorkerClient(isWorkerAvailable: false), LoadRegistry());

        StageRuntimePlan blocked = await planner.PlanAsync(
            new StageRuntimePlanningRequest(RuntimeStage.Diarization, AppleWorkerConstants.FluidAudioModelRepo),
            TestContext.Current.CancellationToken);
        Assert.Equal(AppleWorkerConstants.FluidAudioModelId, blocked.ModelId);
        Assert.Equal(RuntimePlanFallbackCode.ProviderUnavailable, blocked.Fallback?.Code);
        Assert.Null(fallback.LastRequest);

        var automatic = new StageRuntimePlanningRequest(RuntimeStage.Diarization);
        await planner.PlanAsync(automatic, TestContext.Current.CancellationToken);
        Assert.Same(automatic, fallback.LastRequest);
    }

    [Fact]
    public void BundledManifest_DeclaresAppleNativeEntriesWithGovernanceMetadata()
    {
        BundledModelManifestRegistry registry = LoadRegistry();

        Assert.True(registry.TryResolve("speech-analyzer", out BundledModelManifestResolution? speech));
        Assert.Equal(AppleWorkerConstants.SpeechAnalyzerModelId, speech!.Entry.ModelId);
        Assert.Equal("asr", speech.Entry.Task);
        Assert.Equal(AppleWorkerConstants.SpeechAnalyzerEngineFamily, speech.Entry.EngineFamily);
        Assert.NotEmpty(speech.Entry.Capabilities);
        Assert.NotEmpty(speech.Entry.LanguageCoverage.SourceLanguages);
        Assert.Equal("custom", speech.Entry.License);
        Assert.True(speech.Entry.OsManagedAsset);
        Assert.True(speech.Entry.CommercialAllowed);
        Assert.True(speech.Entry.CommercialUseVerified);
        Assert.NotNull(speech.Entry.CommercialLicenseEvidenceUrl);
        Assert.Empty(speech.Entry.Sha256);
        Assert.False(speech.Entry.RedistributionAllowed);
        Assert.True(speech.Entry.ExplicitSelectionOnly);
        Assert.Empty(speech.Entry.DownloadFiles);
        Assert.Empty(speech.Entry.DownloadMirrors);

        Assert.True(registry.TryResolve(AppleWorkerConstants.FluidAudioModelRepo, out BundledModelManifestResolution? fluid));
        Assert.Equal(AppleWorkerConstants.FluidAudioModelId, fluid!.Entry.ModelId);
        Assert.Equal("diarization", fluid.Entry.Task);
        Assert.Equal(AppleWorkerConstants.FluidAudioEngineFamily, fluid.Entry.EngineFamily);
        Assert.Equal("custom", fluid.Entry.License);
        Assert.True(fluid.Entry.CommercialAllowed);
        Assert.True(fluid.Entry.CommercialUseVerified);
        Assert.True(fluid.Entry.RedistributionAllowed);
        Assert.Equal(11, fluid.Entry.DownloadFileHashes.Count);
        Assert.Equal(
            "0964a66893fa5c3a574758257d30d2944669f44eeed5784b30ec3bab902012b3",
            fluid.Entry.DownloadFileHashes["NOTICE.md"]);
        Assert.True(fluid.Entry.ExplicitSelectionOnly);
    }

    [Theory]
    [InlineData("speech-analyzer")]
    [InlineData("apple/speech-analyzer")]
    public async Task SpeechAnalyzer_ResolvesFromManifestEntry(string alias)
    {
        var planner = CreatePlanner(
            new ManifestPlannerStub(), new FakeAppleWorkerClient(), LoadSpeechAnalyzerRegistry("custom", commercialAllowed: true));

        StageRuntimePlan plan = await planner.PlanAsync(
            new StageRuntimePlanningRequest(RuntimeStage.Asr, alias, SourceLanguage: "en", RequirePreferredModelAlias: true),
            TestContext.Current.CancellationToken);

        Assert.Equal(StageRuntimePlanStatus.Ready, plan.Status);
        Assert.Equal(AppleWorkerConstants.SpeechAnalyzerEngineFamily, plan.EngineFamily);
    }

    [Fact]
    public async Task SpeechAnalyzer_WithVerifiedOsManagedManifest_UsesWorkerReadiness()
    {
        var probes = 0;
        var planner = CreatePlanner(
            new ManifestPlannerStub(),
            new FakeAppleWorkerClient(probeHandler: (_, _) =>
            {
                probes++;
                return Task.FromResult(CreateProbeResponse(available: true, installStatus: "installed", assetVersion: null));
            }),
            LoadRegistry());

        StageRuntimePlan plan = await planner.PlanAsync(
            new StageRuntimePlanningRequest(RuntimeStage.Asr, "speech-analyzer", SourceLanguage: "en", RequirePreferredModelAlias: true),
            TestContext.Current.CancellationToken);

        Assert.Equal(StageRuntimePlanStatus.Ready, plan.Status);
        Assert.Equal(RuntimeModelIntegrityStatus.Skipped, plan.ModelIntegrityStatus);
        Assert.Equal(1, probes);
    }

    [Theory]
    [InlineData(null)]
    [InlineData("")]
    [InlineData("auto")]
    public async Task SpeechAnalyzer_WithoutExplicitSourceLanguage_IsBlockedInsteadOfDefaultingToEnglish(string? language)
    {
        var probes = 0;
        var planner = CreatePlanner(
            new ManifestPlannerStub(),
            new FakeAppleWorkerClient(probeHandler: (_, _) =>
            {
                probes++;
                return Task.FromResult(CreateProbeResponse(available: true, installStatus: "installed", assetVersion: null));
            }),
            LoadSpeechAnalyzerRegistry("custom", commercialAllowed: true));

        StageRuntimePlan plan = await planner.PlanAsync(
            new StageRuntimePlanningRequest(RuntimeStage.Asr, "speech-analyzer", SourceLanguage: language, RequirePreferredModelAlias: true),
            TestContext.Current.CancellationToken);

        Assert.Equal(StageRuntimePlanStatus.Blocked, plan.Status);
        Assert.Equal(RuntimePlanFallbackCode.UnsupportedLanguagePair, plan.Fallback?.Code);
        Assert.Contains("explicit source language", plan.Fallback?.Detail, StringComparison.OrdinalIgnoreCase);
        Assert.Equal(0, probes);
    }

    [Fact]
    public async Task SpeechAnalyzer_WithUnknownLicenseManifestEntry_IsBlockedWithoutProbingWorker()
    {
        string manifestPath = WriteManifestWithSpeechAnalyzerLicense("unknown", commercialAllowed: true, commercialUseVerified: false);
        var probes = 0;
        var planner = CreatePlanner(
            new ManifestPlannerStub(),
            new FakeAppleWorkerClient(probeHandler: (_, _) =>
            {
                probes++;
                return Task.FromResult(CreateProbeResponse(available: true, installStatus: "installed", assetVersion: null));
            }),
            BundledModelManifestRegistry.Load(manifestPath));

        StageRuntimePlan plan = await planner.PlanAsync(
            new StageRuntimePlanningRequest(RuntimeStage.Asr, "speech-analyzer", RequirePreferredModelAlias: true),
            TestContext.Current.CancellationToken);

        Assert.Equal(StageRuntimePlanStatus.Blocked, plan.Status);
        Assert.Equal(RuntimePlanFallbackCode.CommercialSafeExcluded, plan.Fallback?.Code);
        Assert.Contains("license is unknown", plan.Fallback?.Detail, StringComparison.OrdinalIgnoreCase);
        Assert.Equal(0, probes);
    }

    [Fact]
    public async Task SpeechAnalyzer_WithCommercialUseDisallowedManifestEntry_IsBlocked()
    {
        string manifestPath = WriteManifestWithSpeechAnalyzerLicense("custom", commercialAllowed: false, commercialUseVerified: false);
        var planner = CreatePlanner(
            new ManifestPlannerStub(), new FakeAppleWorkerClient(), BundledModelManifestRegistry.Load(manifestPath));

        StageRuntimePlan plan = await planner.PlanAsync(
            new StageRuntimePlanningRequest(RuntimeStage.Asr, "speech-analyzer", SourceLanguage: "en", RequirePreferredModelAlias: true),
            TestContext.Current.CancellationToken);

        Assert.Equal(StageRuntimePlanStatus.Blocked, plan.Status);
        Assert.Equal(RuntimePlanFallbackCode.CommercialSafeExcluded, plan.Fallback?.Code);
    }

    [Fact]
    public async Task SpeechAnalyzer_WithUnverifiedCommercialUse_IsBlockedWithoutProbingWorker()
    {
        var worker = new FakeAppleWorkerClient(probeHandler: (_, _) =>
            throw new InvalidOperationException("An unverified model must not probe the worker."));
        var registry = LoadSpeechAnalyzerRegistry("custom", commercialAllowed: true, commercialUseVerified: false);
        var planner = CreatePlanner(new ManifestPlannerStub(), worker, registry);
        var request = new StageRuntimePlanningRequest(RuntimeStage.Asr, "speech-analyzer", SourceLanguage: "en", RequirePreferredModelAlias: true);

        StageRuntimePlan plan = await planner.PlanAsync(request, TestContext.Current.CancellationToken);

        Assert.Equal(StageRuntimePlanStatus.Blocked, plan.Status);
        Assert.Equal(RuntimePlanFallbackCode.CommercialSafeExcluded, plan.Fallback?.Code);
        Assert.Contains("not verified", plan.Fallback?.Detail, StringComparison.OrdinalIgnoreCase);
    }

    [Theory]
    [InlineData("diarization", "asr")]
    [InlineData("asr", "translation")]
    public async Task SpeechAnalyzer_WithIncompatibleManifestTaskOrCapability_IsBlocked(string task, string capability)
    {
        var worker = new FakeAppleWorkerClient(probeHandler: (_, _) =>
            throw new InvalidOperationException("An incompatible model must not probe the worker."));
        var registry = LoadSpeechAnalyzerRegistry("custom", commercialAllowed: true, task: task, capability: capability);
        var fallback = new ManifestPlannerStub();
        var planner = CreatePlanner(fallback, worker, registry);
        var request = new StageRuntimePlanningRequest(RuntimeStage.Asr, "speech-analyzer", SourceLanguage: "en", RequirePreferredModelAlias: true);

        StageRuntimePlan plan = await planner.PlanAsync(request, TestContext.Current.CancellationToken);

        Assert.Equal(StageRuntimePlanStatus.Blocked, plan.Status);
        Assert.Equal(RuntimePlanFallbackCode.NoCompatibleVariant, plan.Fallback?.Code);
        Assert.Null(fallback.LastRequest);
    }

    [Theory]
    [InlineData("ru-RU", "[\"en\",\"es\"]")]
    [InlineData("en-US", "[]")]
    [InlineData("en-US", "[\"en-GB\"]")]
    public async Task SpeechAnalyzer_WithoutDeclaredLanguageCoverage_IsBlockedWithoutProbe(string language, string languages)
    {
        var worker = new FakeAppleWorkerClient(probeHandler: (_, _) =>
            throw new InvalidOperationException("An undocumented locale must not probe the worker."));
        var registry = LoadSpeechAnalyzerRegistry("custom", commercialAllowed: true, languages: languages);
        var planner = CreatePlanner(new ManifestPlannerStub(), worker, registry);
        var request = new StageRuntimePlanningRequest(RuntimeStage.Asr, "speech-analyzer", SourceLanguage: language, RequirePreferredModelAlias: true);

        StageRuntimePlan plan = await planner.PlanAsync(request, TestContext.Current.CancellationToken);

        Assert.Equal(StageRuntimePlanStatus.Blocked, plan.Status);
        Assert.Equal(RuntimePlanFallbackCode.UnsupportedLanguagePair, plan.Fallback?.Code);
    }

    [Fact]
    public async Task AppleAliasOnWrongStage_FallsThroughToManifestPlanner()
    {
        var fallback = new ManifestPlannerStub();
        var planner = CreatePlanner(fallback, new FakeAppleWorkerClient(), LoadRegistry());
        var request = new StageRuntimePlanningRequest(RuntimeStage.Diarization, "speech-analyzer");

        await planner.PlanAsync(request, TestContext.Current.CancellationToken);

        Assert.Same(request, fallback.LastRequest);
    }

    [Fact]
    public async Task ProbeResult_IsCachedPerEngineAndLocale_UntilInvalidatedOrExpired()
    {
        var time = new FakeTimeProvider();
        var probes = new List<string?>();
        var planner = CreatePlanner(
            new ManifestPlannerStub(),
            new FakeAppleWorkerClient(probeHandler: (locale, _) =>
            {
                probes.Add(locale);
                return Task.FromResult(CreateProbeResponse(available: true, installStatus: "installed", assetVersion: null));
            }),
            LoadSpeechAnalyzerRegistry("custom", commercialAllowed: true),
            time,
            TimeSpan.FromSeconds(30));
        StageRuntimePlanningRequest Request(string language) =>
            new(RuntimeStage.Asr, "speech-analyzer", SourceLanguage: language, RequirePreferredModelAlias: true);

        await planner.PlanAsync(Request("es-ES"), TestContext.Current.CancellationToken);
        await planner.PlanAsync(Request("es-ES"), TestContext.Current.CancellationToken);
        Assert.Single(probes);

        await planner.PlanAsync(Request("en-US"), TestContext.Current.CancellationToken);
        Assert.Equal(2, probes.Count);

        planner.InvalidatePlanCache();
        await planner.PlanAsync(Request("es-ES"), TestContext.Current.CancellationToken);
        Assert.Equal(3, probes.Count);

        time.Advance(TimeSpan.FromSeconds(31));
        await planner.PlanAsync(Request("es-ES"), TestContext.Current.CancellationToken);
        Assert.Equal(4, probes.Count);
    }

    private static BundledModelManifestRegistry LoadRegistry()
    {
        Assert.True(
            BundledModelManifestRegistry.TryLoadDefault(out BundledModelManifestRegistry? registry, out string? error),
            error);
        return registry!;
    }

    private static BundledModelManifestRegistry LoadSpeechAnalyzerRegistry(
        string license, bool commercialAllowed, bool commercialUseVerified = true,
        string task = "asr", string capability = "asr", string languages = "[\"en\",\"es\"]") =>
        BundledModelManifestRegistry.Load(WriteManifestWithSpeechAnalyzerLicense(license, commercialAllowed, commercialUseVerified, task, capability, languages));

    private static string WriteManifestWithSpeechAnalyzerLicense(
        string license, bool commercialAllowed, bool commercialUseVerified = true,
        string task = "asr", string capability = "asr", string languages = "[\"en\",\"es\"]")
    {
        string dir = Path.Join(Path.GetTempPath(), $"trackdub-apple-manifest-{Guid.NewGuid():N}");
        Directory.CreateDirectory(dir);
        string path = Path.Join(dir, "test.manifest.json");
        File.WriteAllText(path, $$"""
            {"models":[{"model_id":"apple/speech-analyzer","task":"{{task}}","engine_family":"speech-analyzer",
            "capabilities":["{{capability}}"],"language_coverage":{"source_languages":{{languages}}},"license":"{{license}}","commercial_allowed":{{(commercialAllowed ? "true" : "false")}},
            "redistribution_allowed":false,"requires_attribution":false,"requires_user_consent":false,
            "voice_cloning":false,"commercial_use_verified":{{(commercialUseVerified ? "true" : "false")}},"root_path":"models/x","benchmark_entry":"x",
            "sha256":"0000000000000000000000000000000000000000000000000000000000000000",
            "aliases":["speech-analyzer"]}]}
            """);
        return path;
    }

    private sealed class FakeTimeProvider : TimeProvider
    {
        private DateTimeOffset now = new(2026, 1, 1, 0, 0, 0, TimeSpan.Zero);

        public override DateTimeOffset GetUtcNow() => now;

        public void Advance(TimeSpan delta) => now += delta;
    }

    private static CompositeRuntimePlanner CreatePlanner(
        IRuntimePlanner fallback,
        IAppleWorkerClient worker,
        BundledModelManifestRegistry registry,
        TimeProvider? timeProvider = null,
        TimeSpan? probeCacheTtl = null) =>
        new(fallback, [new AppleNativeRuntimePlanContributor(worker, registry, timeProvider, probeCacheTtl)]);

    private sealed class ManifestPlannerStub : IRuntimePlanner
    {
        public StageRuntimePlanningRequest? LastRequest { get; private set; }

        public Task<StageRuntimePlan> PlanAsync(
            StageRuntimePlanningRequest request, CancellationToken cancellationToken = default)
        {
            LastRequest = request;
            return Task.FromResult(new StageRuntimePlan { Stage = request.Stage, Status = StageRuntimePlanStatus.Ready });
        }
    }

    [Fact]
    public async Task TranscribeAsync_SeparatesVolatileAndFinalAndReportsUnverifiedAcceleration()
    {
        using var audio = new TempWavFile();
        var worker = new FakeAppleWorkerClient(
            transcribeHandler: (_, _, _, _) => Task.FromResult(CreateSuccessTranscribeResponse(
                finalSegments:
                [
                    new AppleTranscriptSegmentPayload(0.0, 1.2, "The train leaves at noon.", IsFinal: true, AlternativeCount: 3),
                    new AppleTranscriptSegmentPayload(1.3, 2.5, "Please bring the blue bag.", IsFinal: true, AlternativeCount: 2),
                ],
                volatileSegments:
                [
                    new AppleTranscriptSegmentPayload(0.0, 0.8, "The train...", IsFinal: false, AlternativeCount: 1),
                ])));

        var engine = new SpeechAnalyzerAudioTranscriptionEngine(worker);
        IReadOnlyList<RecognizedTranscriptSegment> segments = await engine.TranscribeAsync(
            new AudioTranscriptionRequest(audio.Path, [new SpeechRegion(0, 0, 1.25), new SpeechRegion(1, 1.25, 6.3)], SourceLanguage: "en"),
            TestContext.Current.CancellationToken);

        Assert.Equal(2, segments.Count);
        Assert.Equal("The train leaves at noon.", segments[0].Text);
        Assert.Equal("Please bring the blue bag.", segments[1].Text);
        Assert.Equal("en_US", segments[0].DetectedLanguage);

        Assert.Single(engine.LastVolatileSegments);
        Assert.False(engine.LastVolatileSegments[0].IsFinal);

        Assert.NotNull(engine.LastExecutionSummary);
        Assert.Equal(RuntimeBackendIds.AppleNative, engine.LastExecutionSummary!.BackendId);
        Assert.Equal(RuntimeAccelerationKind.Ane, engine.LastExecutionSummary.PlannedAcceleration);
        Assert.Null(engine.LastExecutionSummary.VerifiedAcceleration);
        Assert.Equal(RuntimeExecutionVerificationLevels.AssetMetadataOnly, engine.LastExecutionSummary.ExecutionVerificationLevel);

        Assert.NotNull(engine.LastWorkerResponse);
        Assert.True(engine.LastWorkerResponse!.HasXpcMemoryGap);
        Assert.Contains(AppleWorkerConstants.XpcServiceName, engine.LastMemorySnapshot!.UnavailableTelemetry);
    }

    [Fact]
    public async Task TranscribeAsync_WithRegions_MapsWholeFileResultsOntoRequestedRegionIndices()
    {
        using var audio = new TempWavFile();
        var worker = new FakeAppleWorkerClient(
            transcribeHandler: (_, _, _, _) => Task.FromResult(CreateSuccessTranscribeResponse(
                finalSegments:
                [
                    new AppleTranscriptSegmentPayload(0.0, 4.0, "First passage.", IsFinal: true, AlternativeCount: 1),
                    new AppleTranscriptSegmentPayload(10.2, 11.0, "Retranscribed one.", IsFinal: true, AlternativeCount: 1),
                    new AppleTranscriptSegmentPayload(11.1, 12.0, "and two.", IsFinal: true, AlternativeCount: 1),
                    new AppleTranscriptSegmentPayload(30.0, 31.0, "Outside any region.", IsFinal: true, AlternativeCount: 1),
                ],
                volatileSegments: [])));

        var engine = new SpeechAnalyzerAudioTranscriptionEngine(worker);
        // A selective rerun asks for segment indices 3 and 7 only; the worker still transcribes the whole file.
        IReadOnlyList<RecognizedTranscriptSegment> segments = await engine.TranscribeAsync(
            new AudioTranscriptionRequest(audio.Path, [new SpeechRegion(3, 0.0, 5.0), new SpeechRegion(7, 10.0, 12.5), new SpeechRegion(9, 20.0, 21.0)], SourceLanguage: "en"),
            TestContext.Current.CancellationToken);

        Assert.Equal([3, 7, 9], segments.Select(static s => s.Index));
        Assert.Equal("First passage.", segments[0].Text);
        Assert.Equal("Retranscribed one. and two.", segments[1].Text);
        Assert.Equal(10.0, segments[1].StartSeconds);
        Assert.Equal(string.Empty, segments[2].Text);
        Assert.DoesNotContain(segments, static s => s.Text.Contains("Outside", StringComparison.Ordinal));
    }

    [Fact]
    public async Task TranscribeAsync_WithRegions_PrioritizesMidpointMatchesAndBestOverlapFallback()
    {
        using var audio = new TempWavFile();
        var worker = new FakeAppleWorkerClient(
            transcribeHandler: (_, _, _, _) => Task.FromResult(CreateSuccessTranscribeResponse(
                finalSegments:
                [
                    // Midpoint 5.0 is inside [4.9, 5.1], which must win over larger overlap in [0.0, 4.9].
                    new AppleTranscriptSegmentPayload(0.0, 10.0, "Midpoint wins.", IsFinal: true, AlternativeCount: 1),
                    // Midpoint 25.0 is in neither [20.0, 21.0] nor [26.0, 30.0]; larger overlap [26.0, 30.0] must win.
                    new AppleTranscriptSegmentPayload(20.0, 30.0, "Overlap wins.", IsFinal: true, AlternativeCount: 1),
                ],
                volatileSegments: [])));

        var engine = new SpeechAnalyzerAudioTranscriptionEngine(worker);
        IReadOnlyList<RecognizedTranscriptSegment> segments = await engine.TranscribeAsync(
            new AudioTranscriptionRequest(
                audio.Path,
                [
                    new SpeechRegion(0, 0.0, 4.9),
                    new SpeechRegion(1, 4.9, 5.1),
                    new SpeechRegion(2, 20.0, 21.0),
                    new SpeechRegion(3, 26.0, 30.0),
                ],
                SourceLanguage: "en"),
            TestContext.Current.CancellationToken);

        Assert.Equal(string.Empty, segments[0].Text);
        Assert.Equal("Midpoint wins.", segments[1].Text);
        Assert.Equal(string.Empty, segments[2].Text);
        Assert.Equal("Overlap wins.", segments[3].Text);
    }

    [Theory]
    [InlineData("unsupported_locale", "Locale 'zz_ZZ' is not supported.")]
    [InlineData("missing_asset", "SpeechAnalyzer asset is not installed.")]
    [InlineData("incompatible_audio_format", "Input audio format (8000Hz, 1ch) does not match 16000Hz, 1ch.")]
    [InlineData("worker_timeout", "Worker timed out.")]
    public async Task TranscribeAsync_PropagatesStructuredWorkerErrors(string code, string message)
    {
        using var audio = new TempWavFile();
        var worker = new FakeAppleWorkerClient(
            transcribeHandler: (_, _, _, _) => Task.FromResult(CreateErrorResponse(code, message, retryable: code == "worker_timeout")));

        var engine = new SpeechAnalyzerAudioTranscriptionEngine(worker);
        AppleWorkerException ex = await Assert.ThrowsAsync<AppleWorkerException>(() =>
            engine.TranscribeAsync(
                new AudioTranscriptionRequest(audio.Path, [new SpeechRegion(0, 0, 2.0)], SourceLanguage: "zz_ZZ"),
                TestContext.Current.CancellationToken));

        Assert.Equal(code, ex.ErrorCode);
        Assert.Equal(code == "worker_timeout", ex.Retryable);
        Assert.NotNull(engine.LastExecutionSummary);
        Assert.Null(engine.LastExecutionSummary!.VerifiedAcceleration);
    }

    [Fact]
    public async Task TranscribeAsync_FailsExplicitlyOnUnexpectedEmptyFinalOutput()
    {
        using var audio = new TempWavFile();
        var worker = new FakeAppleWorkerClient(
            transcribeHandler: (_, _, _, _) => Task.FromResult(CreateSuccessTranscribeResponse(
                finalSegments: [],
                volatileSegments: [new AppleTranscriptSegmentPayload(0.0, 0.5, "partial", IsFinal: false, AlternativeCount: 1)])));

        var engine = new SpeechAnalyzerAudioTranscriptionEngine(worker);
        AppleWorkerException ex = await Assert.ThrowsAsync<AppleWorkerException>(() =>
            engine.TranscribeAsync(
                new AudioTranscriptionRequest(audio.Path, [new SpeechRegion(0, 0, 5.0)], SourceLanguage: "en"),
                TestContext.Current.CancellationToken));

        Assert.Equal("empty_final_transcript", ex.ErrorCode);
    }

    [Fact]
    public async Task TranscribeAsync_ValidatesMissingOrBlankInputAudio()
    {
        var engine = new SpeechAnalyzerAudioTranscriptionEngine(new FakeAppleWorkerClient());

        await Assert.ThrowsAsync<ArgumentException>(() =>
            engine.TranscribeAsync(new AudioTranscriptionRequest("  ", [new SpeechRegion(0, 0, 1.0)]), TestContext.Current.CancellationToken));

        await Assert.ThrowsAsync<FileNotFoundException>(() =>
            engine.TranscribeAsync(
                new AudioTranscriptionRequest(Path.Join(Path.GetTempPath(), Guid.NewGuid().ToString("N") + ".wav"), [new SpeechRegion(0, 0, 1.0)]),
                TestContext.Current.CancellationToken));
    }

    [Fact]
    public async Task TranscribeAsync_HonorsCancellationTokenAndWorkerCancelledFlag()
    {
        using var audio = new TempWavFile();
        var engine = new SpeechAnalyzerAudioTranscriptionEngine(new FakeAppleWorkerClient());
        using var cts = new CancellationTokenSource();
        cts.Cancel();

        await Assert.ThrowsAsync<OperationCanceledException>(() =>
            engine.TranscribeAsync(new AudioTranscriptionRequest(audio.Path, [new SpeechRegion(0, 0, 2.0)]), cts.Token));

        var cancelledWorker = new FakeAppleWorkerClient(
            transcribeHandler: (_, _, _, _) => Task.FromResult(CreateSuccessTranscribeResponse(
                finalSegments: [],
                volatileSegments: [],
                cancelled: true)));
        var engine2 = new SpeechAnalyzerAudioTranscriptionEngine(cancelledWorker);

        await Assert.ThrowsAsync<OperationCanceledException>(() =>
            engine2.TranscribeAsync(new AudioTranscriptionRequest(audio.Path, [new SpeechRegion(0, 0, 2.0)]), TestContext.Current.CancellationToken));
    }

    [Fact]
    public async Task AppleNativeModelArtifactContributor_ReportsHonestOsProvidedAssetReadinessWithoutSyntheticSha256()
    {
        var unavailableClient = new FakeAppleWorkerClient(isWorkerAvailable: false);
        var unavailableContributor = new AppleNativeModelArtifactContributor(unavailableClient, includeNextWaveCatalog: false);
        Assert.Empty(await unavailableContributor.GetArtifactsAsync(TestContext.Current.CancellationToken));

        var installedClient = new FakeAppleWorkerClient(
            isWorkerAvailable: true,
            probeHandler: (_, _) => Task.FromResult(CreateProbeResponse(available: true, installStatus: "installed", assetVersion: "3100.53002.200000")));
        var installedContributor = new AppleNativeModelArtifactContributor(installedClient, includeNextWaveCatalog: false);
        RuntimeModelArtifactDescriptor installed = Assert.Single(
            await installedContributor.GetArtifactsAsync(TestContext.Current.CancellationToken),
            static a => a.Stage == RuntimeStage.Asr);

        Assert.Equal(RuntimeBackendIds.AppleNative, installed.BackendId);
        Assert.Equal(RuntimeModelArtifactKind.OsProvidedAsset, installed.Kind);
        Assert.Equal("3100.53002.200000", installed.Version);
        Assert.Null(installed.Sha256);
        Assert.True(installed.IsReady);

        var notInstalledClient = new FakeAppleWorkerClient(
            isWorkerAvailable: true,
            probeHandler: (_, _) => Task.FromResult(CreateProbeResponse(available: true, installStatus: "supported", assetVersion: null)));
        var notInstalledContributor = new AppleNativeModelArtifactContributor(notInstalledClient, includeNextWaveCatalog: false);
        RuntimeModelArtifactDescriptor notInstalled = Assert.Single(
            await notInstalledContributor.GetArtifactsAsync(TestContext.Current.CancellationToken),
            static a => a.Stage == RuntimeStage.Asr);

        Assert.False(notInstalled.IsReady);
        Assert.Null(notInstalled.Sha256);
    }

    [Theory]
    [InlineData(null, "en_US")]
    [InlineData("", "en_US")]
    [InlineData("en", "en_US")]
    [InlineData("EN", "en_US")]
    [InlineData("en-us", "en_US")]
    [InlineData("EN_US", "en_US")]
    [InlineData("fr-CA", "fr_CA")]
    public void NormalizeLocale_NormalizesLanguageAndRegionCase(string? input, string expected)
    {
        Assert.Equal(expected, SpeechAnalyzerAudioTranscriptionEngine.NormalizeLocale(input));
    }

    [Theory]
    [InlineData(null)]
    [InlineData("")]
    [InlineData("   ")]
    public void TryNormalizeLocale_ReturnsNullForMissing(string? input)
    {
        Assert.Null(SpeechAnalyzerAudioTranscriptionEngine.TryNormalizeLocale(input));
    }

    [Fact]
    public void AppleNativeEngineFamilyPolicyContributor_DoesNotOverrideAutomaticStageRequirements()
    {
        IReadOnlyDictionary<RuntimeStage, StageRuntimeRequirements> reqs =
            AppleNativeEngineFamilyPolicyContributor.Instance.GetStageRequirements([ExecutionProviderKind.CoreMl, ExecutionProviderKind.Cpu]);
        Assert.Empty(reqs);
    }

    private static AppleWorkerResponse CreateProbeResponse(bool available, string installStatus, string? assetVersion) =>
        new(
            Id: "probe-1",
            ProtocolVersion: AppleWorkerConstants.ProtocolVersion,
            WorkerVersion: AppleWorkerConstants.DefaultWorkerVersion,
            BackendId: RuntimeBackendIds.AppleNative,
            Ok: true,
            Probe: new AppleProbePayload(
                Available: available,
                EngineFamily: AppleWorkerConstants.SpeechAnalyzerEngineFamily,
                OsVersion: "27.3.0",
                OsBuild: "26C62",
                ChipModel: "Apple M1",
                Reason: null,
                Asset: new AppleSpeechAssetMetadata(
                    BundleId: "com.apple.speech.asr.transcription.en",
                    AssetVersion: assetVersion,
                    AssetSizeBytes: 399_000_000,
                    InstallStatus: installStatus,
                    DownloadDurationMs: null,
                    ReservedLocaleCount: installStatus == "installed" ? 1 : 0,
                    MaxReservedLocales: 5,
                    SupportedLocales: ["en_US"],
                    InstalledLocales: installStatus == "installed" ? ["en_US"] : [],
                    CompatibleAudioFormats: ["pcm_16000hz_1ch"])),
            Memory: new AppleWorkerMemorySnapshot(
                ClientRssBytes: 13_860_864,
                ClientPhysicalFootprintBytes: 14_000_000,
                SystemUmaTotalBytes: 17_179_869_184,
                SystemUmaAvailableBytes: 8_000_000_000,
                SystemUmaWiredBytes: 2_000_000_000,
                SystemUmaActiveBytes: 4_000_000_000,
                MeasurementScope: "worker_process_and_system_uma_excluding_xpc",
                SamplingIntervalMs: 25,
                UnavailableTelemetry: [AppleWorkerConstants.XpcServiceName]),
            Acceleration: new AppleWorkerAccelerationEvidence(
                Requested: "automatic",
                Planned: "ane_and_bnns_asset_metadata",
                Verified: null,
                VerificationLevel: RuntimeExecutionVerificationLevels.AssetMetadataOnly,
                Detail: "Asset contains H13G ANE weights; runtime execution is unverified."));

    private static AppleWorkerResponse CreateSuccessTranscribeResponse(
        IReadOnlyList<AppleTranscriptSegmentPayload> finalSegments,
        IReadOnlyList<AppleTranscriptSegmentPayload> volatileSegments,
        bool cancelled = false) =>
        new(
            Id: "tr-1",
            ProtocolVersion: AppleWorkerConstants.ProtocolVersion,
            WorkerVersion: AppleWorkerConstants.DefaultWorkerVersion,
            BackendId: RuntimeBackendIds.AppleNative,
            Ok: true,
            Transcribe: new AppleTranscribePayload(
                Locale: "en_US",
                AudioDurationSeconds: 6.337,
                AudioSampleRateHz: 16000,
                AudioChannels: 1,
                PrepareToAnalyzeMs: 36.0,
                AnalyzeSequenceMs: 5.0,
                FinalizeMs: 125.0,
                TotalInferenceMs: 130.0,
                FinalSegments: finalSegments,
                VolatileSegments: volatileSegments,
                FullText: string.Join(" ", finalSegments.Select(static s => s.Text)),
                Cancelled: cancelled),
            Memory: new AppleWorkerMemorySnapshot(
                ClientRssBytes: 13_860_864,
                ClientPhysicalFootprintBytes: 14_000_000,
                SystemUmaTotalBytes: 17_179_869_184,
                SystemUmaAvailableBytes: 8_000_000_000,
                SystemUmaWiredBytes: 2_000_000_000,
                SystemUmaActiveBytes: 4_000_000_000,
                MeasurementScope: "worker_process_and_system_uma_excluding_xpc",
                SamplingIntervalMs: 25,
                UnavailableTelemetry: [AppleWorkerConstants.XpcServiceName]),
            Acceleration: new AppleWorkerAccelerationEvidence(
                Requested: "automatic",
                Planned: "ane_and_bnns_asset_metadata",
                Verified: null,
                VerificationLevel: RuntimeExecutionVerificationLevels.AssetMetadataOnly,
                Detail: "Asset contains H13G ANE weights; runtime execution is unverified."));

    private static AppleWorkerResponse CreateErrorResponse(string code, string message, bool retryable = false) =>
        new(
            Id: "err-1",
            ProtocolVersion: AppleWorkerConstants.ProtocolVersion,
            WorkerVersion: AppleWorkerConstants.DefaultWorkerVersion,
            BackendId: RuntimeBackendIds.AppleNative,
            Ok: false,
            Error: new AppleWorkerError(code, message, retryable),
            Memory: new AppleWorkerMemorySnapshot(
                ClientRssBytes: null,
                ClientPhysicalFootprintBytes: null,
                SystemUmaTotalBytes: null,
                SystemUmaAvailableBytes: null,
                SystemUmaWiredBytes: null,
                SystemUmaActiveBytes: null,
                MeasurementScope: "unavailable",
                SamplingIntervalMs: null,
                UnavailableTelemetry: [AppleWorkerConstants.XpcServiceName]),
            Acceleration: new AppleWorkerAccelerationEvidence(
                Requested: "automatic",
                Planned: null,
                Verified: null,
                VerificationLevel: RuntimeExecutionVerificationLevels.Unverified,
                Detail: message));

    private sealed class FakeAppleWorkerClient(
        bool isWorkerAvailable = true,
        Func<string?, CancellationToken, Task<AppleWorkerResponse>>? probeHandler = null,
        Func<string, CancellationToken, Task<AppleWorkerResponse>>? acquireHandler = null,
        Func<string, string, bool, CancellationToken, Task<AppleWorkerResponse>>? transcribeHandler = null)
        : IAppleWorkerClient
    {
        public bool IsWorkerAvailable => isWorkerAvailable;

        public Task<AppleWorkerResponse> ProbeAsync(
            string? locale = null,
            string? requestedAcceleration = null,
            CancellationToken cancellationToken = default) =>
            probeHandler is not null
                ? probeHandler(locale, cancellationToken)
                : Task.FromResult(CreateProbeResponse(available: true, installStatus: "installed", assetVersion: "3100.53002.200000"));

        public Task<AppleWorkerResponse> AcquireAsync(
            string locale,
            int? timeoutSeconds = null,
            double? maxCacheGb = null,
            CancellationToken cancellationToken = default) =>
            acquireHandler is not null
                ? acquireHandler(locale, cancellationToken)
                : Task.FromResult(CreateProbeResponse(available: true, installStatus: "installed", assetVersion: "3100.53002.200000"));

        public Task<AppleWorkerResponse> TranscribeAsync(
            string audioPath,
            string locale,
            string? requestedAcceleration = null,
            bool includeVolatileResults = true,
            bool failOnEmptyFinal = true,
            int? timeoutSeconds = null,
            CancellationToken cancellationToken = default) =>
            transcribeHandler is not null
                ? transcribeHandler(audioPath, locale, failOnEmptyFinal, cancellationToken)
                : Task.FromResult(CreateSuccessTranscribeResponse([], []));
    }

    private sealed class TempWavFile : IDisposable
    {
        public string Path { get; } = System.IO.Path.Join(
            System.IO.Path.GetTempPath(),
            $"trackdub-apple-test-{Guid.NewGuid():N}.wav");

        public TempWavFile() => File.WriteAllBytes(Path, [0x52, 0x49, 0x46, 0x46]);

        public void Dispose()
        {
            try
            {
                if (File.Exists(Path))
                {
                    File.Delete(Path);
                }
            }
            catch (IOException)
            {
                // Best-effort cleanup.
            }
            catch (UnauthorizedAccessException)
            {
                // Best-effort cleanup.
            }
        }
    }
}
