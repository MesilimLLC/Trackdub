using Trackdub.Contracts.Pipeline;
using Trackdub.Domain;
using Trackdub.Inference.Apple;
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
        var planner = new AppleNativeRuntimePlanner(new ManifestPlannerStub(), new FakeAppleWorkerClient(
            probeHandler: (locale, _) =>
            {
                Assert.Equal("es_ES", locale);
                return Task.FromResult(CreateProbeResponse(available: true, installStatus: installStatus, assetVersion: null));
            }));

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
    public async Task ExplicitFluidAudio_IdentifiesLicenseBlockAndLeavesAutomaticSelectionToManifestPlanner()
    {
        var fallback = new ManifestPlannerStub();
        var planner = new AppleNativeRuntimePlanner(fallback, new FakeAppleWorkerClient(isWorkerAvailable: false));

        StageRuntimePlan blocked = await planner.PlanAsync(
            new StageRuntimePlanningRequest(RuntimeStage.Diarization, AppleWorkerConstants.FluidAudioModelRepo),
            TestContext.Current.CancellationToken);
        Assert.Equal(AppleWorkerConstants.FluidAudioModelId, blocked.ModelId);
        Assert.Equal(RuntimePlanFallbackCode.CommercialSafeExcluded, blocked.Fallback?.Code);
        Assert.Null(fallback.LastRequest);

        var automatic = new StageRuntimePlanningRequest(RuntimeStage.Diarization);
        await planner.PlanAsync(automatic, TestContext.Current.CancellationToken);
        Assert.Same(automatic, fallback.LastRequest);
    }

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
            new AudioTranscriptionRequest(audio.Path, [new SpeechRegion(0, 0, 6.3)], SourceLanguage: "en"),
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
        var unavailableContributor = new AppleNativeModelArtifactContributor(unavailableClient);
        Assert.Empty(await unavailableContributor.GetArtifactsAsync(TestContext.Current.CancellationToken));

        var installedClient = new FakeAppleWorkerClient(
            isWorkerAvailable: true,
            probeHandler: (_, _) => Task.FromResult(CreateProbeResponse(available: true, installStatus: "installed", assetVersion: "3100.53002.200000")));
        var installedContributor = new AppleNativeModelArtifactContributor(installedClient);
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
        var notInstalledContributor = new AppleNativeModelArtifactContributor(notInstalledClient);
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
