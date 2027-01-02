using Trackdub.Contracts.Pipeline;
using Trackdub.Domain;
using Trackdub.Inference.Runtime.Planning;
using Trackdub.TestDoubles;
using Xunit;

namespace Trackdub.Inference.Apple.Tests;

public sealed class AppleNativeNextWaveEnginesTests
{
    [Theory]
    [InlineData(null, false, "openai_whisper-large-v3-v20240930_turbo_632MB")]
    [InlineData("", false, "openai_whisper-large-v3-v20240930_turbo_632MB")]
    [InlineData("default", false, "openai_whisper-large-v3-v20240930_turbo_632MB")]
    [InlineData("large-v3-turbo", false, "openai_whisper-large-v3-v20240930_turbo_632MB")]
    [InlineData("openai_whisper-large-v3_turbo", false, "openai_whisper-large-v3-v20240930_turbo_632MB")]
    [InlineData("openai_whisper-large-v3_turbo", true, "openai_whisper-large-v3_turbo")]
    [InlineData("turbo-954mb", false, "openai_whisper-large-v3_turbo_954MB")]
    [InlineData("small", false, "openai_whisper-small")]
    [InlineData("base", false, "openai_whisper-base")]
    public void ResolveWhisperKitVariant_DefaultsToQuantized632MbAneBundleUnlessExplicitlyOverridden(
        string? requested,
        bool allowUnquantized,
        string expected)
    {
        string resolved = AppleNativeNextWaveModelSpecs.ResolveWhisperKitVariant(requested, allowUnquantized);
        Assert.Equal(expected, resolved);
    }

    [Fact]
    public async Task FluidAudioParakeetTranscriptionEngine_TranscribesAndPreservesCompilePlanOnlyEvidence()
    {
        string tempWav = CreateTempDummyWavFile();
        try
        {
            var fakeClient = new FakeNextWaveWorkerClient
            {
                TranscribeResponse = CreateTranscribeSuccess(
                    "The train leaves at noon. Please bring the blue bag. We will meet near the station.",
                    plannedAccel: "ane+cpu",
                    includeAnedGap: true,
                    modelFolderBytes: 615_000_000UL),
            };
            var engine = new FluidAudioParakeetTranscriptionEngine(fakeClient);
            IReadOnlyList<RecognizedTranscriptSegment> segments = await engine.TranscribeAsync(
                new AudioTranscriptionRequest(tempWav, [new SpeechRegion(0, 0.0, 6.34)], SourceLanguage: "en-US"),
                TestContext.Current.CancellationToken);

            Assert.Single(segments);
            Assert.Equal("The train leaves at noon. Please bring the blue bag. We will meet near the station.", segments[0].Text);
            Assert.Equal(AppleWorkerConstants.FluidAudioParakeetEngineFamily, fakeClient.LastEngineFamily);
            Assert.NotNull(engine.LastExecutionSummary);
            Assert.Equal(RuntimeExecutionVerificationLevels.CompilePlanOnly, engine.LastExecutionSummary!.ExecutionVerificationLevel);
            Assert.Null(engine.LastExecutionSummary.VerifiedAcceleration);
            Assert.Equal(RuntimeAccelerationKind.Ane, engine.LastExecutionSummary.PlannedAcceleration);
            Assert.True(engine.LastWorkerResponse!.HasAnedMemoryGap);
            Assert.Equal(615_000_000UL, engine.LastMemorySnapshot?.ModelFolderBytes);
        }
        finally
        {
            File.Delete(tempWav);
        }
    }

    [Fact]
    public void WhisperKitTranscriptionEngine_StripsSpecialTokensFromSegmentText()
    {
        Assert.Equal(
            "The train leaves at noon.",
            WhisperKitTranscriptionEngine.StripSpecialTokens(
                "<|startoftranscript|><|en|><|transcribe|><|0.00|> The train leaves at noon.<|1.56|>"));
    }

    [Fact]
    public async Task WhisperKitTranscriptionEngine_OmitsDefaultEnglishWhenSourceLanguageMissing()
    {
        string tempWav = CreateTempDummyWavFile();
        try
        {
            var fakeClient = new FakeNextWaveWorkerClient
            {
                TranscribeResponse = new AppleWorkerResponse(
                    Id: "wk-1",
                    ProtocolVersion: AppleWorkerConstants.ProtocolVersion,
                    WorkerVersion: AppleWorkerConstants.DefaultWorkerVersion,
                    BackendId: RuntimeBackendIds.AppleNative,
                    Ok: true,
                    Transcribe: new AppleTranscribePayload(
                        Locale: "es",
                        AudioDurationSeconds: 1.0,
                        AudioSampleRateHz: 16_000,
                        AudioChannels: 1,
                        PrepareToAnalyzeMs: 1.0,
                        AnalyzeSequenceMs: 10.0,
                        FinalizeMs: 0.0,
                        TotalInferenceMs: 11.0,
                        FinalSegments:
                        [
                            new AppleTranscriptSegmentPayload(0.0, 1.0, "hola", true, 1),
                        ],
                        VolatileSegments: [],
                        FullText: "hola",
                        Cancelled: false)),
            };
            var engine = new WhisperKitTranscriptionEngine(fakeClient);
            IReadOnlyList<RecognizedTranscriptSegment> segments = await engine.TranscribeAsync(
                new AudioTranscriptionRequest(tempWav, [new SpeechRegion(0, 0.0, 1.0)]),
                TestContext.Current.CancellationToken);

            RecognizedTranscriptSegment segment = Assert.Single(segments);
            Assert.Equal("es", segment.DetectedLanguage);
            Assert.Null(fakeClient.LastTranscribeLocale);
            Assert.Null(fakeClient.LastTranscribeSourceLanguage);
        }
        finally
        {
            File.Delete(tempWav);
        }
    }

    [Fact]
    public async Task WhisperKitTranscriptionEngine_ForwardsExplicitSourceLanguage()
    {
        string tempWav = CreateTempDummyWavFile();
        try
        {
            var fakeClient = new FakeNextWaveWorkerClient
            {
                TranscribeResponse = new AppleWorkerResponse(
                    Id: "wk-2",
                    ProtocolVersion: AppleWorkerConstants.ProtocolVersion,
                    WorkerVersion: AppleWorkerConstants.DefaultWorkerVersion,
                    BackendId: RuntimeBackendIds.AppleNative,
                    Ok: true,
                    Transcribe: new AppleTranscribePayload(
                        Locale: "es_ES",
                        AudioDurationSeconds: 1.0,
                        AudioSampleRateHz: 16_000,
                        AudioChannels: 1,
                        PrepareToAnalyzeMs: 1.0,
                        AnalyzeSequenceMs: 10.0,
                        FinalizeMs: 0.0,
                        TotalInferenceMs: 11.0,
                        FinalSegments:
                        [
                            new AppleTranscriptSegmentPayload(0.0, 1.0, "hola", true, 1),
                        ],
                        VolatileSegments: [],
                        FullText: "hola",
                        Cancelled: false)),
            };
            var engine = new WhisperKitTranscriptionEngine(fakeClient);
            _ = await engine.TranscribeAsync(
                new AudioTranscriptionRequest(tempWav, [new SpeechRegion(0, 0.0, 1.0)], SourceLanguage: "es"),
                TestContext.Current.CancellationToken);

            Assert.Equal("es_ES", fakeClient.LastTranscribeSourceLanguage);
            Assert.Null(fakeClient.LastTranscribeLocale);
        }
        finally
        {
            File.Delete(tempWav);
        }
    }

    [Fact]
    public async Task WhisperKitTranscriptionEngine_PropagatesMissingModelsWithoutFakingReadiness()
    {
        string tempWav = CreateTempDummyWavFile();
        try
        {
            var fakeClient = new FakeNextWaveWorkerClient
            {
                TranscribeResponse = CreateWorkerFailure("missing_models", "WhisperKit variant not installed. Run acquire first."),
            };
            var engine = new WhisperKitTranscriptionEngine(fakeClient);
            AppleWorkerException ex = await Assert.ThrowsAsync<AppleWorkerException>(() =>
                engine.TranscribeAsync(
                    new AudioTranscriptionRequest(tempWav, [new SpeechRegion(0, 0.0, 6.34)]),
                    TestContext.Current.CancellationToken));

            Assert.Equal("missing_models", ex.ErrorCode);
            Assert.Equal(AppleWorkerConstants.WhisperKitDefaultQuantizedTurboVariant, fakeClient.LastModelVariant);
        }
        finally
        {
            File.Delete(tempWav);
        }
    }

    [Fact]
    public async Task FluidAudioKokoroTtsEngine_SynthesizesValidWavAndReportsExecutionSummary()
    {
        var fakeClient = new FakeNextWaveWorkerClient
        {
            WriteValidWavOnSynthesize = true,
            SynthesizeModelId = AppleWorkerConstants.FluidAudioKokoroModelRepo,
            SynthesizeVoiceId = "af_heart",
        };
        var engine = new FluidAudioKokoroTtsEngine(fakeClient);
        var voice = new VoiceCatalogEntry(
            VoiceId: "af_heart",
            LanguageCode: "en-US",
            Gender: "female",
            DisplayName: "Heart");

        (TtsSynthesisResult result, StageRuntimeExecutionSummary? summary) = await engine.SynthesizeWithSummaryAsync(
            new TtsSynthesisRequest("The train leaves at noon.", "en-US", voice),
            TestContext.Current.CancellationToken);

        Assert.True(result.WavBytes.Length > 44);
        Assert.Equal(24000, result.SampleRate);
        Assert.Equal(24000, result.DurationSamples);
        Assert.Equal("af_heart", result.VoiceId);
        Assert.Equal(RuntimeBackendIds.AppleNative, result.Provider);
        Assert.NotNull(summary);
        Assert.Equal(AppleWorkerConstants.FluidAudioKokoroModelId, summary!.ModelId);
    }

    [Fact]
    public async Task MlxQwen3TranslationEngine_TranslatesDeterministicallyAndRecordsMetalTelemetry()
    {
        var fakeClient = new FakeNextWaveWorkerClient
        {
            TranslateResponse = new AppleWorkerResponse(
                Id: "mt-1",
                ProtocolVersion: AppleWorkerConstants.ProtocolVersion,
                WorkerVersion: AppleWorkerConstants.DefaultWorkerVersion,
                BackendId: RuntimeBackendIds.AppleNative,
                Ok: true,
                Memory: new AppleWorkerMemorySnapshot(
                    ClientRssBytes: 2_600_000_000UL,
                    ClientPhysicalFootprintBytes: 2_500_000_000UL,
                    SystemUmaTotalBytes: 17_179_869_184UL,
                    SystemUmaAvailableBytes: 8_000_000_000UL,
                    SystemUmaWiredBytes: 3_000_000_000UL,
                    SystemUmaActiveBytes: 5_000_000_000UL,
                    MeasurementScope: "worker_process_metal_and_system_uma",
                    SamplingIntervalMs: null,
                    UnavailableTelemetry: [],
                    ModelFolderBytes: 2_278_000_000UL,
                    MlxPeakMemoryBytes: 2_503_523_724UL,
                    MetalAllocatedBytes: 2_350_000_000UL),
                Acceleration: new AppleWorkerAccelerationEvidence(
                    Requested: "gpu",
                    Planned: "gpu",
                    Verified: "gpu",
                    VerificationLevel: RuntimeExecutionVerificationLevels.SelectedProviderOnly,
                    Detail: "Executed on Metal GPU (Apple M1); MLX buffer cache cleared post-request."),
                Translate: new AppleTranslatePayload(
                    ModelId: AppleWorkerConstants.MlxQwen3TranslationModelRepo,
                    SourceLanguage: "en",
                    TargetLanguage: "es",
                    ModelLoadMs: 16470.0,
                    TotalInferenceMs: 1610.3,
                    Segments:
                    [
                        new AppleTranslatedSegmentOutputPayload(
                            0,
                            0.0,
                            6.34,
                            "El tren sale a mediodía. Por favor, traiga la bolsa azul. Nos veremos cerca de la estación."),
                    ],
                    MetalCacheCleared: true,
                    Cancelled: false)),
        };

        var engine = new MlxQwen3TranslationEngine(fakeClient);
        IReadOnlyList<TranslatedTextSegment> translated = await engine.TranslateAsync(
            new TranslationRequest(
                SourceLanguage: "en",
                TargetLanguage: "es",
                Segments: [new TranslationInputSegment(0, 0.0, 6.34, "The train leaves at noon. Please bring the blue bag. We will meet near the station.")]),
            TestContext.Current.CancellationToken);

        Assert.Single(translated);
        Assert.Equal("El tren sale a mediodía. Por favor, traiga la bolsa azul. Nos veremos cerca de la estación.", translated[0].Text);
        Assert.True(engine.LastWorkerResponse!.Translate!.MetalCacheCleared);
        Assert.Equal(2_503_523_724UL, engine.LastMemorySnapshot?.MlxPeakMemoryBytes);
        Assert.Equal(RuntimeAccelerationKind.Gpu, engine.LastExecutionSummary?.PlannedAcceleration);
    }

    [Fact]
    public async Task MlxQwen3TtsEngine_SynthesizesAndValidatesMissingReferenceClip()
    {
        var fakeClient = new FakeNextWaveWorkerClient
        {
            WriteValidWavOnSynthesize = true,
            SynthesizeModelId = AppleWorkerConstants.MlxQwen3TtsModelRepo,
            SynthesizeVoiceId = "aiden",
            MetalCacheCleared = true,
        };
        var consent = new FakeConsentService();
        consent.GrantVoiceCloningConsent();
        var engine = new MlxQwen3TtsEngine(fakeClient, consent);
        var voice = new VoiceCatalogEntry(
            VoiceId: "aiden",
            LanguageCode: "es-ES",
            Gender: "male",
            DisplayName: "Aiden");

        TtsSynthesisResult okResult = await engine.SynthesizeAsync(
            new TtsSynthesisRequest("El tren sale a mediodía.", "es", voice),
            TestContext.Current.CancellationToken);

        Assert.True(okResult.WavBytes.Length > 44);
        Assert.Equal("aiden", okResult.VoiceId);
        Assert.True(engine.LastWorkerResponse!.Synthesize!.MetalCacheCleared);

        // Consent granted and transcript supplied, so the request reaches the clip-existence check.
        await Assert.ThrowsAsync<FileNotFoundException>(() =>
            engine.SynthesizeAsync(
                new TtsSynthesisRequest(
                    "El tren sale a mediodía.",
                    "es",
                    voice,
                    VoiceCloneReference: new VoiceCloneReference(
                        Guid.NewGuid(),
                        Guid.NewGuid(),
                        Path.Join(Path.GetTempPath(), $"missing-ref-{Guid.NewGuid():N}.wav"),
                        5.0,
                        4.5,
                        ReferenceTranscript: "El tren sale a mediodía.")),
                TestContext.Current.CancellationToken));
    }

    [Fact]
    public async Task MlxQwen3TtsEngine_CloneRequestWithoutConsent_ThrowsBeforeTouchingWorker()
    {
        var fakeClient = new FakeNextWaveWorkerClient { WriteValidWavOnSynthesize = true };
        var consent = new FakeConsentService();
        var engine = new MlxQwen3TtsEngine(fakeClient, consent);
        var voice = new VoiceCatalogEntry(VoiceId: "aiden", LanguageCode: "es-ES", Gender: "male", DisplayName: "Aiden");

        await Assert.ThrowsAsync<ConsentRequiredException>(() =>
            engine.SynthesizeAsync(
                new TtsSynthesisRequest(
                    "El tren sale a mediodía.",
                    "es",
                    voice,
                    VoiceCloneReference: new VoiceCloneReference(
                        Guid.NewGuid(),
                        Guid.NewGuid(),
                        Path.Join(Path.GetTempPath(), $"ref-{Guid.NewGuid():N}.wav"),
                        5.0,
                        4.5,
                        ReferenceTranscript: "El tren sale a mediodía.")),
                TestContext.Current.CancellationToken));

        Assert.Equal(0, fakeClient.SynthesizeCallCount);
    }

    [Fact]
    public async Task MlxQwen3TtsEngine_CloneRequestWithoutConsentService_FailsClosed()
    {
        var fakeClient = new FakeNextWaveWorkerClient { WriteValidWavOnSynthesize = true };
        var engine = new MlxQwen3TtsEngine(fakeClient);
        var voice = new VoiceCatalogEntry(VoiceId: "aiden", LanguageCode: "es-ES", Gender: "male", DisplayName: "Aiden");

        await Assert.ThrowsAsync<ConsentRequiredException>(() =>
            engine.SynthesizeAsync(
                new TtsSynthesisRequest(
                    "El tren sale a mediodía.",
                    "es",
                    voice,
                    VoiceCloneReference: new VoiceCloneReference(
                        Guid.NewGuid(),
                        Guid.NewGuid(),
                        Path.Join(Path.GetTempPath(), $"ref-{Guid.NewGuid():N}.wav"),
                        5.0,
                        4.5,
                        ReferenceTranscript: "El tren sale a mediodía.")),
                TestContext.Current.CancellationToken));

        Assert.Equal(0, fakeClient.SynthesizeCallCount);
    }

    [Fact]
    public async Task MlxQwen3TtsEngine_CloneRequestWithoutTranscript_ThrowsBeforeTouchingWorker()
    {
        var fakeClient = new FakeNextWaveWorkerClient { WriteValidWavOnSynthesize = true };
        var consent = new FakeConsentService();
        consent.GrantVoiceCloningConsent();
        var engine = new MlxQwen3TtsEngine(fakeClient, consent);
        var voice = new VoiceCatalogEntry(VoiceId: "aiden", LanguageCode: "es-ES", Gender: "male", DisplayName: "Aiden");

        await Assert.ThrowsAsync<TtsReferenceTextRequiredException>(() =>
            engine.SynthesizeAsync(
                new TtsSynthesisRequest(
                    "El tren sale a mediodía.",
                    "es",
                    voice,
                    VoiceCloneReference: new VoiceCloneReference(
                        Guid.NewGuid(),
                        Guid.NewGuid(),
                        Path.Join(Path.GetTempPath(), $"ref-{Guid.NewGuid():N}.wav"),
                        5.0,
                        4.5)),
                TestContext.Current.CancellationToken));

        Assert.Equal(0, fakeClient.SynthesizeCallCount);
    }

    [Fact]
    public async Task MlxQwen3TtsEngine_NonUnitSpeed_ThrowsNotSupportedBeforeTouchingWorker()
    {
        var fakeClient = new FakeNextWaveWorkerClient { WriteValidWavOnSynthesize = true };
        var engine = new MlxQwen3TtsEngine(fakeClient);
        var voice = new VoiceCatalogEntry(VoiceId: "aiden", LanguageCode: "es-ES", Gender: "male", DisplayName: "Aiden");

        NotSupportedException ex = await Assert.ThrowsAsync<NotSupportedException>(() =>
            engine.SynthesizeAsync(
                new TtsSynthesisRequest("El tren sale a mediodía.", "es", voice, Speed: 1.5f),
                TestContext.Current.CancellationToken));

        Assert.Contains("speed", ex.Message, StringComparison.OrdinalIgnoreCase);
        Assert.Equal(0, fakeClient.SynthesizeCallCount);
    }

    [Fact]
    public async Task MlxQwen3TtsEngine_SynthesizeWithSummaryAsync_ReturnsPerCallSummaryUnderConcurrency()
    {
        var fakeClient = new FakeNextWaveWorkerClient
        {
            WriteValidWavOnSynthesize = true,
            SynthesizeModelId = AppleWorkerConstants.MlxQwen3TtsModelRepo,
            YieldOnSynthesize = true,
            SynthesizeDetailForCall = i => $"call-{i}",
        };
        var engine = new MlxQwen3TtsEngine(fakeClient);
        var voice = new VoiceCatalogEntry(VoiceId: "aiden", LanguageCode: "es-ES", Gender: "male", DisplayName: "Aiden");

        var tasks = Enumerable.Range(0, 8)
            .Select(_ => engine.SynthesizeWithSummaryAsync(
                new TtsSynthesisRequest("El tren sale a mediodía.", "es", voice),
                TestContext.Current.CancellationToken))
            .ToArray();
        var results = await Task.WhenAll(tasks);

        // Every call must return the summary built from its own response: the multiset of
        // returned details must equal the multiset issued by the worker, with no crosses
        // (reading the shared LastExecutionSummary after the await could duplicate one
        // call's summary into another call's tuple and drop another's).
        string[] returned = results.Select(r => r.Summary!.BootstrapDetail!).OrderBy(d => d, StringComparer.Ordinal).ToArray();
        string[] expected = Enumerable.Range(1, 8).Select(i => $"call-{i}").OrderBy(d => d, StringComparer.Ordinal).ToArray();
        Assert.Equal(expected, returned);
        Assert.All(results, r => Assert.True(r.Result.WavBytes.Length > 44));
    }

    [Fact]
    public async Task AppleNativeModelArtifactContributor_WhenIncludeNextWaveCatalogEnabled_ReportsHonestReadinessAndPinnedSha256()
    {
        var fakeClient = new FakeNextWaveWorkerClient { Installed = true };
        var contributor = new AppleNativeModelArtifactContributor(fakeClient, includeNextWaveCatalog: true);

        IReadOnlyList<RuntimeModelArtifactDescriptor> descriptors = await contributor.GetArtifactsAsync(TestContext.Current.CancellationToken);
        Assert.Equal(7, descriptors.Count);

        RuntimeModelArtifactDescriptor mlxMt = Assert.Single(descriptors, d => d.EngineFamily == AppleWorkerConstants.MlxQwen3TranslationEngineFamily);
        Assert.True(mlxMt.IsReady);
        Assert.Equal(AppleWorkerConstants.MlxQwen3TranslationWeightsSha256, mlxMt.Sha256);

        RuntimeModelArtifactDescriptor mlxTts = Assert.Single(descriptors, d => d.EngineFamily == AppleWorkerConstants.MlxQwen3TtsEngineFamily);
        Assert.True(mlxTts.IsReady);
        Assert.Equal(AppleWorkerConstants.MlxQwen3TtsWeightsSha256, mlxTts.Sha256);

        var notInstalledContributor = new AppleNativeModelArtifactContributor(new FakeNextWaveWorkerClient { Installed = false }, includeNextWaveCatalog: true);
        IReadOnlyList<RuntimeModelArtifactDescriptor> notReady = await notInstalledContributor.GetArtifactsAsync(TestContext.Current.CancellationToken);
        Assert.All(notReady, d =>
        {
            Assert.False(d.IsReady);
            Assert.Null(d.Sha256);
        });
    }

    private static string CreateTempDummyWavFile()
    {
        string path = Path.Join(Path.GetTempPath(), $"trackdub-test-{Guid.NewGuid():N}.wav");
        File.WriteAllBytes(path, CreateMinimalPcmWavBytes(16000, 1600));
        return path;
    }

    internal static byte[] CreateMinimalPcmWavBytes(int sampleRate, int sampleCount)
    {
        int dataBytes = sampleCount * 2;
        using var ms = new MemoryStream(44 + dataBytes);
        using var bw = new BinaryWriter(ms);
        bw.Write("RIFF"u8);
        bw.Write(36 + dataBytes);
        bw.Write("WAVE"u8);
        bw.Write("fmt "u8);
        bw.Write(16);
        bw.Write((short)1);
        bw.Write((short)1);
        bw.Write(sampleRate);
        bw.Write(sampleRate * 2);
        bw.Write((short)2);
        bw.Write((short)16);
        bw.Write("data"u8);
        bw.Write(dataBytes);
        for (int i = 0; i < sampleCount; i++)
        {
            bw.Write((short)1000);
        }

        return ms.ToArray();
    }

    private static AppleWorkerResponse CreateTranscribeSuccess(
        string text,
        string plannedAccel,
        bool includeAnedGap,
        ulong modelFolderBytes) =>
        new(
            Id: "asr-1",
            ProtocolVersion: AppleWorkerConstants.ProtocolVersion,
            WorkerVersion: AppleWorkerConstants.DefaultWorkerVersion,
            BackendId: RuntimeBackendIds.AppleNative,
            Ok: true,
            Transcribe: new AppleTranscribePayload(
                Locale: "en_US",
                AudioDurationSeconds: 6.34,
                AudioSampleRateHz: 16000,
                AudioChannels: 1,
                PrepareToAnalyzeMs: 0.0,
                AnalyzeSequenceMs: 83.2,
                FinalizeMs: 0.0,
                TotalInferenceMs: 83.2,
                FinalSegments: [new AppleTranscriptSegmentPayload(0.0, 6.34, text, true, 1)],
                VolatileSegments: [],
                FullText: text,
                Cancelled: false),
            Memory: new AppleWorkerMemorySnapshot(
                ClientRssBytes: 79_000_000UL,
                ClientPhysicalFootprintBytes: 38_000_000UL,
                SystemUmaTotalBytes: 17_179_869_184UL,
                SystemUmaAvailableBytes: 10_000_000_000UL,
                SystemUmaWiredBytes: 2_500_000_000UL,
                SystemUmaActiveBytes: 4_000_000_000UL,
                MeasurementScope: "worker_process_and_system_uma_excluding_aned",
                SamplingIntervalMs: null,
                UnavailableTelemetry: includeAnedGap ? [AppleWorkerConstants.AnedServiceName] : [],
                ModelFolderBytes: modelFolderBytes),
            Acceleration: new AppleWorkerAccelerationEvidence(
                Requested: "automatic",
                Planned: plannedAccel,
                Verified: null,
                VerificationLevel: RuntimeExecutionVerificationLevels.CompilePlanOnly,
                Detail: "MLComputePlan reported supported devices (ane+cpu); runtime dispatch unverified."));

    private static AppleWorkerResponse CreateWorkerFailure(string code, string message) =>
        new(
            Id: "err-1",
            ProtocolVersion: AppleWorkerConstants.ProtocolVersion,
            WorkerVersion: AppleWorkerConstants.DefaultWorkerVersion,
            BackendId: RuntimeBackendIds.AppleNative,
            Ok: false,
            Error: new AppleWorkerError(code, message));

    private sealed class FakeNextWaveWorkerClient : IAppleWorkerClient
    {
        public bool IsWorkerAvailable => true;

        public bool Installed { get; init; } = true;

        public AppleWorkerResponse? TranscribeResponse { get; init; }

        public AppleWorkerResponse? TranslateResponse { get; init; }

        public bool WriteValidWavOnSynthesize { get; init; }

        public string SynthesizeModelId { get; init; } = AppleWorkerConstants.FluidAudioKokoroModelRepo;

        public string SynthesizeVoiceId { get; init; } = "af_heart";

        public bool MetalCacheCleared { get; init; }

        public bool YieldOnSynthesize { get; init; }

        public Func<int, string>? SynthesizeDetailForCall { get; init; }

        public string? LastEngineFamily { get; private set; }

        public string? LastModelVariant { get; private set; }

        public int SynthesizeCallCount { get; private set; }

        public Task<AppleWorkerResponse> ProbeAsync(
            string? locale = null,
            string? requestedAcceleration = null,
            CancellationToken cancellationToken = default) =>
            Task.FromResult(new AppleWorkerResponse(
                Id: "probe-sa",
                ProtocolVersion: AppleWorkerConstants.ProtocolVersion,
                WorkerVersion: AppleWorkerConstants.DefaultWorkerVersion,
                BackendId: RuntimeBackendIds.AppleNative,
                Ok: true,
                Probe: new AppleProbePayload(
                    Available: true,
                    EngineFamily: AppleWorkerConstants.SpeechAnalyzerEngineFamily,
                    OsVersion: "27.3.0",
                    OsBuild: "26C62",
                    ChipModel: "Apple M1",
                    Reason: null,
                    Asset: new AppleSpeechAssetMetadata(
                        BundleId: "com.apple.speech",
                        AssetVersion: "1.0",
                        AssetSizeBytes: null,
                        InstallStatus: Installed ? "installed" : "not_installed",
                        DownloadDurationMs: null,
                        ReservedLocaleCount: 1,
                        MaxReservedLocales: 5,
                        SupportedLocales: ["en_US"],
                        InstalledLocales: Installed ? ["en_US"] : [],
                        CompatibleAudioFormats: null))));

        public Task<AppleWorkerResponse> ProbeEngineAsync(
            string engineFamily,
            string? locale = null,
            string? modelDirectory = null,
            string? requestedAcceleration = null,
            CancellationToken cancellationToken = default) =>
            ProbeEngineVariantAsync(engineFamily, null, locale, modelDirectory, requestedAcceleration, false, cancellationToken);

        public Task<AppleWorkerResponse> ProbeEngineVariantAsync(
            string engineFamily,
            string? modelVariant = null,
            string? locale = null,
            string? modelDirectory = null,
            string? requestedAcceleration = null,
            bool allowUnquantizedTurbo = false,
            CancellationToken cancellationToken = default)
        {
            LastEngineFamily = engineFamily;
            LastModelVariant = modelVariant;
            return Task.FromResult(new AppleWorkerResponse(
                Id: "probe-nw",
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
                        ModelRevision: modelVariant ?? "v3",
                        PackageRevision: "1.0",
                        ModelsDirectory: modelDirectory,
                        InstallStatus: Installed ? "installed" : "not_installed",
                        DownloadDurationMs: null,
                        CompilationDurationMs: null,
                        CacheHit: Installed,
                        ExcludedModels: [],
                        Bundles: []))));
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

        public string? LastTranscribeLocale { get; private set; }

        public string? LastTranscribeSourceLanguage { get; private set; }

        public Task<AppleWorkerResponse> TranscribeEngineAsync(
            string engineFamily,
            string audioPath,
            string? locale = null,
            string? sourceLanguage = null,
            string? modelVariant = null,
            string? modelDirectory = null,
            string? requestedAcceleration = null,
            bool allowUnquantizedTurbo = false,
            bool failOnEmptyFinal = true,
            int? timeoutSeconds = null,
            CancellationToken cancellationToken = default)
        {
            LastEngineFamily = engineFamily;
            LastModelVariant = modelVariant;
            LastTranscribeLocale = locale;
            LastTranscribeSourceLanguage = sourceLanguage;
            return Task.FromResult(TranscribeResponse ?? CreateWorkerFailure("unconfigured", "Unconfigured"));
        }

        public Task<AppleWorkerResponse> TranslateAsync(
            string engineFamily,
            string sourceLanguage,
            string targetLanguage,
            IReadOnlyList<AppleTranslationSegmentInputPayload> segments,
            string? modelDirectory = null,
            string? requestedAcceleration = null,
            int? timeoutSeconds = null,
            CancellationToken cancellationToken = default)
        {
            LastEngineFamily = engineFamily;
            return Task.FromResult(TranslateResponse ?? CreateWorkerFailure("unconfigured", "Unconfigured"));
        }

        public async Task<AppleWorkerResponse> SynthesizeAsync(
            string engineFamily,
            string text,
            string outputAudioPath,
            string? targetLanguage = null,
            string? voiceId = null,
            float speed = 1.0f,
            string? referenceAudioPath = null,
            string? referenceText = null,
            string? modelDirectory = null,
            string? requestedAcceleration = null,
            int? timeoutSeconds = null,
            CancellationToken cancellationToken = default)
        {
            LastEngineFamily = engineFamily;
            SynthesizeCallCount++;
            int callIndex = SynthesizeCallCount;
            if (YieldOnSynthesize)
            {
                await Task.Yield();
            }

            if (!WriteValidWavOnSynthesize)
            {
                return CreateWorkerFailure("synthesize_failed", "Simulated failure");
            }

            byte[] wav = CreateMinimalPcmWavBytes(24000, 24000);
            File.WriteAllBytes(outputAudioPath, wav);
            return new AppleWorkerResponse(
                Id: "tts-1",
                ProtocolVersion: AppleWorkerConstants.ProtocolVersion,
                WorkerVersion: AppleWorkerConstants.DefaultWorkerVersion,
                BackendId: RuntimeBackendIds.AppleNative,
                Ok: true,
                Acceleration: new AppleWorkerAccelerationEvidence(
                    Requested: requestedAcceleration ?? "automatic",
                    Planned: "ane+cpu",
                    Verified: null,
                    VerificationLevel: RuntimeExecutionVerificationLevels.CompilePlanOnly,
                    Detail: SynthesizeDetailForCall?.Invoke(callIndex) ?? "CompilePlanOnly"),
                Synthesize: new AppleSynthesizePayload(
                    ModelId: SynthesizeModelId,
                    VoiceId: voiceId ?? SynthesizeVoiceId,
                    OutputAudioPath: outputAudioPath,
                    OutputWavBytes: wav.Length,
                    SampleRateHz: 24000,
                    DurationSamples: 24000,
                    AudioDurationSeconds: 1.0,
                    ModelLoadMs: 0.0,
                    TotalInferenceMs: 326.2,
                    MetalCacheCleared: MetalCacheCleared,
                    Cancelled: false));
        }
    }
}
