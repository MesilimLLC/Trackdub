using Trackdub.Contracts.Pipeline;
using Trackdub.Domain;
using Trackdub.Inference.Apple;
using Trackdub.Inference.Runtime.Planning;
using Trackdub.Inference.Runtime.ModelManifest;

namespace Trackdub.Inference.Apple.Tests;

public sealed class FluidAudioEngineTests
{
    [Fact]
    public void FluidAudioModelSpec_ClearsOnlyPinnedLegacyComponents()
    {
        Assert.Contains("campplus", FluidAudioModelSpec.ExcludedModels);
        Assert.True(FluidAudioModelSpec.IsExcludedModelPath("/tmp/models/campplus_v2.mlmodelc"));
        Assert.False(FluidAudioModelSpec.IsExcludedModelPath("/tmp/models/pyannote_segmentation.mlmodelc"));

        Assert.True(FluidAudioModelSpec.IsCommercialAllowed);
        Assert.Contains("sortformer", FluidAudioModelSpec.ExcludedModels);
        Assert.All(FluidAudioModelSpec.ComponentLicenses.Where(c => c.ComponentId != "sortformer-coreml"), c =>
        {
            Assert.True(c.CommercialAllowed);
            Assert.True(c.LicenseVerified);
        });
        Assert.True(FluidAudioModelSpec.HasUnresolvedLicenseDiscrepancy);
        Assert.True(FluidAudioModelSpec.RequiresAttribution);

        FluidAudioComponentLicense sortformer = Assert.Single(
            FluidAudioModelSpec.ComponentLicenses,
            static c => c.ComponentId == "sortformer-coreml");
        Assert.False(sortformer.CommercialAllowed);
        Assert.False(sortformer.LicenseVerified);

        Assert.Equal("ane", FluidAudioModelSpec.NormalizeComputeUnits("npu"));
        Assert.Equal("ane", FluidAudioModelSpec.NormalizeComputeUnits("ANE"));
        Assert.Equal("gpu", FluidAudioModelSpec.NormalizeComputeUnits("gpu"));
        Assert.Equal("cpu", FluidAudioModelSpec.NormalizeComputeUnits("cpu"));
        Assert.Equal("automatic", FluidAudioModelSpec.NormalizeComputeUnits(null));
    }

    [Fact]
    public async Task DiarizeAsync_MissingAudioFile_ThrowsFileNotFoundException()
    {
        var client = new FakeFluidAudioWorkerClient();
        var engine = new FluidAudioDiarizationEngine(client);
        string missingPath = Path.Join(Path.GetTempPath(), $"missing-{Guid.NewGuid():N}.wav");

        await Assert.ThrowsAsync<FileNotFoundException>(() =>
            engine.DiarizeAsync(missingPath, 5.0, [new SpeechRegion(0, 0.0, 5.0)], TestContext.Current.CancellationToken));
    }

    [Theory]
    [InlineData("missing_models")]
    [InlineData("corrupt_models")]
    [InlineData("invalid_audio")]
    [InlineData("audio_too_short")]
    public async Task DiarizeAsync_WorkerFailureCodes_PropagateAsAppleWorkerException(string errorCode)
    {
        string tempWav = Path.Join(Path.GetTempPath(), $"fluid-err-{Guid.NewGuid():N}.wav");
        await File.WriteAllBytesAsync(tempWav, [1, 2, 3, 4], TestContext.Current.CancellationToken);
        try
        {
            var client = new FakeFluidAudioWorkerClient
            {
                DiarizeResponse = new AppleWorkerResponse(
                    Id: "1",
                    ProtocolVersion: AppleWorkerConstants.ProtocolVersion,
                    WorkerVersion: AppleWorkerConstants.DefaultWorkerVersion,
                    BackendId: RuntimeBackendIds.AppleNative,
                    Ok: false,
                    Error: new AppleWorkerError(errorCode, $"Simulated {errorCode}"))
            };
            var engine = new FluidAudioDiarizationEngine(client);

            AppleWorkerException ex = await Assert.ThrowsAsync<AppleWorkerException>(() =>
                engine.DiarizeAsync(tempWav, 1.0, [new SpeechRegion(0, 0.0, 1.0)], TestContext.Current.CancellationToken));
            Assert.Equal(errorCode, ex.ErrorCode);
        }
        finally
        {
            File.Delete(tempWav);
        }
    }

    [Fact]
    public async Task DiarizeAsync_WorkerCancelled_ThrowsOperationCanceledException()
    {
        string tempWav = Path.Join(Path.GetTempPath(), $"fluid-cancel-{Guid.NewGuid():N}.wav");
        await File.WriteAllBytesAsync(tempWav, [1, 2, 3, 4], TestContext.Current.CancellationToken);
        try
        {
            var client = new FakeFluidAudioWorkerClient
            {
                DiarizeResponse = new AppleWorkerResponse(
                    Id: "1",
                    ProtocolVersion: AppleWorkerConstants.ProtocolVersion,
                    WorkerVersion: AppleWorkerConstants.DefaultWorkerVersion,
                    BackendId: RuntimeBackendIds.AppleNative,
                    Ok: true,
                    Diarize: new AppleDiarizePayload(
                        AudioDurationSeconds: 2.0,
                        AudioSampleRateHz: 16000,
                        AudioChannels: 1,
                        AudioLoadMs: 1.0,
                        ModelLoadMs: 2.0,
                        ModelCompilationMs: 0.0,
                        SegmentationMs: 1.0,
                        EmbeddingExtractionMs: 1.0,
                        SpeakerClusteringMs: 0.5,
                        PostProcessingMs: 0.2,
                        TotalInferenceMs: 2.7,
                        TotalProcessingMs: 5.7,
                        Turns: [],
                        Cancelled: true))
            };
            var engine = new FluidAudioDiarizationEngine(client);

            await Assert.ThrowsAsync<OperationCanceledException>(() =>
                engine.DiarizeAsync(tempWav, 2.0, [new SpeechRegion(0, 0.0, 2.0)], TestContext.Current.CancellationToken));
        }
        finally
        {
            File.Delete(tempWav);
        }
    }

    [Fact]
    public async Task DiarizeAsync_Success_MapsTurnsAndPreservesCompilePlanOnlyWithoutVerifiedAcceleration()
    {
        string tempWav = Path.Join(Path.GetTempPath(), $"fluid-ok-{Guid.NewGuid():N}.wav");
        await File.WriteAllBytesAsync(tempWav, [1, 2, 3, 4], TestContext.Current.CancellationToken);
        try
        {
            var client = new FakeFluidAudioWorkerClient();
            var engine = new FluidAudioDiarizationEngine(client);
            var plan = new StageRuntimePlan
            {
                Stage = RuntimeStage.Diarization,
                Status = StageRuntimePlanStatus.Ready,
                ModelId = AppleWorkerConstants.FluidAudioModelId,
                ModelAlias = AppleWorkerConstants.FluidAudioEngineFamily,
                EngineFamily = AppleWorkerConstants.FluidAudioEngineFamily,
                ExecutionProvider = ExecutionProviderKind.Cpu,
                BackendId = RuntimeBackendIds.AppleNative,
                RequestedAcceleration = RuntimeAccelerationKind.Ane,
                PlannedAcceleration = RuntimeAccelerationKind.Ane,
            };

            IReadOnlyList<DiarizedSpeakerTurn> turns = await engine.DiarizeAsync(
                new SpeakerDiarizationRequest(tempWav, 4.0, [new SpeechRegion(0, 0.0, 4.0)]),
                plan,
                TestContext.Current.CancellationToken);

            Assert.Equal(2, turns.Count);
            Assert.Equal("SPEAKER_00", turns[0].NormalizedSpeakerKey);
            Assert.Equal("SPEAKER_01", turns[1].NormalizedSpeakerKey);
            Assert.NotNull(engine.LastExecutionSummary);
            Assert.Equal(RuntimeBackendIds.AppleNative, engine.LastExecutionSummary!.BackendId);
            Assert.Equal(RuntimeAccelerationKind.Ane, engine.LastExecutionSummary.RequestedAcceleration);
            Assert.Equal(RuntimeAccelerationKind.Ane, engine.LastExecutionSummary.PlannedAcceleration);
            Assert.Null(engine.LastExecutionSummary.VerifiedAcceleration);
            Assert.Equal(RuntimeExecutionVerificationLevels.CompilePlanOnly, engine.LastExecutionSummary.ExecutionVerificationLevel);
        }
        finally
        {
            File.Delete(tempWav);
        }
    }

    [Fact]
    public async Task AppleNativeModelArtifactContributor_EmitsBothSpeechAnalyzerAndFluidAudio()
    {
        var contributor = new AppleNativeModelArtifactContributor(new FakeFluidAudioWorkerClient(), includeNextWaveCatalog: false);
        IReadOnlyList<RuntimeModelArtifactDescriptor> artifacts =
            await contributor.GetArtifactsAsync(TestContext.Current.CancellationToken);

        Assert.Equal(2, artifacts.Count);
        RuntimeModelArtifactDescriptor speech = Assert.Single(artifacts, static a => a.Stage == RuntimeStage.Asr);
        Assert.Equal(AppleWorkerConstants.SpeechAnalyzerEngineFamily, speech.EngineFamily);
        Assert.Equal(RuntimeModelArtifactKind.OsProvidedAsset, speech.Kind);

        RuntimeModelArtifactDescriptor fluid = Assert.Single(artifacts, static a => a.Stage == RuntimeStage.Diarization);
        Assert.Equal(AppleWorkerConstants.FluidAudioEngineFamily, fluid.EngineFamily);
        Assert.Equal(AppleWorkerConstants.FluidAudioModelId, fluid.ModelId);
        Assert.Equal(FluidAudioModelSpec.ModelRevision, fluid.Version);
        Assert.Equal(RuntimeModelArtifactKind.FileBacked, fluid.Kind);
        Assert.True(fluid.IsReady);
    }

    [Theory]
    [InlineData(true, false)]
    [InlineData(false, false)]
    [InlineData(true, true)]
    public async Task ProductPlanner_RequiresAllPinnedFluidAudioFileHashes(bool correctHashes, bool uppercaseHashes)
    {
        Assert.True(BundledModelManifestRegistry.TryLoadDefault(out BundledModelManifestRegistry? registry, out string? error), error);
        Assert.True(registry!.TryResolve(AppleWorkerConstants.FluidAudioModelRepo, out BundledModelManifestResolution? resolution));
        BundledModelManifestEntry entry = resolution!.Entry;
        var bundles = entry.DownloadFileHashes
            .Where(static pair => pair.Key.Contains('/'))
            .GroupBy(pair => pair.Key.Split('/')[0]).Select(group =>
        {
            string bundlePath = "/tmp/fluid/" + group.Key;
            AppleFluidAudioBundleFilePayload[] files = group.Select(pair => new AppleFluidAudioBundleFilePayload(
                "/tmp/fluid/" + pair.Key,
                1,
                correctHashes ? (uppercaseHashes ? pair.Value.ToUpperInvariant() : pair.Value) : new string('0', 64))).ToArray();
            return new AppleFluidAudioModelBundlePayload(group.Key, bundlePath, (ulong)files.Length, files.Length, files);
        }).ToArray();
        var worker = new FakeFluidAudioWorkerClient { FluidAudioBundles = bundles };
        var planner = new AppleNativeRuntimePlanContributor(worker, registry);

        StageRuntimePlan? plan = await planner.TryPlanAsync(new StageRuntimePlanningRequest(RuntimeStage.Diarization,
            AppleWorkerConstants.FluidAudioModelRepo, RequirePreferredModelAlias: true), TestContext.Current.CancellationToken);

        Assert.NotNull(plan);
        bool accepted = correctHashes && !uppercaseHashes;
        Assert.Equal(accepted ? StageRuntimePlanStatus.Ready : StageRuntimePlanStatus.Blocked, plan.Status);
        if (accepted)
        {
            Assert.Equal(RuntimeModelIntegrityStatus.Verified, plan.ModelIntegrityStatus);
        }
        else
        {
            Assert.Equal(RuntimePlanFallbackCode.ModelIntegrityMismatch, plan.Fallback?.Code);
        }
    }

    private sealed class FakeFluidAudioWorkerClient : IAppleWorkerClient
    {
        public bool IsWorkerAvailable => true;

        public AppleWorkerResponse? DiarizeResponse { get; init; }

        public IReadOnlyList<AppleFluidAudioModelBundlePayload> FluidAudioBundles { get; init; } = [];

        public Task<AppleWorkerResponse> ProbeAsync(
            string? locale = null,
            string? requestedAcceleration = null,
            CancellationToken cancellationToken = default) =>
            ProbeEngineAsync(AppleWorkerConstants.SpeechAnalyzerEngineFamily, locale, null, requestedAcceleration, cancellationToken);

        public Task<AppleWorkerResponse> ProbeEngineAsync(
            string engineFamily,
            string? locale = null,
            string? modelDirectory = null,
            string? requestedAcceleration = null,
            CancellationToken cancellationToken = default)
        {
            if (string.Equals(engineFamily, AppleWorkerConstants.FluidAudioEngineFamily, StringComparison.OrdinalIgnoreCase))
            {
                return Task.FromResult(new AppleWorkerResponse(
                    Id: "probe-fluid",
                    ProtocolVersion: AppleWorkerConstants.ProtocolVersion,
                    WorkerVersion: AppleWorkerConstants.DefaultWorkerVersion,
                    BackendId: RuntimeBackendIds.AppleNative,
                    Ok: true,
                    Probe: new AppleProbePayload(
                        Available: true,
                        EngineFamily: AppleWorkerConstants.FluidAudioEngineFamily,
                        OsVersion: "26.0.0",
                        OsBuild: "26A000",
                        ChipModel: "Apple M1",
                        Reason: "Installed",
                        FluidAudioModels: new AppleFluidAudioModelMetadata(
                            ModelRepo: FluidAudioModelSpec.ModelRepo,
                            ModelRevision: FluidAudioModelSpec.ModelRevision,
                            PackageRevision: FluidAudioModelSpec.PackageRevision,
                            ModelsDirectory: "/tmp/fluid",
                            InstallStatus: "installed",
                            DownloadDurationMs: null,
                            CompilationDurationMs: null,
                            CacheHit: true,
                            ExcludedModels: FluidAudioModelSpec.ExcludedModels,
                            Bundles: FluidAudioBundles)),
                    Acceleration: new AppleWorkerAccelerationEvidence(
                        Requested: requestedAcceleration ?? "automatic",
                        Planned: "ane+gpu+cpu",
                        Verified: null,
                        VerificationLevel: RuntimeExecutionVerificationLevels.CompilePlanOnly,
                        Detail: "MLComputePlan inspected.")));
            }

            return Task.FromResult(new AppleWorkerResponse(
                Id: "probe-speech",
                ProtocolVersion: AppleWorkerConstants.ProtocolVersion,
                WorkerVersion: AppleWorkerConstants.DefaultWorkerVersion,
                BackendId: RuntimeBackendIds.AppleNative,
                Ok: true,
                Probe: new AppleProbePayload(
                    Available: true,
                    EngineFamily: AppleWorkerConstants.SpeechAnalyzerEngineFamily,
                    OsVersion: "26.0.0",
                    OsBuild: "26A000",
                    ChipModel: "Apple M1",
                    Reason: "Installed",
                    Asset: new AppleSpeechAssetMetadata(
                        BundleId: "com.apple.speech",
                        AssetVersion: "3100.53002",
                        AssetSizeBytes: 1024,
                        InstallStatus: "installed",
                        DownloadDurationMs: null,
                        ReservedLocaleCount: 1,
                        MaxReservedLocales: 5,
                        SupportedLocales: ["en_US"],
                        InstalledLocales: ["en_US"],
                        CompatibleAudioFormats: ["pcm_16000hz_1ch"]))));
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

        public Task<AppleWorkerResponse> DiarizeAsync(
            string audioPath,
            string? modelDirectory = null,
            string? requestedAcceleration = null,
            int? timeoutSeconds = null,
            CancellationToken cancellationToken = default)
        {
            if (DiarizeResponse is not null)
            {
                return Task.FromResult(DiarizeResponse);
            }

            return Task.FromResult(new AppleWorkerResponse(
                Id: "diarize-1",
                ProtocolVersion: AppleWorkerConstants.ProtocolVersion,
                WorkerVersion: AppleWorkerConstants.DefaultWorkerVersion,
                BackendId: RuntimeBackendIds.AppleNative,
                Ok: true,
                Diarize: new AppleDiarizePayload(
                    AudioDurationSeconds: 4.0,
                    AudioSampleRateHz: 16000,
                    AudioChannels: 1,
                    AudioLoadMs: 2.0,
                    ModelLoadMs: 5.0,
                    ModelCompilationMs: 0.0,
                    SegmentationMs: 4.0,
                    EmbeddingExtractionMs: 5.0,
                    SpeakerClusteringMs: 1.0,
                    PostProcessingMs: 0.5,
                    TotalInferenceMs: 10.5,
                    TotalProcessingMs: 17.5,
                    Turns:
                    [
                        new AppleDiarizedTurnPayload("SPEAKER_00", 0.0, 2.0, 2.0, 0.92),
                        new AppleDiarizedTurnPayload("SPEAKER_01", 2.0, 4.0, 2.0, 0.89),
                    ],
                    Cancelled: false),
                Acceleration: new AppleWorkerAccelerationEvidence(
                    Requested: requestedAcceleration ?? "automatic",
                    Planned: "ane+gpu+cpu",
                    Verified: null,
                    VerificationLevel: RuntimeExecutionVerificationLevels.CompilePlanOnly,
                    Detail: "MLComputePlan reported ane+gpu+cpu; runtime dispatch unverified.")));
        }
    }
}
