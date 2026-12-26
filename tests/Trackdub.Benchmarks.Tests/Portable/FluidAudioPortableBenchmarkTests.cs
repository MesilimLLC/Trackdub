using Trackdub.Benchmarks.Metrics;
using Trackdub.Benchmarks.Portable;
using Trackdub.Domain;
using Trackdub.Inference.Apple;

namespace Trackdub.Benchmarks.Tests.Portable;

public sealed class FluidAudioPortableBenchmarkTests
{
    [Fact]
    public void DiarizationErrorRate_MultiSpeakerPermutation_ReturnsZeroDerAndMultiSpeakerScope()
    {
        DiarizationTurn[] reference =
        [
            new DiarizationTurn("alice", 0.0, 2.5),
            new DiarizationTurn("bob", 2.5, 5.0),
        ];
        DiarizationTurn[] hypothesis =
        [
            new DiarizationTurn("SPEAKER_01", 0.0, 2.5),
            new DiarizationTurn("SPEAKER_00", 2.5, 5.0),
        ];

        DiarizationEvaluationResult result = DiarizationErrorRate.Evaluate(reference, hypothesis);

        Assert.Equal(0.0, result.DiarizationErrorRate);
        Assert.Equal(2, result.ReferenceSpeakerCount);
        Assert.Equal(2, result.HypothesisSpeakerCount);
        Assert.Equal(DiarizationErrorRate.MultiSpeakerScope, result.QualityEvidenceScope);
    }

    [Fact]
    public void DiarizationErrorRate_SingleSpeaker_TagsLimitedEvidenceScope()
    {
        DiarizationTurn[] reference =
        [
            new DiarizationTurn("only_speaker", 0.0, 3.0),
        ];
        DiarizationTurn[] hypothesis =
        [
            new DiarizationTurn("SPEAKER_00", 0.0, 3.0),
        ];

        DiarizationEvaluationResult result = DiarizationErrorRate.Evaluate(reference, hypothesis);

        Assert.Equal(0.0, result.DiarizationErrorRate);
        Assert.Equal(DiarizationErrorRate.SingleSpeakerLimitedScope, result.QualityEvidenceScope);
    }

    [Fact]
    public void PortableStageBenchmarkOptions_TryParse_AcceptsAppleNativeFluidAudioFlags()
    {
        string[] args =
        [
            "--stage", "diarization",
            "--model", "fluid-audio",
            "--backend", "apple-native",
            "--acceleration", "ane",
            "--evidence-class", "hardware-qualification",
            "--host-eligibility", "eligible",
            "--fixture", "sample.wav",
            "--output", "out.json",
        ];

        bool ok = PortableStageBenchmarkOptions.TryParse(args, TextWriter.Null, out PortableStageBenchmarkOptions? parsed);

        Assert.True(ok);
        Assert.NotNull(parsed);
        Assert.Equal("diarization", parsed!.Stage);
        Assert.Equal("fluid-audio", parsed.ModelAlias);
        Assert.Equal(RuntimeBackendIds.AppleNative, parsed.BackendId);
        Assert.Equal("ane", parsed.RequestedAcceleration);
        Assert.Equal("hardware-qualification", parsed.EvidenceClass);
        Assert.Equal("eligible", parsed.HostEligibility);
    }

    [Fact]
    public async Task PortableStageBenchmarkRunner_FluidAudioMultiSpeaker_EmitsCompilePlanOnlyAndNonCommercialReport()
    {
        string tempDir = Path.Join(Path.GetTempPath(), $"trackdub-fluid-bench-{Guid.NewGuid():N}");
        Directory.CreateDirectory(tempDir);
        try
        {
            string wavPath = Path.Join(tempDir, "multispeaker.wav");
            await File.WriteAllBytesAsync(wavPath, CreateMinimal16kMonoWavBytes(durationSeconds: 4), TestContext.Current.CancellationToken);
            string outDir = Path.Join(tempDir, "out");

            var runner = new PortableStageBenchmarkRunner(new FakeFluidBenchmarkAppleWorker());
            var options = new PortableStageBenchmarkOptions
            {
                Stage = "diarization",
                ModelAlias = AppleWorkerConstants.FluidAudioEngineFamily,
                BackendId = RuntimeBackendIds.AppleNative,
                RequestedAcceleration = "ane",
                Profile = "quick",
                WarmRuns = 2,
                Acquire = true,
                FixturePath = wavPath,
                OutputPath = outDir,
                EvidenceClass = PortableEvidenceClasses.HardwareQualification,
                HostEligibility = PortableHostEligibilities.Eligible,
                ReferenceTurns =
                [
                    new DiarizationTurn("spk_a", 0.0, 2.0),
                    new DiarizationTurn("spk_b", 2.0, 4.0),
                ],
            };

            (PortableBenchmarkReport report, string reportPath, int exitCode) =
                await runner.RunAsync(options, TextWriter.Null, TestContext.Current.CancellationToken);

            Assert.Equal(0, exitCode);
            Assert.True(File.Exists(reportPath));
            Assert.Equal(PortableBenchmarkJson.EvidenceSchemaVersion, report.SchemaVersion);
            Assert.Equal(PortableBenchmarkOutcomes.Pass, report.Outcome);
            Assert.Equal("diarization", report.ModelIdentity.Stage);
            Assert.Equal(AppleWorkerConstants.FluidAudioEngineFamily, report.ModelIdentity.Family);
            Assert.False(report.ModelIdentity.CommercialAllowed);
            Assert.Equal(RuntimeBackendIds.AppleNative, report.HardwareRuntime.BackendId);
            Assert.Equal("ane+gpu+cpu", report.HardwareRuntime.PlannedAcceleration);
            Assert.Null(report.HardwareRuntime.VerifiedAcceleration);
            Assert.Equal(RuntimeExecutionVerificationLevels.CompilePlanOnly, report.HardwareRuntime.ExecutionVerificationLevel);
            Assert.Equal(2, report.Quality.SpeakerCount);
            Assert.Equal(0.0, report.Quality.DiarizationErrorRate);
            Assert.Equal(DiarizationErrorRate.MultiSpeakerScope, report.Quality.QualityEvidenceScope);
        }
        finally
        {
            if (Directory.Exists(tempDir))
            {
                Directory.Delete(tempDir, recursive: true);
            }
        }
    }

    private static byte[] CreateMinimal16kMonoWavBytes(int durationSeconds)
    {
        int dataSize = durationSeconds * 16000 * 2;
        byte[] bytes = new byte[44 + dataSize];
        using var ms = new MemoryStream(bytes);
        using var bw = new BinaryWriter(ms);
        bw.Write("RIFF"u8.ToArray());
        bw.Write(36 + dataSize);
        bw.Write("WAVE"u8.ToArray());
        bw.Write("fmt "u8.ToArray());
        bw.Write(16);
        bw.Write((short)1);
        bw.Write((short)1);
        bw.Write(16000);
        bw.Write(32000);
        bw.Write((short)2);
        bw.Write((short)16);
        bw.Write("data"u8.ToArray());
        bw.Write(dataSize);
        return bytes;
    }

    private sealed class FakeFluidBenchmarkAppleWorker : IAppleWorkerClient
    {
        public bool IsWorkerAvailable => true;

        public Task<AppleWorkerResponse> ProbeAsync(
            string? locale = null,
            string? requestedAcceleration = null,
            CancellationToken cancellationToken = default) =>
            ProbeEngineAsync(AppleWorkerConstants.FluidAudioEngineFamily, locale, null, requestedAcceleration, cancellationToken);

        public Task<AppleWorkerResponse> ProbeEngineAsync(
            string engineFamily,
            string? locale = null,
            string? modelDirectory = null,
            string? requestedAcceleration = null,
            CancellationToken cancellationToken = default) =>
            Task.FromResult(new AppleWorkerResponse(
                Id: "probe",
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
                    Reason: "Ready",
                    FluidAudioModels: new AppleFluidAudioModelMetadata(
                        ModelRepo: FluidAudioModelSpec.ModelRepo,
                        ModelRevision: FluidAudioModelSpec.ModelRevision,
                        PackageRevision: FluidAudioModelSpec.PackageRevision,
                        ModelsDirectory: "/tmp/fluid",
                        InstallStatus: "not_installed",
                        DownloadDurationMs: null,
                        CompilationDurationMs: null,
                        CacheHit: false,
                        ExcludedModels: FluidAudioModelSpec.ExcludedModels,
                        Bundles: [])),
                Memory: new AppleWorkerMemorySnapshot(
                    ClientRssBytes: 128_000_000,
                    ClientPhysicalFootprintBytes: 96_000_000,
                    SystemUmaTotalBytes: 17_179_869_184,
                    SystemUmaAvailableBytes: 8_589_934_592,
                    SystemUmaWiredBytes: null,
                    SystemUmaActiveBytes: null,
                    MeasurementScope: "worker_process_and_system_uma",
                    SamplingIntervalMs: 25,
                    UnavailableTelemetry: []),
                Acceleration: new AppleWorkerAccelerationEvidence(
                    Requested: requestedAcceleration ?? "automatic",
                    Planned: "ane+gpu+cpu",
                    Verified: null,
                    VerificationLevel: RuntimeExecutionVerificationLevels.CompilePlanOnly,
                    Detail: "MLComputePlan inspected.")));

        public Task<AppleWorkerResponse> AcquireAsync(
            string locale,
            int? timeoutSeconds = null,
            double? maxCacheGb = null,
            CancellationToken cancellationToken = default) =>
            AcquireEngineAsync(AppleWorkerConstants.FluidAudioEngineFamily, locale, null, timeoutSeconds, maxCacheGb, cancellationToken);

        public Task<AppleWorkerResponse> AcquireEngineAsync(
            string engineFamily,
            string locale,
            string? modelDirectory = null,
            int? timeoutSeconds = null,
            double? maxCacheGb = null,
            CancellationToken cancellationToken = default) =>
            Task.FromResult(new AppleWorkerResponse(
                Id: "acquire",
                ProtocolVersion: AppleWorkerConstants.ProtocolVersion,
                WorkerVersion: AppleWorkerConstants.DefaultWorkerVersion,
                BackendId: RuntimeBackendIds.AppleNative,
                Ok: true,
                Acquire: new AppleAcquirePayload(
                    Acquired: true,
                    Locale: locale,
                    EngineFamily: AppleWorkerConstants.FluidAudioEngineFamily,
                    FluidAudioModels: new AppleFluidAudioModelMetadata(
                        ModelRepo: FluidAudioModelSpec.ModelRepo,
                        ModelRevision: FluidAudioModelSpec.ModelRevision,
                        PackageRevision: FluidAudioModelSpec.PackageRevision,
                        ModelsDirectory: "/tmp/fluid",
                        InstallStatus: "installed",
                        DownloadDurationMs: 120.0,
                        CompilationDurationMs: 35.0,
                        CacheHit: false,
                        ExcludedModels: FluidAudioModelSpec.ExcludedModels,
                        Bundles:
                        [
                            new AppleFluidAudioModelBundlePayload("pyannote.mlmodelc", "/tmp/fluid/pyannote.mlmodelc", 12_000_000, 4, []),
                        ])),
                Memory: new AppleWorkerMemorySnapshot(
                    ClientRssBytes: 150_000_000,
                    ClientPhysicalFootprintBytes: 110_000_000,
                    SystemUmaTotalBytes: 17_179_869_184,
                    SystemUmaAvailableBytes: 8_589_934_592,
                    SystemUmaWiredBytes: null,
                    SystemUmaActiveBytes: null,
                    MeasurementScope: "worker_process_and_system_uma",
                    SamplingIntervalMs: 25,
                    UnavailableTelemetry: []),
                Acceleration: new AppleWorkerAccelerationEvidence(
                    Requested: "ane",
                    Planned: "ane+gpu+cpu",
                    Verified: null,
                    VerificationLevel: RuntimeExecutionVerificationLevels.CompilePlanOnly,
                    Detail: "MLComputePlan inspected.")));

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
            CancellationToken cancellationToken = default) =>
            Task.FromResult(new AppleWorkerResponse(
                Id: "diarize",
                ProtocolVersion: AppleWorkerConstants.ProtocolVersion,
                WorkerVersion: AppleWorkerConstants.DefaultWorkerVersion,
                BackendId: RuntimeBackendIds.AppleNative,
                Ok: true,
                Diarize: new AppleDiarizePayload(
                    AudioDurationSeconds: 4.0,
                    AudioSampleRateHz: 16000,
                    AudioChannels: 1,
                    AudioLoadMs: 1.5,
                    ModelLoadMs: 4.0,
                    ModelCompilationMs: 0.0,
                    SegmentationMs: 6.0,
                    EmbeddingExtractionMs: 7.0,
                    SpeakerClusteringMs: 1.5,
                    PostProcessingMs: 0.5,
                    TotalInferenceMs: 15.0,
                    TotalProcessingMs: 20.5,
                    Turns:
                    [
                        new AppleDiarizedTurnPayload("SPEAKER_00", 0.0, 2.0, 2.0, 0.94),
                        new AppleDiarizedTurnPayload("SPEAKER_01", 2.0, 4.0, 2.0, 0.91),
                    ],
                    Cancelled: false),
                Memory: new AppleWorkerMemorySnapshot(
                    ClientRssBytes: 180_000_000,
                    ClientPhysicalFootprintBytes: 140_000_000,
                    SystemUmaTotalBytes: 17_179_869_184,
                    SystemUmaAvailableBytes: 8_589_934_592,
                    SystemUmaWiredBytes: null,
                    SystemUmaActiveBytes: null,
                    MeasurementScope: "worker_process_and_system_uma",
                    SamplingIntervalMs: 25,
                    UnavailableTelemetry: []),
                Acceleration: new AppleWorkerAccelerationEvidence(
                    Requested: requestedAcceleration ?? "automatic",
                    Planned: "ane+gpu+cpu",
                    Verified: null,
                    VerificationLevel: RuntimeExecutionVerificationLevels.CompilePlanOnly,
                    Detail: "MLComputePlan inspected.")));
    }
}
