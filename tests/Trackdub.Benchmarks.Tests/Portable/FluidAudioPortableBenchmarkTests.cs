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
            Assert.Equal(12_000_000, report.ModelIdentity.ArtifactTotalBytes);
            Assert.Equal(4, report.ModelIdentity.ArtifactFileCount);
        }
        finally
        {
            if (Directory.Exists(tempDir))
            {
                Directory.Delete(tempDir, recursive: true);
            }
        }
    }

    [Fact]
    public void DiarizationErrorRate_NineSpeakers_FindsOptimalAssignmentOverGreedy()
    {
        // Ref R0 overlaps Hyp H0 for 10s and H1 for 9s.
        // Ref R1 overlaps Hyp H0 for 9s and never overlaps H1.
        // Seven additional speakers (R2..R8 -> H2..H8) each have 5s exact overlap.
        // Greedy picks R0->H0 (10s) leaving R1/H1 unmatched (total 10+35 = 45s matched).
        // Optimal picks R0->H1 (9s) + R1->H0 (9s) (total 18+35 = 53s matched, DER = 2 / 55).
        var reference = new List<DiarizationTurn>
        {
            new("R0", 0.0, 10.0),
            new("R1", 10.0, 19.0),
        };
        var hypothesis = new List<DiarizationTurn>
        {
            new("H0", 0.0, 19.0),
            new("H1", 0.0, 9.0),
        };

        for (int i = 2; i < 9; i++)
        {
            double start = 20.0 + ((i - 2) * 5.0);
            reference.Add(new DiarizationTurn($"R{i}", start, start + 5.0));
            hypothesis.Add(new DiarizationTurn($"H{i}", start, start + 5.0));
        }

        DiarizationEvaluationResult result = DiarizationErrorRate.Evaluate(reference, hypothesis);

        Assert.Equal(9, result.ReferenceSpeakerCount);
        Assert.Equal(9, result.HypothesisSpeakerCount);
        // Total ref speech = 10 + 9 + 7*5 = 54s; optimal match recovers 9+9+35=53s, missed/false alarm = 10s?
        // Wait: H0=[0,19] and H1=[0,9] overlap on [0,9]; total ref=54, optimal correct=53, false alarm on [0,9] extra speaker = 9s.
        // Crucially, greedy would have only 45s matched (speaker confusion 9s higher, DER > 0.30).
        Assert.True(result.DiarizationErrorRate < 0.25, $"Expected optimal Hungarian assignment DER < 0.25, got {result.DiarizationErrorRate}");
    }

    [Fact]
    public void DiarizationErrorRate_ParseRttm_MultipleRecordingsWithoutFilterThrows()
    {
        string rttm = """
            SPEAKER rec_a 1 0.0 2.0 <NA> <NA> spk1 <NA> <NA>
            SPEAKER rec_b 1 0.0 2.0 <NA> <NA> spk2 <NA> <NA>
            """;

        Assert.Throws<InvalidDataException>(() => DiarizationErrorRate.ParseRttm(rttm));

        IReadOnlyList<DiarizationTurn> filtered = DiarizationErrorRate.ParseRttm(rttm, recordingId: "rec_b");
        DiarizationTurn turn = Assert.Single(filtered);
        Assert.Equal("spk2", turn.SpeakerId);
    }

    [Fact]
    public async Task PortableStageBenchmarkRunner_MissingReferenceRttm_ReturnsFailedReportAndNonZeroExit()
    {
        string tempDir = Path.Join(Path.GetTempPath(), $"trackdub-fluid-missing-rttm-{Guid.NewGuid():N}");
        Directory.CreateDirectory(tempDir);
        try
        {
            string wavPath = Path.Join(tempDir, "sample.wav");
            await File.WriteAllBytesAsync(wavPath, CreateMinimal16kMonoWavBytes(durationSeconds: 2), TestContext.Current.CancellationToken);
            string outDir = Path.Join(tempDir, "out");
            string missingRttm = Path.Join(tempDir, "does-not-exist.rttm");

            var runner = new PortableStageBenchmarkRunner(new FakeFluidBenchmarkAppleWorker());
            var options = new PortableStageBenchmarkOptions
            {
                Stage = "diarization",
                ModelAlias = AppleWorkerConstants.FluidAudioEngineFamily,
                BackendId = RuntimeBackendIds.AppleNative,
                Profile = "smoke",
                FixturePath = wavPath,
                ReferenceRttmPath = missingRttm,
                OutputPath = outDir,
            };

            (PortableBenchmarkReport report, string reportPath, int exitCode) =
                await runner.RunAsync(options, TextWriter.Null, TestContext.Current.CancellationToken);

            Assert.Equal(1, exitCode);
            Assert.True(File.Exists(reportPath));
            Assert.Equal(PortableBenchmarkOutcomes.Failed, report.Outcome);
            Assert.Contains("does-not-exist.rttm", report.FailureReason);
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
