using Trackdub.Benchmarks.Portable;
using Trackdub.Domain;
using Trackdub.Inference.Apple;
using Trackdub.Inference.Runtime.ModelManifest;

namespace Trackdub.Benchmarks.Tests.Portable;

public sealed class SpeechAnalyzerPortableBenchmarkTests
{
    [Fact]
    public async Task PortableAsrBenchmarkRunner_AppleNativeBackend_EmitsSchemaV2WithXpcGapAndPreliminaryGate()
    {
        string tempDir = Path.Join(Path.GetTempPath(), $"trackdub-apple-bench-{Guid.NewGuid():N}");
        Directory.CreateDirectory(tempDir);
        try
        {
            string wavPath = Path.Join(tempDir, "fixture.wav");
            await File.WriteAllBytesAsync(wavPath, CreateMinimal16kMonoWavBytes(), TestContext.Current.CancellationToken);
            string outDir = Path.Join(tempDir, "out");

            var fakeWorker = new FakeBenchmarkAppleWorker();
            var runner = new PortableAsrBenchmarkRunner(
                new WorkingSetPeakMonitorFactory(),
                hostFactory: null,
                appleWorkerClient: fakeWorker);

            var options = new PortableAsrBenchmarkOptions
            {
                FixturePath = wavPath,
                OutputPath = outDir,
                ModelAlias = AppleWorkerConstants.SpeechAnalyzerEngineFamily,
                BackendId = RuntimeBackendIds.AppleNative,
                RequestedAcceleration = "automatic",
                Profile = "quick",
                WarmRuns = 2,
                Acquire = true,
                SourceLanguage = "en",
                ReferenceTranscript = "The train leaves at noon.",
                EvidenceClass = PortableEvidenceClasses.HardwareQualification,
                HostEligibility = PortableHostEligibilities.Eligible,
            };

            (PortableBenchmarkReport report, string reportPath, int exitCode) =
                await runner.RunAsync(options, TextWriter.Null, TestContext.Current.CancellationToken);

            Assert.Equal(0, exitCode);
            Assert.True(File.Exists(reportPath));
            Assert.Equal(PortableBenchmarkJson.EvidenceSchemaVersion, report.SchemaVersion);
            Assert.Equal(PortableBenchmarkOutcomes.Pass, report.Outcome);
            Assert.Equal(RuntimeBackendIds.AppleNative, report.HardwareRuntime.BackendId);
            Assert.Null(report.HardwareRuntime.VerifiedAcceleration);
            Assert.Equal(RuntimeExecutionVerificationLevels.AssetMetadataOnly, report.HardwareRuntime.ExecutionVerificationLevel);
            Assert.Contains(AppleWorkerConstants.XpcServiceName, report.Memory.UnavailableTelemetry);
            Assert.Null(report.Memory.AuxiliaryProcessMemoryBytes);
            Assert.NotNull(report.Memory.SharedUmaMemoryBytes);
            Assert.Equal(PortableEvidenceClasses.HardwareQualification, report.HardwareRuntime.EvidenceClass);
            Assert.Equal(PortableHostEligibilities.Eligible, report.HardwareRuntime.HostEligibility);
            Assert.Equal(0.0, report.Quality.WordErrorRate);

            string manifestPath = Path.Join(tempDir, "manifest.json");
            File.WriteAllText(
                manifestPath,
                """
                {
                  "schema_version": 2,
                  "models": [
                    {
                      "model_id": "apple/speech-analyzer",
                      "task": "asr",
                      "engine_family": "speech-analyzer",
                      "tier": "balanced",
                      "lane": "experimental",
                      "license": "unknown",
                      "commercial_allowed": false,
                      "redistribution_allowed": false,
                      "requires_attribution": false,
                      "requires_user_consent": false,
                      "voice_cloning": false,
                      "commercial_use_verified": false,
                      "source_url": "https://developer.apple.com/documentation/speech/speechanalyzer",
                      "revision": "3100.53002.200000",
                      "sha256": "",
                      "aliases": ["speech-analyzer"],
                      "root_path": "apple-speech",
                      "benchmark_entry": "os-asset"
                    }
                  ]
                }
                """);
            BundledModelManifestRegistry manifest = BundledModelManifestRegistry.Load(manifestPath);

            CatalogCompatibilityMatrix matrix = CatalogMatrixGenerator.Generate(manifest, [report]);
            CatalogMatrixRow row = Assert.Single(matrix.Rows);
            Assert.Equal(RuntimeBackendIds.AppleNative, row.BackendId);
            Assert.NotEqual("Qualified", row.QualificationStatus);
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
    public async Task PortableAsrBenchmarkRunner_AppleNativeBackend_FailsEmptyTranscriptWithoutWavMetadata()
    {
        string tempDir = Path.Join(Path.GetTempPath(), $"trackdub-apple-bench-{Guid.NewGuid():N}");
        Directory.CreateDirectory(tempDir);
        try
        {
            string wavPath = Path.Join(tempDir, "invalid.wav");
            await File.WriteAllBytesAsync(wavPath, [0x52, 0x49, 0x46, 0x46], TestContext.Current.CancellationToken);
            var runner = new PortableAsrBenchmarkRunner(
                new WorkingSetPeakMonitorFactory(),
                hostFactory: null,
                appleWorkerClient: new FakeBenchmarkAppleWorker(returnEmptyTranscript: true));

            var options = new PortableAsrBenchmarkOptions
            {
                FixturePath = wavPath,
                OutputPath = Path.Join(tempDir, "out"),
                ModelAlias = AppleWorkerConstants.SpeechAnalyzerEngineFamily,
                BackendId = RuntimeBackendIds.AppleNative,
                RequestedAcceleration = "automatic",
                Profile = "quick",
                WarmRuns = 0,
                Acquire = false,
                SourceLanguage = "en",
            };

            (PortableBenchmarkReport report, _, int exitCode) =
                await runner.RunAsync(options, TextWriter.Null, TestContext.Current.CancellationToken);

            Assert.Equal(1, exitCode);
            Assert.Equal(PortableBenchmarkOutcomes.Failed, report.Outcome);
            Assert.Contains("empty transcript", report.FailureReason, StringComparison.OrdinalIgnoreCase);
        }
        finally
        {
            if (Directory.Exists(tempDir))
            {
                Directory.Delete(tempDir, recursive: true);
            }
        }
    }

    private static byte[] CreateMinimal16kMonoWavBytes()
    {
        // Minimal valid 44-byte WAV header + 0.1s of 16kHz 16-bit mono silence (3200 bytes).
        const int dataSize = 3200;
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

    private sealed class FakeBenchmarkAppleWorker(bool returnEmptyTranscript = false) : IAppleWorkerClient
    {
        public bool IsWorkerAvailable => true;

        public Task<AppleWorkerResponse> ProbeAsync(string? locale = null, string? requestedAcceleration = null, CancellationToken cancellationToken = default) =>
            Task.FromResult(new AppleWorkerResponse(
                Id: "p",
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
                        BundleId: "com.apple.speech.asr.transcription.en",
                        AssetVersion: "3100.53002.200000",
                        AssetSizeBytes: 399_000_000,
                        InstallStatus: "supported",
                        DownloadDurationMs: null,
                        ReservedLocaleCount: 0,
                        MaxReservedLocales: 5,
                        SupportedLocales: ["en_US"],
                        InstalledLocales: [],
                        CompatibleAudioFormats: ["pcm_16000hz_1ch"])),
                Memory: CreateMemory(),
                Acceleration: CreateAccel()));

        public Task<AppleWorkerResponse> AcquireAsync(string locale, int? timeoutSeconds = null, double? maxCacheGb = null, CancellationToken cancellationToken = default) =>
            Task.FromResult(new AppleWorkerResponse(
                Id: "a",
                ProtocolVersion: AppleWorkerConstants.ProtocolVersion,
                WorkerVersion: AppleWorkerConstants.DefaultWorkerVersion,
                BackendId: RuntimeBackendIds.AppleNative,
                Ok: true,
                Acquire: new AppleAcquirePayload(
                    Acquired: true,
                    Locale: locale,
                    EngineFamily: AppleWorkerConstants.SpeechAnalyzerEngineFamily,
                    Asset: new AppleSpeechAssetMetadata(
                        BundleId: "com.apple.speech.asr.transcription.en",
                        AssetVersion: "3100.53002.200000",
                        AssetSizeBytes: 399_000_000,
                        InstallStatus: "installed",
                        DownloadDurationMs: 2500.0,
                        ReservedLocaleCount: 1,
                        MaxReservedLocales: 5,
                        SupportedLocales: ["en_US"],
                        InstalledLocales: ["en_US"],
                        CompatibleAudioFormats: ["pcm_16000hz_1ch"])),
                Memory: CreateMemory(),
                Acceleration: CreateAccel()));

        public Task<AppleWorkerResponse> TranscribeAsync(
            string audioPath,
            string locale,
            string? requestedAcceleration = null,
            bool includeVolatileResults = true,
            bool failOnEmptyFinal = true,
            int? timeoutSeconds = null,
            CancellationToken cancellationToken = default) =>
            Task.FromResult(new AppleWorkerResponse(
                Id: "t",
                ProtocolVersion: AppleWorkerConstants.ProtocolVersion,
                WorkerVersion: AppleWorkerConstants.DefaultWorkerVersion,
                BackendId: RuntimeBackendIds.AppleNative,
                Ok: true,
                Transcribe: new AppleTranscribePayload(
                    Locale: locale,
                    AudioDurationSeconds: 0.1,
                    AudioSampleRateHz: 16000,
                    AudioChannels: 1,
                    PrepareToAnalyzeMs: 35.0,
                    AnalyzeSequenceMs: 5.0,
                    FinalizeMs: 120.0,
                    TotalInferenceMs: 125.0,
                    FinalSegments: returnEmptyTranscript
                        ? []
                        : [new AppleTranscriptSegmentPayload(0.0, 0.1, "The train leaves at noon.", IsFinal: true, AlternativeCount: 1)],
                    VolatileSegments: [],
                    FullText: returnEmptyTranscript ? string.Empty : "The train leaves at noon.",
                    Cancelled: false),
                Memory: CreateMemory(),
                Acceleration: CreateAccel()));

        private static AppleWorkerMemorySnapshot CreateMemory() =>
            new(
                ClientRssBytes: 13_860_864,
                ClientPhysicalFootprintBytes: 14_000_000,
                SystemUmaTotalBytes: 17_179_869_184,
                SystemUmaAvailableBytes: 8_000_000_000,
                SystemUmaWiredBytes: 2_000_000_000,
                SystemUmaActiveBytes: 4_000_000_000,
                MeasurementScope: "worker_process_and_system_uma_excluding_xpc",
                SamplingIntervalMs: 25,
                UnavailableTelemetry: [AppleWorkerConstants.XpcServiceName]);

        private static AppleWorkerAccelerationEvidence CreateAccel() =>
            new(
                Requested: "automatic",
                Planned: "ane_and_bnns_asset_metadata",
                Verified: null,
                VerificationLevel: RuntimeExecutionVerificationLevels.AssetMetadataOnly,
                Detail: "Asset metadata only; runtime dispatch is unverified.");
    }
}
