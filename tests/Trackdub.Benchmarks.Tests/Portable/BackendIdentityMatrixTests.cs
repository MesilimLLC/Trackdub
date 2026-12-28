using System.Text.Json;
using System.Text.Json.Nodes;
using Trackdub.Benchmarks.Portable;
using Trackdub.Domain;
using Trackdub.Inference.Runtime.ModelManifest;

namespace Trackdub.Benchmarks.Tests.Portable;

public sealed class BackendIdentityMatrixTests
{
    [Fact]
    public void CatalogMatrix_IncludesNonCatalogNativeReportsWithoutAddingThemToCatalogCounts()
    {
        using var tempDir = new TempDir();
        BundledModelManifestRegistry manifest = CreateSingleModelManifest(tempDir.Path, "test/catalog", "asr", "catalog-family");
        PortableBenchmarkReport native = CreateReport(
            modelId: "apple/speechanalyzer", stage: "asr", family: "speech-analyzer",
            backendId: RuntimeBackendIds.AppleNative, requestedProvider: "automatic", actualProvider: "automatic",
            requestedAcceleration: "automatic", plannedAcceleration: null, verifiedAcceleration: null,
            verificationLevel: ExecutionVerificationLevels.CompilePlanOnly, medianMs: 219);
        PortableBenchmarkReport nativeGpu = native with
        {
            ReportId = Guid.NewGuid(),
            HardwareRuntime = native.HardwareRuntime with { RequestedAcceleration = "gpu" },
        };

        CatalogCompatibilityMatrix matrix = CatalogMatrixGenerator.Generate(manifest, [native, nativeGpu]);

        Assert.Equal(1, matrix.TotalCatalogModels);
        Assert.Equal(2, matrix.RawReportsLoaded);
        Assert.Single(matrix.Rows, row => row.ModelId == "test/catalog" && row.QualificationStatus == CatalogQualificationStatuses.Untested);
        Assert.All(matrix.Rows.Where(row => row.ModelId == "test/catalog"), row => Assert.False(row.ReportOnly));
        CatalogMatrixRow[] nativeRows = matrix.Rows.Where(row => row.ModelId == "apple/speechanalyzer").ToArray();
        Assert.Equal(2, nativeRows.Length);
        Assert.All(nativeRows, row =>
        {
            Assert.Equal("asr", row.Stage);
            Assert.Equal("speech-analyzer", row.Family);
            // The report claims MIT / commercial / redistributable, but with no manifest entry
            // those claims are unverified and must not reach the matrix.
            Assert.Equal("unknown", row.License);
            Assert.False(row.CommercialAllowed);
            Assert.False(row.RedistributionAllowed);
            Assert.True(row.ReportOnly);
            Assert.Contains("Report-only", row.Notes, StringComparison.Ordinal);
            Assert.Equal(RuntimeBackendIds.AppleNative, row.BackendId);
            Assert.Null(row.VerifiedAcceleration);
        });
        Assert.Contains("apple/speechanalyzer", CatalogMatrixGenerator.RenderMarkdown(matrix), StringComparison.Ordinal);
    }

    [Fact]
    public void CatalogMatrix_DoesNotQualifyNativeAneOrGpuWithoutRuntimeEvidence()
    {
        using var tempDir = new TempDir();
        BundledModelManifestRegistry manifest = CreateSingleModelManifest(tempDir.Path, "test/apple-diarizer", "diarization", "fluid-audio");

        PortableBenchmarkReport cpuBaseline = CreateReport(
            modelId: "test/apple-diarizer",
            stage: "diarization",
            family: "fluid-audio",
            backendId: RuntimeBackendIds.AppleNative,
            requestedProvider: "cpu",
            actualProvider: "cpu",
            requestedAcceleration: "cpu",
            plannedAcceleration: "cpu",
            verifiedAcceleration: "cpu",
            verificationLevel: ExecutionVerificationLevels.RuntimeAttested,
            medianMs: 400);

        PortableBenchmarkReport compilePlanOnly = CreateReport(
            modelId: "test/apple-diarizer",
            stage: "diarization",
            family: "fluid-audio",
            backendId: RuntimeBackendIds.AppleNative,
            requestedProvider: "coreml",
            actualProvider: "coreml",
            requestedAcceleration: "automatic",
            plannedAcceleration: "gpu",
            verifiedAcceleration: null,
            verificationLevel: ExecutionVerificationLevels.CompilePlanOnly,
            medianMs: 70,
            sharedUmaBytes: 166_265_672);

        PortableBenchmarkReport assetOnly = CreateReport(
            modelId: "test/apple-diarizer",
            stage: "diarization",
            family: "fluid-audio",
            backendId: RuntimeBackendIds.AppleNative,
            requestedProvider: "ane",
            actualProvider: "ane",
            requestedAcceleration: "ane",
            plannedAcceleration: "ane",
            verifiedAcceleration: null,
            verificationLevel: ExecutionVerificationLevels.AssetMetadataOnly,
            medianMs: 65,
            sharedUmaBytes: 133_415_704);

        CatalogCompatibilityMatrix matrix = CatalogMatrixGenerator.Generate(
            manifest,
            [cpuBaseline, compilePlanOnly, assetOnly]);

        CatalogMatrixRow gpuPlanRow = Assert.Single(matrix.Rows, r => r.RequestedProvider == "coreml");
        Assert.Equal(CatalogQualificationStatuses.Preliminary, gpuPlanRow.QualificationStatus);
        Assert.Equal(RuntimeBackendIds.AppleNative, gpuPlanRow.BackendId);
        Assert.Equal("gpu", gpuPlanRow.PlannedAcceleration);
        Assert.Null(gpuPlanRow.VerifiedAcceleration);
        Assert.Equal(166_265_672, gpuPlanRow.SharedUmaMemoryBytes);
        Assert.Null(gpuPlanRow.PeakGpuDedicatedBytes);

        CatalogMatrixRow aneAssetRow = Assert.Single(matrix.Rows, r => r.RequestedProvider == "ane");
        Assert.Equal(CatalogQualificationStatuses.Preliminary, aneAssetRow.QualificationStatus);
        Assert.Null(aneAssetRow.VerifiedAcceleration);
    }

    [Fact]
    public void CatalogMatrix_BackendAwareJoinKeysDoNotCollapseAppleNativeAndOrtCoreMl()
    {
        using var tempDir = new TempDir();
        BundledModelManifestRegistry manifest = CreateSingleModelManifest(tempDir.Path, "test/shared-model", "diarization", "sortformer");

        PortableBenchmarkReport ortCoreMl = CreateReport(
            modelId: "test/shared-model",
            stage: "diarization",
            family: "sortformer",
            backendId: RuntimeBackendIds.Onnx,
            requestedProvider: "coreml",
            actualProvider: "coreml",
            requestedAcceleration: "gpu",
            plannedAcceleration: "gpu",
            verifiedAcceleration: null,
            verificationLevel: ExecutionVerificationLevels.SelectedProviderOnly,
            medianMs: 200);

        PortableBenchmarkReport appleNativeCoreMl = CreateReport(
            modelId: "test/shared-model",
            stage: "diarization",
            family: "sortformer",
            backendId: RuntimeBackendIds.AppleNative,
            requestedProvider: "coreml",
            actualProvider: "coreml",
            requestedAcceleration: "automatic",
            plannedAcceleration: "gpu",
            verifiedAcceleration: null,
            verificationLevel: ExecutionVerificationLevels.CompilePlanOnly,
            medianMs: 70);

        CatalogCompatibilityMatrix matrix = CatalogMatrixGenerator.Generate(
            manifest,
            [ortCoreMl, appleNativeCoreMl]);

        Assert.Equal(2, matrix.Rows.Count);
        Assert.Contains(matrix.Rows, r => r.BackendId == RuntimeBackendIds.Onnx && r.MedianMs == 200);
        Assert.Contains(matrix.Rows, r => r.BackendId == RuntimeBackendIds.AppleNative && r.MedianMs == 70);

        string markdown = CatalogMatrixGenerator.RenderMarkdown(matrix);
        Assert.Contains("| Backend |", markdown, StringComparison.Ordinal);
        Assert.Contains("| onnx |", markdown, StringComparison.Ordinal);
        Assert.Contains("| apple-native |", markdown, StringComparison.Ordinal);
    }

    [Fact]
    public void CatalogMatrix_RejectsDeviceNotEligible_HostedCpuBaseline_CpuVerifiedNative_AndSeparatesNativeAccelerationRoutes()
    {
        using var tempDir = new TempDir();
        BundledModelManifestRegistry manifest = CreateSingleModelManifest(tempDir.Path, "test/apple-diarizer", "diarization", "fluid-audio");

        // Hosted/unverified CPU baseline must NOT qualify an accelerator run.
        PortableBenchmarkReport unverifiedCpuBaseline = CreateReport(
            modelId: "test/apple-diarizer",
            stage: "diarization",
            family: "fluid-audio",
            backendId: RuntimeBackendIds.AppleNative,
            requestedProvider: "cpu",
            actualProvider: "cpu",
            requestedAcceleration: "cpu",
            plannedAcceleration: "cpu",
            verifiedAcceleration: "cpu",
            verificationLevel: ExecutionVerificationLevels.RuntimeAttested,
            medianMs: 400,
            hostEligibility: PortableHostEligibilities.Unverified);

        PortableBenchmarkReport gpuRoute = CreateReport(
            modelId: "test/apple-diarizer",
            stage: "diarization",
            family: "fluid-audio",
            backendId: RuntimeBackendIds.AppleNative,
            requestedProvider: "coreml",
            actualProvider: "coreml",
            requestedAcceleration: "gpu",
            plannedAcceleration: "gpu",
            verifiedAcceleration: "gpu",
            verificationLevel: ExecutionVerificationLevels.RuntimeAttested,
            medianMs: 80);

        PortableBenchmarkReport automaticCpuVerified = CreateReport(
            modelId: "test/apple-diarizer",
            stage: "diarization",
            family: "fluid-audio",
            backendId: RuntimeBackendIds.AppleNative,
            requestedProvider: "coreml",
            actualProvider: "coreml",
            requestedAcceleration: "automatic",
            plannedAcceleration: "gpu",
            verifiedAcceleration: "cpu",
            verificationLevel: ExecutionVerificationLevels.RuntimeAttested,
            medianMs: 250);

        PortableBenchmarkReport ineligibleHost = CreateReport(
            modelId: "test/apple-diarizer",
            stage: "diarization",
            family: "fluid-audio",
            backendId: RuntimeBackendIds.AppleNative,
            requestedProvider: "ane",
            actualProvider: "ane",
            requestedAcceleration: "ane",
            plannedAcceleration: "ane",
            verifiedAcceleration: "ane",
            verificationLevel: ExecutionVerificationLevels.RuntimeAttested,
            medianMs: 60,
            hostEligibility: PortableHostEligibilities.DeviceNotEligible);

        CatalogCompatibilityMatrix matrix = CatalogMatrixGenerator.Generate(
            manifest,
            [unverifiedCpuBaseline, gpuRoute, automaticCpuVerified, ineligibleHost]);

        // Separate rows for coreml+gpu and coreml+automatic (must not collapse).
        CatalogMatrixRow gpuRow = Assert.Single(matrix.Rows, r => r.RequestedProvider == "coreml" && r.RequestedAcceleration == "gpu");
        Assert.Equal(CatalogQualificationStatuses.Preliminary, gpuRow.QualificationStatus);
        Assert.Null(gpuRow.SpeedupVsCpuBaseline);

        CatalogMatrixRow autoRow = Assert.Single(matrix.Rows, r => r.RequestedProvider == "coreml" && r.RequestedAcceleration == "automatic");
        Assert.Equal(CatalogQualificationStatuses.Preliminary, autoRow.QualificationStatus);
        Assert.Contains("VerifiedAcceleration=cpu", autoRow.Notes ?? string.Empty, StringComparison.Ordinal);

        CatalogMatrixRow ineligibleRow = Assert.Single(matrix.Rows, r => r.RequestedProvider == "ane");
        Assert.Equal(CatalogQualificationStatuses.Disqualified, ineligibleRow.QualificationStatus);
        Assert.Contains("DeviceNotEligible", ineligibleRow.Notes ?? string.Empty, StringComparison.Ordinal);
    }

    [Fact]
    public void LegacySchemaV1Report_DefaultsBackendIdToOnnxAndKeepsUnavailableFieldsNull()
    {
        PortableBenchmarkReport report = CreateReport(
            modelId: "test/legacy",
            stage: "asr",
            family: "whisper-onnx",
            backendId: RuntimeBackendIds.Onnx,
            requestedProvider: "cpu",
            actualProvider: "cpu",
            requestedAcceleration: null,
            plannedAcceleration: null,
            verifiedAcceleration: null,
            verificationLevel: ExecutionVerificationLevels.SelectedProviderOnly,
            medianMs: 120);

        JsonObject root = JsonNode.Parse(JsonSerializer.Serialize(report, PortableBenchmarkJson.Options))!.AsObject();
        JsonObject hardwareRuntime = root["hardwareRuntime"]!.AsObject();
        Assert.True(hardwareRuntime.Remove("backendId"));
        string json = root.ToJsonString(PortableBenchmarkJson.Options);
        Assert.DoesNotContain("\"backendId\"", json, StringComparison.OrdinalIgnoreCase);

        PortableBenchmarkReport? deserialized = JsonSerializer.Deserialize<PortableBenchmarkReport>(json, PortableBenchmarkJson.Options);
        Assert.NotNull(deserialized);
        Assert.Equal(RuntimeBackendIds.Onnx, deserialized.HardwareRuntime.BackendId);
        Assert.Null(deserialized.HardwareRuntime.BackendVersion);
        Assert.Null(deserialized.HardwareRuntime.VerifiedAcceleration);
        Assert.Null(deserialized.Memory.AuxiliaryProcessMemoryBytes);
        Assert.Null(deserialized.Memory.SystemUmaTotalBytes);
    }

    private static PortableBenchmarkReport CreateReport(
        string modelId,
        string stage,
        string family,
        string backendId,
        string requestedProvider,
        string actualProvider,
        string? requestedAcceleration,
        string? plannedAcceleration,
        string? verifiedAcceleration,
        string verificationLevel,
        double medianMs,
        long? sharedUmaBytes = null,
        string hostEligibility = PortableHostEligibilities.Eligible) =>
        new()
        {
            ReportId = Guid.NewGuid(),
            TimestampUtc = DateTimeOffset.UtcNow,
            Mode = "full",
            Outcome = PortableBenchmarkOutcomes.Pass,
            ModelIdentity = new PortableModelIdentity
            {
                Stage = stage,
                Family = family,
                ModelId = modelId,
                ModelAlias = family,
                Revision = "main",
                Variant = "default",
                Format = backendId == RuntimeBackendIds.AppleNative ? "coreml" : "onnx",
                ProvenanceUrl = "https://example.invalid/model",
                License = "MIT",
                CommercialAllowed = true,
                RedistributionAllowed = true,
            },
            HardwareRuntime = new PortableHardwareRuntime
            {
                CpuModel = "Apple M1",
                HostId = "trackdub-mac-bench-m1",
                LogicalProcessors = 8,
                TotalSystemRamMb = 16384,
                OsDescription = "macOS 27.3",
                OsPlatform = "macos",
                Architecture = "Arm64",
                DotNetVersion = "11.0.100",
                BackendId = backendId,
                BackendVersion = backendId == RuntimeBackendIds.AppleNative ? "worker-1.0" : null,
                RequestedProvider = requestedProvider,
                ActualProvider = actualProvider,
                RequestedAcceleration = requestedAcceleration,
                PlannedAcceleration = plannedAcceleration,
                VerifiedAcceleration = verifiedAcceleration,
                ExecutionVerificationLevel = verificationLevel,
                EvidenceClass = PortableEvidenceClasses.HardwareQualification,
                HostEligibility = hostEligibility,
                FallbackOccurred = false,
            },
            FixtureIdentity = new PortableFixtureIdentity
            {
                FixtureId = "test-fixture",
                FileName = "sample.wav",
                Sha256 = new string('a', 64),
            },
            Memory = new PortableMemoryEvidence
            {
                PeakWorkingSetBytes = 128_000_000,
                PeakGpuDedicatedBytes = null,
                SharedUmaMemoryBytes = sharedUmaBytes,
                MeasurementScope = PortableMemoryMeasurementScopes.ProcessAndSystemUma,
                SamplingIntervalMs = 50,
                UnavailableTelemetry = ["localspeechrecognition.xpc"],
            },
            Performance = new PortablePerformanceEvidence
            {
                CacheMode = "warm",
                Summary = new PortableLatencySummary
                {
                    WarmSampleCount = 10,
                    ColdMs = medianMs * 2,
                    MedianMs = medianMs,
                    MinMs = medianMs * 0.9,
                    MaxMs = medianMs * 1.1,
                    MeanMs = medianMs,
                    P50Ms = medianMs,
                    P95Ms = medianMs * 1.05,
                    Rtf = 0.05,
                    SuccessCount = 10,
                    ErrorCount = 0,
                },
            },
            Quality = new PortableQualityEvidence(),
        };

    private static BundledModelManifestRegistry CreateSingleModelManifest(
        string directory,
        string modelId,
        string task,
        string engineFamily)
    {
        string manifestPath = Path.Join(directory, "manifest.json");
        string json = $$"""
            {
              "schema_version": 2,
              "models": [
                {
                  "model_id": "{{modelId}}",
                  "task": "{{task}}",
                  "engine_family": "{{engineFamily}}",
                  "tier": "balanced",
                  "lane": "commercial",
                  "license": "mit",
                  "commercial_allowed": true,
                  "redistribution_allowed": true,
                  "requires_attribution": false,
                  "requires_user_consent": false,
                  "voice_cloning": false,
                  "commercial_use_verified": true,
                  "source_url": "https://example.invalid/model",
                  "revision": "main",
                  "sha256": "{{new string('e', 64)}}",
                  "aliases": ["{{engineFamily}}"],
                  "root_path": "m",
                  "benchmark_entry": "model.onnx",
                  "download_files": ["model.onnx"]
                }
              ]
            }
            """;
        File.WriteAllText(manifestPath, json);
        return BundledModelManifestRegistry.Load(manifestPath);
    }

    private sealed class TempDir : IDisposable
    {
        public string Path { get; } = Directory.CreateTempSubdirectory("trackdub-backend-identity-").FullName;

        public void Dispose()
        {
            if (Directory.Exists(Path))
            {
                Directory.Delete(Path, recursive: true);
            }
        }
    }
}
