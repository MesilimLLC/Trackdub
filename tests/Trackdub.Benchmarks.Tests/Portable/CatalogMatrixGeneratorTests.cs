using Trackdub.Benchmarks.Portable;
using Trackdub.Inference.Runtime.ModelManifest;

namespace Trackdub.Benchmarks.Tests.Portable;

public sealed class CatalogMatrixGeneratorTests
{
    [Fact]
    public void Generate_DynamicallyDiscoversCatalogAndClassifiesReports()
    {
        Assert.True(BundledModelManifestRegistry.TryLoadDefault(out BundledModelManifestRegistry? registry, out string? error), error);
        Assert.NotNull(registry);

        BundledModelManifestEntry asrEntry = registry.Entries.First(e => e.Task == "asr");
        const string fixtureSha = "16352ac5560f521531351ab44febc794b9f937e73b10725b0306cf5c6addf5a7";

        PortableBenchmarkReport cpuFull = MakeReport(asrEntry, "full", "cpu", "cpu", PortableBenchmarkOutcomes.Pass, false, 1000.0, fixtureSha, wer: 0.04, warmSampleCount: 10);
        PortableBenchmarkReport gpuSmoke = MakeReport(asrEntry, "smoke", "cuda", "cuda", PortableBenchmarkOutcomes.Pass, false, 200.0, fixtureSha, gpuModel: "NVIDIA L4", gpuDriver: "570.124");
        PortableBenchmarkReport fallback = MakeReport(asrEntry, "quick", "directml", "cpu", PortableBenchmarkOutcomes.UnintendedFallback, true, 900.0, fixtureSha, gpuModel: "NVIDIA L4", gpuDriver: "570.124");

        CatalogCompatibilityMatrix matrix = CatalogMatrixGenerator.Generate(registry, [cpuFull, gpuSmoke, fallback]);

        Assert.Equal(registry.Entries.Count, matrix.TotalCatalogModels);
        Assert.Equal(3, matrix.RawReportsLoaded);
        Assert.Contains(matrix.Rows, r => r.QualificationStatus == CatalogQualificationStatuses.Untested);

        CatalogMatrixRow cpuRow = Assert.Single(matrix.Rows, r => r.ModelId == asrEntry.ModelId && r.RequestedProvider == "cpu");
        Assert.Equal(CatalogQualificationStatuses.Qualified, cpuRow.QualificationStatus);
        Assert.Equal(1.0, cpuRow.SpeedupVsCpuBaseline);

        CatalogMatrixRow smokeRow = Assert.Single(matrix.Rows, r => r.ModelId == asrEntry.ModelId && r.RequestedProvider == "cuda");
        Assert.Equal(CatalogQualificationStatuses.SmokeOnly, smokeRow.QualificationStatus);
        Assert.Null(smokeRow.SpeedupVsCpuBaseline);

        CatalogMatrixRow fallbackRow = Assert.Single(matrix.Rows, r => r.ModelId == asrEntry.ModelId && r.RequestedProvider == "directml");
        Assert.Equal(CatalogQualificationStatuses.Disqualified, fallbackRow.QualificationStatus);

        string md = CatalogMatrixGenerator.RenderMarkdown(matrix);
        Assert.Contains("# Trackdub Model Compatibility Matrix", md, StringComparison.Ordinal);
        Assert.Contains("| GPU | Driver |", md, StringComparison.Ordinal);
        Assert.Contains("SmokeOnly", md, StringComparison.Ordinal);
        Assert.Contains("Disqualified", md, StringComparison.Ordinal);
        Assert.Contains("Untested", md, StringComparison.Ordinal);
    }

    [Fact]
    public void Generate_PreservesCatalogEntriesWithSameModelIdAndDifferentRoots()
    {
        string tempRoot = Path.Join(Path.GetTempPath(), "trackdub-catalog-roots", Guid.NewGuid().ToString("N"));
        string firstModelRoot = Path.Join(tempRoot, "models", "whisper-tiny");
        string secondModelRoot = Path.Join(tempRoot, "models", "whisper-tiny-onnx");
        string manifestPath = Path.Join(tempRoot, "bundled-models.manifest.json");

        Directory.CreateDirectory(firstModelRoot);
        Directory.CreateDirectory(secondModelRoot);
        File.WriteAllText(
            manifestPath,
            """
            {
              "models": [
                {
                  "model_id": "onnx-community/whisper-tiny",
                  "task": "asr",
                  "engine_family": "whisper-onnx",
                  "capabilities": [ "asr" ],
                  "language_coverage": { "source_languages": [ "auto" ] },
                  "tier": "fast",
                  "license": "Apache-2.0",
                  "commercial_allowed": true,
                  "redistribution_allowed": true,
                  "requires_attribution": false,
                  "requires_user_consent": false,
                  "voice_cloning": false,
                  "commercial_use_verified": true,
                  "source_url": "https://huggingface.co/onnx-community/whisper-tiny",
                  "revision": "base",
                  "sha256": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
                  "aliases": [ "whisper-tiny-root-one" ],
                  "root_path": "models/whisper-tiny",
                  "benchmark_entry": "onnx/encoder_model.onnx",
                  "variants": [
                    { "alias": "default", "entry_path": "onnx/encoder_model.onnx" }
                  ]
                },
                {
                  "model_id": "onnx-community/whisper-tiny",
                  "task": "asr",
                  "engine_family": "whisper-onnx",
                  "capabilities": [ "asr" ],
                  "language_coverage": { "source_languages": [ "auto" ] },
                  "tier": "fast",
                  "license": "Apache-2.0",
                  "commercial_allowed": true,
                  "redistribution_allowed": true,
                  "requires_attribution": false,
                  "requires_user_consent": false,
                  "voice_cloning": false,
                  "commercial_use_verified": true,
                  "source_url": "https://huggingface.co/onnx-community/whisper-tiny",
                  "revision": "base",
                  "sha256": "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
                  "aliases": [ "whisper-tiny-root-two" ],
                  "root_path": "models/whisper-tiny-onnx",
                  "benchmark_entry": "onnx/encoder_model.onnx",
                  "variants": [
                    { "alias": "default", "entry_path": "onnx/encoder_model.onnx" }
                  ]
                }
              ]
            }
            """);

        try
        {
            BundledModelManifestRegistry registry = BundledModelManifestRegistry.Load(manifestPath);
            Assert.Equal(2, registry.Entries.Count);

            CatalogCompatibilityMatrix withoutReports = CatalogMatrixGenerator.Generate(registry, []);
            List<CatalogMatrixRow> catalogRows = withoutReports.Rows
                .Where(row => row.ModelId == "onnx-community/whisper-tiny")
                .ToList();
            Assert.Equal(2, catalogRows.Count);
            Assert.Contains(catalogRows, row => row.ModelAlias == "whisper-tiny-root-one");
            Assert.Contains(catalogRows, row => row.ModelAlias == "whisper-tiny-root-two");

            PortableBenchmarkReport catalogReport = MakeReport(
                registry.Entries[0], "full", "cpu", "cpu", PortableBenchmarkOutcomes.Pass, false, 1000.0, "fixture");
            PortableBenchmarkReport reportOnly = catalogReport with
            {
                ReportId = Guid.NewGuid(),
                ModelIdentity = catalogReport.ModelIdentity with
                {
                    ModelId = "apple/speechanalyzer",
                    ModelAlias = "apple-speechanalyzer",
                    Family = "apple-native",
                },
            };

            CatalogCompatibilityMatrix withReports = CatalogMatrixGenerator.Generate(registry, [catalogReport, reportOnly]);
            Assert.Equal(
                2,
                withReports.Rows.Count(row =>
                    row.ModelId == "onnx-community/whisper-tiny" && row.RequestedProvider == "cpu"));
            Assert.Contains(withReports.Rows, row => row.ModelId == "apple/speechanalyzer");
        }
        finally
        {
            if (Directory.Exists(tempRoot))
            {
                Directory.Delete(tempRoot, recursive: true);
            }
        }
    }

    [Fact]
    public void RenderMarkdown_EscapesPipesInFreeTextCells()
    {
        var matrix = new CatalogCompatibilityMatrix
        {
            GeneratedAtUtc = DateTimeOffset.UnixEpoch,
            TotalCatalogModels = 0,
            TotalCatalogStages = 0,
            RawReportsLoaded = 1,
            SkippedMalformedFiles = 0,
            ModelsByStage = new Dictionary<string, int>(),
            Rows =
            [
                new CatalogMatrixRow
                {
                    Stage = "asr|stage",
                    Family = "apple-native",
                    ModelId = "report|only",
                    ModelAlias = "report-only",
                    Revision = "main",
                    Variant = "fp16|optimized",
                    CommercialAllowed = true,
                    RedistributionAllowed = true,
                    BackendId = "coreml|native",
                    OsPlatform = "macOS|Apple",
                    CpuModel = "Apple M1|Pro",
                    GpuModel = "Apple GPU|Metal",
                    GpuDriverVersion = "unknown|driver",
                    RequestedProvider = "apple|coreml",
                    ActualProvider = "coreml|native",
                    QualificationStatus = "Preliminary|review",
                    QualityStatus = "Pass|gold",
                    Mode = "full|native",
                },
            ],
        };

        string markdown = CatalogMatrixGenerator.RenderMarkdown(matrix);
        Assert.Contains(
            "| asr\\|stage | `report\\|only` | fp16\\|optimized | coreml\\|native | macOS\\|Apple | Apple M1\\|Pro | Apple GPU\\|Metal | unknown\\|driver | apple\\|coreml → coreml\\|native | Preliminary\\|review | Pass\\|gold | full\\|native | null | null | null | null | null | null | null | null |",
            markdown,
            StringComparison.Ordinal);
    }

    [Fact]
    public void Generate_SeparatesRowsByGpuModelAndDriverVersion()
    {
        Assert.True(BundledModelManifestRegistry.TryLoadDefault(out BundledModelManifestRegistry? registry, out string? error), error);
        Assert.NotNull(registry);

        BundledModelManifestEntry asrEntry = registry.Entries.First(e => e.Task == "asr");
        const string fixtureSha = "16352ac5560f521531351ab44febc794b9f937e73b10725b0306cf5c6addf5a7";

        PortableBenchmarkReport l4 = MakeReport(asrEntry, "quick", "cuda", "cuda", PortableBenchmarkOutcomes.Pass, false, 200.0, fixtureSha, gpuModel: "NVIDIA L4", gpuDriver: "570.124", wer: 0.04);
        PortableBenchmarkReport rtx5070 = MakeReport(asrEntry, "quick", "cuda", "cuda", PortableBenchmarkOutcomes.Pass, false, 150.0, fixtureSha, gpuModel: "NVIDIA GeForce RTX 5070", gpuDriver: "570.124", wer: 0.04);
        PortableBenchmarkReport l4NewDriver = MakeReport(asrEntry, "quick", "cuda", "cuda", PortableBenchmarkOutcomes.Pass, false, 180.0, fixtureSha, gpuModel: "NVIDIA L4", gpuDriver: "575.001", wer: 0.04);

        CatalogCompatibilityMatrix matrix = CatalogMatrixGenerator.Generate(registry, [l4, rtx5070, l4NewDriver]);

        List<CatalogMatrixRow> cudaRows = matrix.Rows
            .Where(r => r.ModelId == asrEntry.ModelId && r.RequestedProvider == "cuda")
            .ToList();
        Assert.Equal(3, cudaRows.Count);
        Assert.Contains(cudaRows, r => r.GpuModel == "NVIDIA L4" && r.GpuDriverVersion == "570.124");
        Assert.Contains(cudaRows, r => r.GpuModel == "NVIDIA L4" && r.GpuDriverVersion == "575.001");
        Assert.Contains(cudaRows, r => r.GpuModel == "NVIDIA GeForce RTX 5070" && r.GpuDriverVersion == "570.124");
    }

    [Fact]
    public void Generate_KeepsQuickAndSelectedProviderOnlyPreliminary()
    {
        Assert.True(BundledModelManifestRegistry.TryLoadDefault(out BundledModelManifestRegistry? registry, out string? error), error);
        Assert.NotNull(registry);

        BundledModelManifestEntry asrEntry = registry.Entries.First(e => e.Task == "asr");
        const string fixtureSha = "16352ac5560f521531351ab44febc794b9f937e73b10725b0306cf5c6addf5a7";

        PortableBenchmarkReport cpuFull = MakeReport(asrEntry, "full", "cpu", "cpu", PortableBenchmarkOutcomes.Pass, false, 1000.0, fixtureSha, wer: 0.04, warmSampleCount: 10, hostId: "host-a");
        PortableBenchmarkReport cpuQuick = MakeReport(asrEntry, "quick", "cpu", "cpu", PortableBenchmarkOutcomes.Pass, false, 980.0, fixtureSha, wer: 0.04, warmSampleCount: 3, hostId: "host-b");
        PortableBenchmarkReport gpuSelectedOnly = MakeReport(asrEntry, "full", "cuda", "cuda", PortableBenchmarkOutcomes.Pass, false, 200.0, fixtureSha, gpuModel: "NVIDIA L4", gpuDriver: "570.124", wer: 0.04, warmSampleCount: 10, hostId: "host-a", verificationLevel: "SelectedProviderOnly");
        PortableBenchmarkReport gpuPerOpVerified = MakeReport(asrEntry, "full", "tensorrt", "tensorrt", PortableBenchmarkOutcomes.Pass, false, 150.0, fixtureSha, gpuModel: "NVIDIA L4", gpuDriver: "570.124", wer: 0.04, warmSampleCount: 10, hostId: "host-a", verificationLevel: "PerOperatorPartitionVerified");

        CatalogCompatibilityMatrix matrix = CatalogMatrixGenerator.Generate(registry, [cpuFull, cpuQuick, gpuSelectedOnly, gpuPerOpVerified]);

        CatalogMatrixRow cpuQuickRow = Assert.Single(matrix.Rows, r => r.ModelId == asrEntry.ModelId && r.HostId == "host-b");
        Assert.Equal(CatalogQualificationStatuses.Preliminary, cpuQuickRow.QualificationStatus);
        Assert.Contains("Screening evidence", cpuQuickRow.Notes, StringComparison.OrdinalIgnoreCase);

        CatalogMatrixRow selectedOnlyRow = Assert.Single(matrix.Rows, r => r.ModelId == asrEntry.ModelId && r.RequestedProvider == "cuda");
        Assert.Equal(CatalogQualificationStatuses.Preliminary, selectedOnlyRow.QualificationStatus);
        Assert.Contains("SelectedProvider only", selectedOnlyRow.Notes, StringComparison.OrdinalIgnoreCase);
        Assert.Equal(5.0, selectedOnlyRow.SpeedupVsCpuBaseline);

        CatalogMatrixRow verifiedRow = Assert.Single(matrix.Rows, r => r.ModelId == asrEntry.ModelId && r.RequestedProvider == "tensorrt");
        Assert.Equal(CatalogQualificationStatuses.Qualified, verifiedRow.QualificationStatus);
    }

    [Fact]
    public void Generate_DoesNotGuessFirstDiscreteGpuOrCrossMatchHosts()
    {
        Assert.True(BundledModelManifestRegistry.TryLoadDefault(out BundledModelManifestRegistry? registry, out string? error), error);
        Assert.NotNull(registry);

        BundledModelManifestEntry asrEntry = registry.Entries.First(e => e.Task == "asr");
        const string fixtureSha = "16352ac5560f521531351ab44febc794b9f937e73b10725b0306cf5c6addf5a7";

        // Mixed dGPU + iGPU where execution explicitly ran on the iGPU
        PortableBenchmarkReport igpuReport = MakeReport(asrEntry, "full", "directml", "directml", PortableBenchmarkOutcomes.Pass, false, 300.0, fixtureSha, wer: 0.04, warmSampleCount: 10, hostId: "host-mixed",
            devices:
            [
                new PortableDeviceRecord { Kind = "DiscreteGpu", DeviceIndex = 0, Name = "NVIDIA RTX 5070", Vendor = "NVIDIA", DriverVersion = "570.124", SupportedProviders = ["Cuda", "DirectMl"] },
                new PortableDeviceRecord { Kind = "IntegratedGpu", DeviceIndex = 1, Name = "Intel Arc iGPU", Vendor = "Intel", DriverVersion = "32.0.1", SupportedProviders = ["DirectMl", "OpenVino"] },
            ],
            executionDeviceName: "Intel Arc iGPU",
            executionDeviceKind: "IntegratedGpu",
            executionDeviceIndex: 1,
            verificationLevel: "PerOperatorPartitionVerified");

        // Legacy multi-GPU report with no ExecutionDeviceName -> ambiguous-accelerator (never silently picks first dGPU)
        PortableBenchmarkReport ambiguousReport = MakeReport(asrEntry, "full", "cuda", "cuda", PortableBenchmarkOutcomes.Pass, false, 220.0, fixtureSha, wer: 0.04, warmSampleCount: 10, hostId: "host-multi",
            devices:
            [
                new PortableDeviceRecord { Kind = "DiscreteGpu", DeviceIndex = 0, Name = "NVIDIA L4", Vendor = "NVIDIA", DriverVersion = "570.124", SupportedProviders = ["Cuda"] },
                new PortableDeviceRecord { Kind = "DiscreteGpu", DeviceIndex = 1, Name = "NVIDIA RTX 5070", Vendor = "NVIDIA", DriverVersion = "570.124", SupportedProviders = ["Cuda"] },
            ]);

        // CPU baseline on host-other (same CPU model & OS, different HostId) must NOT match host-mixed
        PortableBenchmarkReport otherHostCpu = MakeReport(asrEntry, "full", "cpu", "cpu", PortableBenchmarkOutcomes.Pass, false, 1000.0, fixtureSha, wer: 0.04, warmSampleCount: 10, hostId: "host-other");

        CatalogCompatibilityMatrix matrix = CatalogMatrixGenerator.Generate(registry, [igpuReport, ambiguousReport, otherHostCpu]);

        CatalogMatrixRow igpuRow = Assert.Single(matrix.Rows, r => r.ModelId == asrEntry.ModelId && r.RequestedProvider == "directml");
        Assert.Equal("Intel Arc iGPU", igpuRow.GpuModel);
        Assert.Equal("IntegratedGpu", igpuRow.ExecutionDeviceKind);
        Assert.Equal(1, igpuRow.ExecutionDeviceIndex);
        Assert.Equal("32.0.1", igpuRow.GpuDriverVersion);
        Assert.Null(igpuRow.SpeedupVsCpuBaseline);
        Assert.Equal(CatalogQualificationStatuses.Preliminary, igpuRow.QualificationStatus);

        CatalogMatrixRow ambiguousRow = Assert.Single(matrix.Rows, r => r.ModelId == asrEntry.ModelId && r.RequestedProvider == "cuda");
        Assert.Equal("ambiguous-accelerator", ambiguousRow.GpuModel);
    }

    [Fact]
    public void Generate_EnforcesBaselineQualityAndApplesToApplesSpeedup()
    {
        Assert.True(BundledModelManifestRegistry.TryLoadDefault(out BundledModelManifestRegistry? registry, out string? error), error);
        Assert.NotNull(registry);

        BundledModelManifestEntry asrEntry = registry.Entries.First(e => e.Task == "asr");
        const string fixtureSha = "16352ac5560f521531351ab44febc794b9f937e73b10725b0306cf5c6addf5a7";

        // 1. Passing GPU full run without same-host CPU baseline -> Preliminary
        PortableBenchmarkReport gpuNoBaseline = MakeReport(asrEntry, "full", "cuda", "cuda", PortableBenchmarkOutcomes.Pass, false, 200.0, fixtureSha, gpuModel: "NVIDIA L4", gpuDriver: "570.124", wer: 0.04, warmSampleCount: 10, verificationLevel: "PerOperatorPartitionVerified");
        CatalogCompatibilityMatrix noBaseMatrix = CatalogMatrixGenerator.Generate(registry, [gpuNoBaseline]);
        CatalogMatrixRow noBaseRow = Assert.Single(noBaseMatrix.Rows, r => r.ModelId == asrEntry.ModelId && r.RequestedProvider == "cuda");
        Assert.Equal(CatalogQualificationStatuses.Preliminary, noBaseRow.QualificationStatus);
        Assert.Null(noBaseRow.SpeedupVsCpuBaseline);

        // 2. Passing ASR full run without WER -> Preliminary
        PortableBenchmarkReport cpuNoWer = MakeReport(asrEntry, "full", "cpu", "cpu", PortableBenchmarkOutcomes.Pass, false, 1000.0, fixtureSha, wer: null, warmSampleCount: 10);
        CatalogCompatibilityMatrix noWerMatrix = CatalogMatrixGenerator.Generate(registry, [cpuNoWer]);
        CatalogMatrixRow noWerRow = Assert.Single(noWerMatrix.Rows, r => r.ModelId == asrEntry.ModelId && r.RequestedProvider == "cpu");
        Assert.Equal(CatalogQualificationStatuses.Preliminary, noWerRow.QualificationStatus);

        // 3. Passing ASR quick run with high WER (> 0.20) -> Disqualified
        PortableBenchmarkReport badWer = MakeReport(asrEntry, "quick", "cpu", "cpu", PortableBenchmarkOutcomes.Pass, false, 1000.0, fixtureSha, wer: 0.39);
        CatalogCompatibilityMatrix badWerMatrix = CatalogMatrixGenerator.Generate(registry, [badWer]);
        CatalogMatrixRow badWerRow = Assert.Single(badWerMatrix.Rows, r => r.ModelId == asrEntry.ModelId && r.RequestedProvider == "cpu");
        Assert.Equal(CatalogQualificationStatuses.Disqualified, badWerRow.QualificationStatus);
        Assert.Contains("exceeds qualification threshold", badWerRow.Notes, StringComparison.OrdinalIgnoreCase);

        // 4. Warm GPU run with only a cold CPU baseline -> SpeedupVsCpuBaseline stays null (no warm-vs-cold mismatch)
        PortableBenchmarkReport cpuColdOnly = MakeReport(asrEntry, "quick", "cpu", "cpu", PortableBenchmarkOutcomes.Pass, false, medianMs: null, fixtureSha, wer: 0.04, warmSampleCount: 0, coldMs: 1200.0);
        PortableBenchmarkReport gpuWarm = MakeReport(asrEntry, "quick", "cuda", "cuda", PortableBenchmarkOutcomes.Pass, false, medianMs: 200.0, fixtureSha, gpuModel: "NVIDIA L4", gpuDriver: "570.124", wer: 0.04, warmSampleCount: 3, coldMs: 400.0);
        CatalogCompatibilityMatrix mismatchMatrix = CatalogMatrixGenerator.Generate(registry, [cpuColdOnly, gpuWarm]);
        CatalogMatrixRow gpuWarmRow = Assert.Single(mismatchMatrix.Rows, r => r.ModelId == asrEntry.ModelId && r.RequestedProvider == "cuda");
        Assert.Null(gpuWarmRow.SpeedupVsCpuBaseline);
        Assert.Equal(CatalogQualificationStatuses.Preliminary, gpuWarmRow.QualificationStatus);
    }

    [Fact]
    public void Generate_DoesNotMergeOrCompareDifferentWorkloadsOnTheSameFixture()
    {
        Assert.True(BundledModelManifestRegistry.TryLoadDefault(out BundledModelManifestRegistry? registry, out string? error), error);
        Assert.NotNull(registry);
        BundledModelManifestEntry entry = registry.Entries.First(e => e.Task == "translation");

        PortableBenchmarkReport Report(string provider, double medianMs, string workload)
        {
            PortableBenchmarkReport report = MakeReport(
                entry, "full", provider, provider, PortableBenchmarkOutcomes.Pass, false, medianMs, "same-text", warmSampleCount: 10);
            return report with { FixtureIdentity = report.FixtureIdentity with { WorkloadSha256 = workload } };
        }

        CatalogCompatibilityMatrix matrix = CatalogMatrixGenerator.Generate(
            registry,
            [Report("cpu", 1000.0, "spanish"), Report("cpu", 4000.0, "german"), Report("cuda", 500.0, "spanish")]);

        List<CatalogMatrixRow> cpuRows = matrix.Rows
            .Where(r => r.ModelId == entry.ModelId && r.RequestedProvider == "cpu")
            .ToList();
        Assert.Equal(["german", "spanish"], cpuRows.Select(r => r.WorkloadSha256).Order());
        CatalogMatrixRow gpuRow = Assert.Single(matrix.Rows, r => r.ModelId == entry.ModelId && r.RequestedProvider == "cuda");
        Assert.Equal(2.0, gpuRow.SpeedupVsCpuBaseline);
    }

    private static PortableBenchmarkReport MakeReport(
        BundledModelManifestEntry entry,
        string mode,
        string reqProvider,
        string actualProvider,
        string outcome,
        bool fallback,
        double? medianMs,
        string fixtureSha,
        string? gpuModel = null,
        string? gpuDriver = null,
        double? wer = null,
        int? warmSampleCount = null,
        double? coldMs = null,
        string? hostId = "test-host",
        string verificationLevel = "SelectedProviderOnly",
        IReadOnlyList<PortableDeviceRecord>? devices = null,
        string? executionDeviceName = null,
        string? executionDeviceKind = null,
        int? executionDeviceIndex = null) => new()
        {
            ReportId = Guid.NewGuid(),
            TimestampUtc = DateTimeOffset.UtcNow,
            Mode = mode,
            Outcome = outcome,
            ModelIdentity = new PortableModelIdentity
            {
                Stage = entry.Task,
                Family = entry.EngineFamily,
                ModelId = entry.ModelId,
                ModelAlias = entry.Aliases.FirstOrDefault() ?? entry.ModelId,
                Revision = entry.Revision,
                ArtifactSha256 = entry.Sha256,
                Variant = "default",
                Precision = "fp32",
                Format = "onnx",
                ProvenanceUrl = entry.SourceUrl,
                License = entry.License,
                CommercialAllowed = entry.CommercialAllowed,
                RedistributionAllowed = entry.RedistributionAllowed,
            },
            HardwareRuntime = new PortableHardwareRuntime
            {
                CpuModel = "Test CPU",
                HostId = hostId,
                LogicalProcessors = 8,
                TotalSystemRamMb = 16384,
                OsDescription = "Test OS",
                OsPlatform = "windows",
                Architecture = "x64",
                DotNetVersion = "11.0.0",
                GpuDriverVersion = gpuDriver,
                Devices = devices ?? (gpuModel is null
                    ? []
                    :
                    [
                        new PortableDeviceRecord
                        {
                            Kind = "DiscreteGpu",
                            DeviceIndex = 0,
                            Name = gpuModel,
                            Vendor = "NVIDIA",
                            DriverVersion = gpuDriver,
                        },
                    ]),
                RequestedProvider = reqProvider,
                ActualProvider = actualProvider,
                ExecutionDeviceName = executionDeviceName,
                ExecutionDeviceKind = executionDeviceKind,
                ExecutionDeviceIndex = executionDeviceIndex,
                ExecutionVerificationLevel = verificationLevel,
                FallbackOccurred = fallback,
            },
            FixtureIdentity = new PortableFixtureIdentity
            {
                FixtureId = "test",
                FileName = "source.wav",
                Sha256 = fixtureSha,
                DurationSeconds = 6.34,
            },
            Memory = new PortableMemoryEvidence
            {
                MeasurementScope = "test",
                SamplingIntervalMs = 25,
                PeakWorkingSetBytes = 500_000_000,
            },
            Performance = new PortablePerformanceEvidence
            {
                CacheMode = "isolated",
                Summary = new PortableLatencySummary
                {
                    WarmSampleCount = warmSampleCount ?? (mode == "smoke" ? 0 : 3),
                    ColdMs = coldMs ?? (medianMs.HasValue ? medianMs.Value + 100 : 1100.0),
                    MedianMs = medianMs,
                    Rtf = medianMs.HasValue ? medianMs.Value / 1000.0 / 6.34 : null,
                    SuccessCount = 1,
                    ErrorCount = 0,
                },
            },
            Quality = new PortableQualityEvidence
            {
                WordErrorRate = wer,
            },
        };

    [Fact]
    public void Generate_GraduatesPerOperatorVerifiedFullGpuRunToQualified()
    {
        Assert.True(BundledModelManifestRegistry.TryLoadDefault(out BundledModelManifestRegistry? registry, out _));
        Assert.NotNull(registry);
        BundledModelManifestEntry asrEntry = registry.Entries.First(e => e.Task == "asr");
        const string fixtureSha = "16352ac5560f521531351ab44febc794b9f937e73b10725b0306cf5c6addf5a7";

        var cpuBaseline = MakeReport(
            asrEntry,
            mode: "full",
            reqProvider: "cpu",
            actualProvider: "cpu",
            outcome: PortableBenchmarkOutcomes.Pass,
            fallback: false,
            medianMs: 320.0,
            fixtureSha: fixtureSha,
            wer: 0.0,
            warmSampleCount: 10,
            hostId: "host-rtx5070",
            verificationLevel: ExecutionVerificationLevels.SelectedProviderOnly);
        var gpuVerified = MakeReport(
            asrEntry,
            mode: "full",
            reqProvider: "cuda",
            actualProvider: "cuda",
            outcome: PortableBenchmarkOutcomes.Pass,
            fallback: false,
            medianMs: 110.0,
            fixtureSha: fixtureSha,
            gpuModel: "NVIDIA GeForce RTX 5070",
            gpuDriver: "621.47",
            wer: 0.0,
            warmSampleCount: 10,
            hostId: "host-rtx5070",
            verificationLevel: ExecutionVerificationLevels.PerOperatorPartitionVerified,
            executionDeviceName: "NVIDIA GeForce RTX 5070",
            executionDeviceKind: "DiscreteGpu",
            executionDeviceIndex: 0);

        CatalogCompatibilityMatrix matrix = CatalogMatrixGenerator.Generate(registry, [cpuBaseline, gpuVerified]);

        CatalogMatrixRow gpuRow = Assert.Single(matrix.Rows, r => r.ModelId == asrEntry.ModelId && r.ActualProvider == "cuda");
        Assert.Equal(CatalogQualificationStatuses.Qualified, gpuRow.QualificationStatus);
    }
}
