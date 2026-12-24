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

        PortableBenchmarkReport cpuQuick = MakeReport(asrEntry, "quick", "cpu", "cpu", PortableBenchmarkOutcomes.Pass, false, 1000.0, fixtureSha);
        PortableBenchmarkReport gpuSmoke = MakeReport(asrEntry, "smoke", "cuda", "cuda", PortableBenchmarkOutcomes.Pass, false, 200.0, fixtureSha);
        PortableBenchmarkReport fallback = MakeReport(asrEntry, "quick", "directml", "cpu", PortableBenchmarkOutcomes.UnintendedFallback, true, 900.0, fixtureSha);

        CatalogCompatibilityMatrix matrix = CatalogMatrixGenerator.Generate(registry, [cpuQuick, gpuSmoke, fallback]);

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
        Assert.Contains("SmokeOnly", md, StringComparison.Ordinal);
        Assert.Contains("Disqualified", md, StringComparison.Ordinal);
        Assert.Contains("Untested", md, StringComparison.Ordinal);
    }

    private static PortableBenchmarkReport MakeReport(
        BundledModelManifestEntry entry,
        string mode,
        string reqProvider,
        string actualProvider,
        string outcome,
        bool fallback,
        double medianMs,
        string fixtureSha) => new()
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
                LogicalProcessors = 8,
                TotalSystemRamMb = 16384,
                OsDescription = "Test OS",
                OsPlatform = "windows",
                Architecture = "x64",
                DotNetVersion = "11.0.0",
                RequestedProvider = reqProvider,
                ActualProvider = actualProvider,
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
                    WarmSampleCount = mode == "smoke" ? 0 : 3,
                    ColdMs = medianMs + 100,
                    MedianMs = medianMs,
                    Rtf = medianMs / 1000.0 / 6.34,
                    SuccessCount = 1,
                    ErrorCount = 0,
                },
            },
            Quality = new PortableQualityEvidence(),
        };
}
