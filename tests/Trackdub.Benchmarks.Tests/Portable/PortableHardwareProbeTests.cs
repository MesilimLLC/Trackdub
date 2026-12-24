using Trackdub.Benchmarks.Portable;

namespace Trackdub.Benchmarks.Tests.Portable;

public sealed class PortableHardwareProbeTests
{
    [Fact]
    public async Task CaptureAsync_ReportsNonEmptyCpuAndDynamicCatalogCounts()
    {
        PortableProbeReport report = await PortableProbeRunner.CaptureAsync(CancellationToken.None);

        Assert.False(string.IsNullOrWhiteSpace(report.CpuModel));
        if (OperatingSystem.IsWindows())
        {
            Assert.NotEqual("Unknown", report.CpuModel);
        }
        Assert.True(report.LogicalProcessors > 0);
        Assert.True(report.TotalSystemRamMb > 0);
        Assert.Contains("Cpu", report.AvailableProviders, StringComparer.OrdinalIgnoreCase);
        Assert.True(report.CatalogModelCount > 0);
        Assert.True(report.CatalogStageCount > 0);
    }

    [Fact]
    public async Task RunAsync_WritesJsonOutput()
    {
        string tempFile = Path.Join(Path.GetTempPath(), $"trackdub-probe-{Guid.NewGuid():N}.json");
        try
        {
            using var output = new StringWriter();
            using var error = new StringWriter();
            int exitCode = await PortableProbeRunner.RunAsync(
                ["--output", tempFile, "--format", "json"],
                output,
                error,
                CancellationToken.None);

            Assert.Equal(0, exitCode);
            Assert.True(File.Exists(tempFile));
            string json = await File.ReadAllTextAsync(tempFile);
            Assert.Contains("\"cpuModel\":", json, StringComparison.Ordinal);
            Assert.Contains("\"catalogModelCount\":", json, StringComparison.Ordinal);
        }
        finally
        {
            if (File.Exists(tempFile))
            {
                File.Delete(tempFile);
            }
        }
    }
}
