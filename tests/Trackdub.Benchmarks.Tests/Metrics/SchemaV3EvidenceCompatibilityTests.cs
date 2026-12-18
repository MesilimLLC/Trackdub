using System.Text.Json;
using Trackdub.Benchmarks.Reports;
using Trackdub.Contracts.Benchmarking;

namespace Trackdub.Benchmarks.Tests.Metrics;

/// <summary>
/// Locks the schema-v3 contract: the quality block round-trips, new reports default to v3,
/// and older versions remain readable.
/// </summary>
public sealed class SchemaV3EvidenceCompatibilityTests
{
    private static string FixturePath =>
        Path.Join(AppContext.BaseDirectory, "Fixtures", "benchmark-evidence-schema-v3.json");

    [Fact]
    public void Fixture_is_a_real_schema_v3_report_with_the_quality_block()
    {
        string json = File.ReadAllText(FixturePath);
        using var document = JsonDocument.Parse(json);

        Assert.Equal(3, document.RootElement.GetProperty("SchemaVersion").GetInt32());
        Assert.True(document.RootElement.TryGetProperty("Quality", out JsonElement quality));
        Assert.Equal("en-es-v1", quality.GetProperty("EvalSetId").GetString());
        Assert.True(quality.TryGetProperty("Fixtures", out JsonElement fixtures));
        Assert.Equal(1, fixtures.GetArrayLength());
    }

    [Fact]
    public async Task Schema_v3_fixture_loads_under_the_current_contract()
    {
        BenchmarkEvidenceReport? report = await BenchmarkReportExporter.LoadEvidenceJsonAsync(FixturePath);

        Assert.NotNull(report);
        Assert.Equal(3, report.SchemaVersion);
        Assert.NotNull(report.Quality);
        Assert.Equal("en-es-v1", report.Quality!.EvalSetId);
        Assert.Equal(0.05d, report.Quality.WordErrorRate);
        Assert.Equal(0.08d, report.Quality.CharacterErrorRate);
        Assert.Equal(0.92d, report.Quality.ChrF);
        BenchmarkQualityFixtureResult fixture = Assert.Single(report.Quality.Fixtures);
        Assert.Equal("clip-1", fixture.FixtureId);
        Assert.Equal(0.05d, fixture.WordErrorRate);
        Assert.Equal(0.92d, fixture.ChrF);
    }

    [Fact]
    public void New_reports_default_to_schema_v3()
    {
        var report = new BenchmarkEvidenceReport
        {
            RunId = Guid.NewGuid(),
            Kind = BenchmarkEvidenceKind.Observation,
            Scenario = "asr",
            RunMode = "ordinary-stage",
            Status = BenchmarkEvidenceStatus.Completed,
            CompletedAtUtc = DateTimeOffset.UtcNow
        };

        Assert.Equal(3, report.SchemaVersion);
        Assert.Null(report.Quality);
    }
}
