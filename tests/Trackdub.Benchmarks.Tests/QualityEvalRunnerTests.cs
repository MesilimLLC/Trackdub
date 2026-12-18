using System.Text.Json;
using Trackdub.Benchmarks.Reports;
using Trackdub.Contracts.Benchmarking;

namespace Trackdub.Benchmarks.Tests;

public sealed class QualityEvalRunnerTests
{
    private const string ManifestJson = """
        {
          "evalSetId": "test-set",
          "fixtures": [
            {
              "id": "clip-1",
              "referenceTranscript": "the cat sat",
              "referenceTranslation": "el gato",
              "results": [
                { "profileId": "baseline", "transcript": "the cat sat", "translation": "el gato" },
                { "profileId": "challenger", "transcript": "the dog sat", "translation": "el perro" }
              ]
            }
          ]
        }
        """;

    [Fact]
    public async Task RunAsync_writes_results_and_schema_v3_evidence()
    {
        string directory = Path.Join(Path.GetTempPath(), "Trackdub.Benchmarks.Tests", Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(directory);
        try
        {
            string manifestPath = Path.Join(directory, "manifest.json");
            string resultsPath = Path.Join(directory, "results.jsonl");
            string evidencePath = Path.Join(directory, "evidence.json");
            await File.WriteAllTextAsync(manifestPath, ManifestJson, TestContext.Current.CancellationToken);

            var options = new QualityEvalOptions(manifestPath, resultsPath, evidencePath, ShowHelp: false);
            var runner = new QualityEvalRunner();
            QualityEvalReport report = await runner.RunAsync(options, TestContext.Current.CancellationToken);

            Assert.Equal(1, report.Aggregate.FixtureCount);
            Assert.Equal(1d / 3d, report.Aggregate.AverageWordErrorRate.GetValueOrDefault(), precision: 10);
            Assert.Equal(1d / 3d, report.Aggregate.AverageWordErrorRateDelta.GetValueOrDefault(), precision: 10);
            Assert.NotNull(report.Aggregate.AverageChrF);
            Assert.True(report.Aggregate.AverageChrF < 1d);
            Assert.NotNull(report.Aggregate.AverageChrFDelta);
            Assert.True(report.Aggregate.AverageChrFDelta < 0d);

            string[] resultLines = await File.ReadAllLinesAsync(resultsPath, TestContext.Current.CancellationToken);
            Assert.Equal(2, resultLines.Length);

            BenchmarkEvidenceReport? evidence = await BenchmarkReportExporter.LoadEvidenceJsonAsync(evidencePath);
            Assert.NotNull(evidence);
            Assert.Equal(3, evidence.SchemaVersion);
            Assert.Equal(64, evidence.FixtureSha256?.Length);
            Assert.NotNull(evidence.Quality);
            Assert.Equal("test-set", evidence.Quality!.EvalSetId);
            Assert.Equal(1d / 3d, evidence.Quality.WordErrorRate.GetValueOrDefault(), precision: 10);
            BenchmarkQualityFixtureResult fixture = Assert.Single(evidence.Quality.Fixtures);
            Assert.Equal("clip-1", fixture.FixtureId);
            Assert.Equal(string.Empty, fixture.FixtureSha256);
            Assert.Equal(1d / 3d, fixture.WordErrorRate.GetValueOrDefault(), precision: 10);
        }
        finally
        {
            if (Directory.Exists(directory))
            {
                Directory.Delete(directory, recursive: true);
            }
        }
    }

    [Fact]
    public void TryParse_requires_manifest()
    {
        bool parsed = QualityEvalOptions.TryParse([], TextWriter.Null, out _);
        Assert.False(parsed);
    }

    [Fact]
    public void TryParse_help_shows_help()
    {
        bool parsed = QualityEvalOptions.TryParse(["--help"], TextWriter.Null, out QualityEvalOptions options);
        Assert.True(parsed);
        Assert.True(options.ShowHelp);
    }

    [Fact]
    public void Checked_in_manifest_deserializes()
    {
        string path = Path.Join(AppContext.BaseDirectory, "Fixtures", "quality-eval", "manifest.json");
        string json = File.ReadAllText(path);
        var manifest = JsonSerializer.Deserialize<QualityEvalManifest>(json, new JsonSerializerOptions
        {
            PropertyNameCaseInsensitive = true
        });

        Assert.NotNull(manifest);
        Assert.Equal("cloud-poc-en-v1", manifest!.EvalSetId);
        QualityEvalFixture fixture = Assert.Single(manifest.Fixtures);
        Assert.Equal("clip-1", fixture.Id);
        Assert.Equal(2, fixture.Results.Count);
        Assert.Equal("../cloud-poc/source.wav", fixture.AudioPath);
    }
}
