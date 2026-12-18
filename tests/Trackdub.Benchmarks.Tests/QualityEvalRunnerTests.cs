using System.Security.Cryptography;
using System.Runtime.InteropServices;
using System.Text.Json;
using Trackdub.Benchmarks.Reports;
using Trackdub.Contracts.Benchmarking;

namespace Trackdub.Benchmarks.Tests;

public sealed class QualityEvalRunnerTests
{
#pragma warning disable SYSLIB1054 // DllImport keeps this Linux-only hard-link test independent of unsafe source-generated interop.
    [DllImport("libc", EntryPoint = "link", CharSet = CharSet.Ansi, SetLastError = true)]
    private static extern int CreateHardLink(string existingPath, string newPath);
#pragma warning restore SYSLIB1054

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
            string resultsPath = Path.Join(directory, "nested-results", "results.jsonl");
            string evidencePath = Path.Join(directory, "evidence.json");
            await File.WriteAllTextAsync(manifestPath, ManifestJson, TestContext.Current.CancellationToken);

            var options = new QualityEvalOptions(manifestPath, resultsPath, evidencePath, ShowHelp: false);
            var runner = new QualityEvalRunner();
            QualityEvalReport report = await runner.RunAsync(options, TestContext.Current.CancellationToken);

            Assert.Equal(1, report.Aggregate.FixtureCount);
            Assert.Equal(1, report.Aggregate.ScoredFixtureCount);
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
    public async Task RunAsync_selects_a_primary_profile_per_fixture_and_matches_ids_case_insensitively()
    {
        const string manifestJson = """
            {
              "evalSetId": "mixed-profiles",
              "fixtures": [
                {
                  "id": "upper-challenger",
                  "referenceTranscript": "same",
                  "results": [
                    { "profileId": "baseline", "transcript": "same" },
                    { "profileId": " Challenger ", "transcript": "wrong" }
                  ]
                },
                {
                  "id": "lower-challenger",
                  "referenceTranscript": "same",
                  "results": [
                    { "profileId": "baseline", "transcript": "wrong" },
                    { "profileId": "challenger", "transcript": "same" }
                  ]
                },
                {
                  "id": "baseline-only",
                  "referenceTranscript": "same",
                  "results": [
                    { "profileId": "baseline", "transcript": "same" }
                  ]
                }
              ]
            }
            """;
        (string directory, string manifestPath) = await WriteManifestAsync(manifestJson);
        try
        {
            string resultsPath = Path.Join(directory, "results.jsonl");
            string evidencePath = Path.Join(directory, "evidence.json");

            QualityEvalReport report = await new QualityEvalRunner().RunAsync(
                new QualityEvalOptions(manifestPath, resultsPath, evidencePath, ShowHelp: false),
                TestContext.Current.CancellationToken);

            Assert.Equal(3, report.Aggregate.FixtureCount);
            Assert.Equal(3, report.Aggregate.ScoredFixtureCount);
            Assert.Equal(1d / 3d, report.Aggregate.AverageWordErrorRate.GetValueOrDefault(), precision: 10);
            BenchmarkEvidenceReport? evidence = await BenchmarkReportExporter.LoadEvidenceJsonAsync(evidencePath);
            Assert.NotNull(evidence?.Quality);
            Assert.Equal(
                new[] { 1d, 0d, 0d },
                evidence.Quality!.Fixtures.Select(fixture => fixture.WordErrorRate.GetValueOrDefault()).ToArray());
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
    public async Task RunAsync_scores_empty_references()
    {
        const string manifestJson = """
            {
              "evalSetId": "empty-reference",
              "fixtures": [
                {
                  "id": "empty",
                  "referenceTranscript": "",
                  "referenceTranslation": "",
                  "results": [
                    { "profileId": "baseline", "transcript": "a", "translation": "a" }
                  ]
                }
              ]
            }
            """;
        (string directory, string manifestPath) = await WriteManifestAsync(manifestJson);
        try
        {
            QualityEvalReport report = await new QualityEvalRunner().RunAsync(
                new QualityEvalOptions(
                    manifestPath,
                    Path.Join(directory, "results.jsonl"),
                    Path.Join(directory, "evidence.json"),
                    ShowHelp: false),
                TestContext.Current.CancellationToken);

            Assert.Equal(1, report.Aggregate.ScoredFixtureCount);
            Assert.Equal(1d, report.Aggregate.AverageWordErrorRate);
            Assert.Equal(1d, report.Aggregate.AverageCharacterErrorRate);
            double? averageChrF = report.Aggregate.AverageChrF;
            Assert.True(averageChrF.HasValue);
            Assert.Equal(0d, averageChrF.Value);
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
    public async Task RunAsync_rejects_identical_output_paths_before_writing()
    {
        (string directory, string manifestPath) = await WriteManifestAsync(ManifestJson);
        try
        {
            string outputPath = Path.Join(directory, "same-output.json");

            await Assert.ThrowsAsync<ArgumentException>(() => new QualityEvalRunner().RunAsync(
                new QualityEvalOptions(manifestPath, outputPath, outputPath, ShowHelp: false),
                TestContext.Current.CancellationToken));

            Assert.False(File.Exists(outputPath));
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
    public async Task RunAsync_rejects_empty_or_unscoreable_manifests()
    {
        (string directory, string manifestPath) = await WriteManifestAsync("""
            { "evalSetId": "empty-set", "fixtures": [] }
            """);
        try
        {
            string resultsPath = Path.Join(directory, "results.jsonl");
            string evidencePath = Path.Join(directory, "evidence.json");
            await Assert.ThrowsAsync<InvalidDataException>(() => new QualityEvalRunner().RunAsync(
                new QualityEvalOptions(manifestPath, resultsPath, evidencePath, ShowHelp: false),
                TestContext.Current.CancellationToken));
            Assert.False(File.Exists(resultsPath));
            Assert.False(File.Exists(evidencePath));

            await File.WriteAllTextAsync(manifestPath, JsonSerializer.Serialize(new QualityEvalManifest(
                "no-scores",
                [new QualityEvalFixture("empty", null, null, null, null, null, [])])),
                TestContext.Current.CancellationToken);
            await Assert.ThrowsAsync<InvalidDataException>(() => new QualityEvalRunner().RunAsync(
                new QualityEvalOptions(manifestPath, resultsPath, evidencePath, ShowHelp: false),
                TestContext.Current.CancellationToken));
            Assert.False(File.Exists(resultsPath));
            Assert.False(File.Exists(evidencePath));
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
    public async Task RunAsync_rejects_output_paths_that_alias_fixture_audio()
    {
        string directory = Path.Join(Path.GetTempPath(), "Trackdub.Benchmarks.Tests", Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(directory);
        try
        {
            string audioPath = Path.Join(directory, "audio.wav");
            byte[] audio = [1, 2, 3, 4];
            await File.WriteAllBytesAsync(audioPath, audio, TestContext.Current.CancellationToken);
            string manifestPath = Path.Join(directory, "manifest.json");
            await File.WriteAllTextAsync(manifestPath, JsonSerializer.Serialize(new QualityEvalManifest(
                "audio-collision",
                [new QualityEvalFixture(
                    "audio",
                    "audio.wav",
                    null,
                    "reference",
                    null,
                    null,
                    [new QualityEvalResultInput("baseline", "candidate", null)])])),
                TestContext.Current.CancellationToken);

            await Assert.ThrowsAsync<ArgumentException>(() => new QualityEvalRunner().RunAsync(
                new QualityEvalOptions(manifestPath, audioPath, Path.Join(directory, "evidence.json"), ShowHelp: false),
                TestContext.Current.CancellationToken));
            Assert.Equal(audio, await File.ReadAllBytesAsync(audioPath, TestContext.Current.CancellationToken));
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
    public async Task RunAsync_atomically_replaces_hard_link_outputs_without_changing_fixture_audio()
    {
        if (!OperatingSystem.IsLinux())
        {
            Assert.Skip("Hard-link regression coverage currently uses the Linux libc link call.");
        }

        string directory = Path.Join(Path.GetTempPath(), "Trackdub.Benchmarks.Tests", Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(directory);
        try
        {
            string audioPath = Path.Join(directory, "fixture.wav");
            byte[] audio = [1, 2, 3, 4, 5];
            await File.WriteAllBytesAsync(audioPath, audio, TestContext.Current.CancellationToken);
            string manifestPath = Path.Join(directory, "manifest.json");
            await File.WriteAllTextAsync(manifestPath, JsonSerializer.Serialize(new QualityEvalManifest(
                "hardlink-output-check",
                [new QualityEvalFixture(
                    "fixture",
                    "fixture.wav",
                    null,
                    "reference",
                    null,
                    null,
                    [new QualityEvalResultInput("baseline", "candidate", null)])])),
                TestContext.Current.CancellationToken);

            string resultsPath = Path.Join(directory, "results.jsonl");
            string evidencePath = Path.Join(directory, "evidence.json");
            Assert.Equal(0, CreateHardLink(audioPath, resultsPath));
            Assert.Equal(0, CreateHardLink(audioPath, evidencePath));

            await new QualityEvalRunner().RunAsync(
                new QualityEvalOptions(manifestPath, resultsPath, evidencePath, ShowHelp: false),
                TestContext.Current.CancellationToken);

            Assert.Equal(audio, await File.ReadAllBytesAsync(audioPath, TestContext.Current.CancellationToken));
            Assert.Contains("baseline", await File.ReadAllTextAsync(resultsPath, TestContext.Current.CancellationToken));
            Assert.NotNull(await BenchmarkReportExporter.LoadEvidenceJsonAsync(evidencePath));
            Assert.NotEqual(
                Convert.ToHexString(audio),
                Convert.ToHexString(await File.ReadAllBytesAsync(resultsPath, TestContext.Current.CancellationToken)));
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
    public async Task RunAsync_rejects_output_paths_that_alias_through_a_directory_symlink()
    {
        (string directory, string manifestPath) = await WriteManifestAsync(ManifestJson);
        string parentAlias = string.Empty;
        try
        {
            string alias = Path.Join(directory, "alias");
            string chainedAlias = Path.Join(directory, "chained-alias");
            try
            {
                string parent = Directory.GetParent(directory)!.FullName;
                parentAlias = Path.Join(parent, $"alias-root-{Guid.NewGuid():N}");
                Directory.CreateSymbolicLink(parentAlias, parent);
                Directory.CreateSymbolicLink(alias, Path.Join(parentAlias, Path.GetFileName(directory)));
                Directory.CreateSymbolicLink(chainedAlias, alias);
            }
            catch (Exception exception) when (exception is IOException or UnauthorizedAccessException or PlatformNotSupportedException)
            {
                Assert.Skip($"Symbolic links are unavailable on this host: {exception.Message}");
            }

            await Assert.ThrowsAsync<ArgumentException>(() => new QualityEvalRunner().RunAsync(
                new QualityEvalOptions(
                    manifestPath,
                    Path.Join(chainedAlias, "results.jsonl"),
                    Path.Join(directory, "results.jsonl"),
                    ShowHelp: false),
                TestContext.Current.CancellationToken));
            Assert.False(File.Exists(Path.Join(directory, "results.jsonl")));
        }
        finally
        {
            if (!string.IsNullOrEmpty(parentAlias) && Directory.Exists(parentAlias))
            {
                Directory.Delete(parentAlias);
            }

            if (Directory.Exists(directory))
            {
                Directory.Delete(directory, recursive: true);
            }
        }
    }

    [Fact]
    public async Task RunAsync_treats_a_blank_fixture_hash_as_absent_and_hashes_existing_audio()
    {
        string directory = Path.Join(Path.GetTempPath(), "Trackdub.Benchmarks.Tests", Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(directory);
        try
        {
            byte[] audio = [1, 3, 5, 7];
            string audioPath = Path.Join(directory, "audio.wav");
            await File.WriteAllBytesAsync(audioPath, audio, TestContext.Current.CancellationToken);
            string manifestPath = Path.Join(directory, "manifest.json");
            await File.WriteAllTextAsync(manifestPath, JsonSerializer.Serialize(new QualityEvalManifest(
                "blank-pin",
                [new QualityEvalFixture(
                    "fixture",
                    "audio.wav",
                    "  ",
                    "reference",
                    null,
                    null,
                    [new QualityEvalResultInput("baseline", "candidate", null)])])),
                TestContext.Current.CancellationToken);
            string evidencePath = Path.Join(directory, "evidence.json");

            await new QualityEvalRunner().RunAsync(
                new QualityEvalOptions(
                    manifestPath,
                    Path.Join(directory, "results.jsonl"),
                    evidencePath,
                    ShowHelp: false),
                TestContext.Current.CancellationToken);

            BenchmarkEvidenceReport? evidence = await BenchmarkReportExporter.LoadEvidenceJsonAsync(evidencePath);
            BenchmarkQualityFixtureResult fixture = Assert.Single(evidence!.Quality!.Fixtures);
            Assert.Equal(Convert.ToHexString(SHA256.HashData(audio)).ToLowerInvariant(), fixture.FixtureSha256);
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
    public async Task RunAsync_validates_required_manifest_values_before_writing()
    {
        string[] invalidManifests =
        [
            """{"fixtures":[]}""",
            """{"evalSetId":"set"}""",
            """{"evalSetId":"set","fixtures":[{"id":"clip"}]}""",
            """{"evalSetId":"set","fixtures":[{"id":"clip","results":[{"transcript":"text"}]}]}""",
            """{"evalSetId":"set","fixtures":[{"id":"clip","results":[{"profileId":"Baseline"},{"profileId":"baseline"}]}]}"""
        ];

        foreach (string invalidManifest in invalidManifests)
        {
            (string directory, string manifestPath) = await WriteManifestAsync(invalidManifest);
            string resultsPath = Path.Join(directory, "results.jsonl");
            string evidencePath = Path.Join(directory, "evidence.json");
            try
            {
                await Assert.ThrowsAsync<InvalidDataException>(() => new QualityEvalRunner().RunAsync(
                    new QualityEvalOptions(manifestPath, resultsPath, evidencePath, ShowHelp: false),
                    TestContext.Current.CancellationToken));
                Assert.False(File.Exists(resultsPath));
                Assert.False(File.Exists(evidencePath));
            }
            finally
            {
                if (Directory.Exists(directory))
                {
                    Directory.Delete(directory, recursive: true);
                }
            }
        }
    }

    [Fact]
    public async Task RunAsync_verifies_supplied_audio_hashes()
    {
        (string directory, string manifestPath) = await WriteManifestAsync(ManifestJson);
        try
        {
            string audioPath = Path.Join(directory, "audio.bin");
            await File.WriteAllTextAsync(audioPath, "audio", TestContext.Current.CancellationToken);
            string manifestWithPinnedHash = JsonSerializer.Serialize(new QualityEvalManifest(
                "hash-check",
                [
                    new QualityEvalFixture(
                        "clip",
                        "audio.bin",
                        new string('0', 64),
                        "reference",
                        null,
                        null,
                        [new QualityEvalResultInput("baseline", "candidate", null)])
                ]));
            await File.WriteAllTextAsync(manifestPath, manifestWithPinnedHash, TestContext.Current.CancellationToken);

            await Assert.ThrowsAsync<InvalidDataException>(() => new QualityEvalRunner().RunAsync(
                new QualityEvalOptions(
                    manifestPath,
                    Path.Join(directory, "results.jsonl"),
                    Path.Join(directory, "evidence.json"),
                    ShowHelp: false),
                TestContext.Current.CancellationToken));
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
    public async Task RunAsync_sanitizes_path_valued_quality_evidence()
    {
        (string directory, string manifestPath) = await WriteManifestAsync(ManifestJson);
        try
        {
            string manifestWithPaths = JsonSerializer.Serialize(new QualityEvalManifest(
                @"C:\Users\Alice Smith\My Documents\evals",
                [
                    new QualityEvalFixture(
                        @"D:\Media\My Documents\clip-1.wav",
                        null,
                        new string('a', 64),
                        "reference",
                        null,
                        null,
                        [new QualityEvalResultInput("baseline", "candidate", null)])
                ]));
            await File.WriteAllTextAsync(manifestPath, manifestWithPaths, TestContext.Current.CancellationToken);
            string evidencePath = Path.Join(directory, "evidence.json");

            await new QualityEvalRunner().RunAsync(
                new QualityEvalOptions(
                    manifestPath,
                    Path.Join(directory, "results.jsonl"),
                    evidencePath,
                    ShowHelp: false),
                TestContext.Current.CancellationToken);

            BenchmarkEvidenceReport? evidence = await BenchmarkReportExporter.LoadEvidenceJsonAsync(evidencePath);
            Assert.NotNull(evidence?.Quality);
            Assert.Equal("[path]", evidence.Quality!.EvalSetId);
            BenchmarkQualityFixtureResult fixture = Assert.Single(evidence.Quality.Fixtures);
            Assert.Equal("[path]", fixture.FixtureId);
            Assert.Equal(new string('a', 64), fixture.FixtureSha256);
            string json = await File.ReadAllTextAsync(evidencePath, TestContext.Current.CancellationToken);
            Assert.DoesNotContain("Alice Smith", json);
            Assert.DoesNotContain("My Documents", json);
            Assert.DoesNotContain("clip-1.wav", json);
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

    private static async Task<(string Directory, string ManifestPath)> WriteManifestAsync(string json)
    {
        string directory = Path.Join(Path.GetTempPath(), "Trackdub.Benchmarks.Tests", Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(directory);
        string manifestPath = Path.Join(directory, "manifest.json");
        await File.WriteAllTextAsync(manifestPath, json, TestContext.Current.CancellationToken);
        return (directory, manifestPath);
    }
}
