using System.Security.Cryptography;
using System.Text.Json;
using Trackdub.Benchmarks;
using Trackdub.Contracts.Benchmarking;

namespace Trackdub.Benchmarks.Tests;

public sealed class ControlledStageBenchmarkMatrixTests
{
    [Fact]
    public async Task Matrix_quality_matching_verifies_hash_and_builds_sanitized_quality_evidence()
    {
        string directory = Path.Join(Path.GetTempPath(), "Trackdub.Benchmarks.Tests", Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(directory);
        try
        {
            string audioPath = Path.Join(directory, "fixture.wav");
            byte[] audio = [1, 2, 3, 4];
            await File.WriteAllBytesAsync(audioPath, audio, TestContext.Current.CancellationToken);
            string hash = Convert.ToHexString(SHA256.HashData(audio)).ToLowerInvariant();
            var manifest = new QualityEvalManifest(
                Path.Join(directory, "private eval set"),
                [new QualityEvalFixture(
                    Path.Join(directory, "private fixture"),
                    "fixture.wav",
                    null,
                    "reference",
                    null,
                    null,
                    [new QualityEvalResultInput("baseline", "candidate", null)])]);
            QualityEvalRunner.ValidateManifest(manifest);

            QualityEvalFixtureMatch? match = await ControlledStageBenchmarkMatrixRunner.MatchFixtureAsync(
                manifest, audioPath, directory, TestContext.Current.CancellationToken);

            Assert.NotNull(match);
            Assert.Equal(hash, match.Sha256);
            Assert.Equal(hash, match.Fixture.Sha256);
            ControlledStageBenchmarkMatrixRunner.ValidateMeasuredFixtureHash(match, hash);
            Assert.Throws<InvalidDataException>(() => ControlledStageBenchmarkMatrixRunner.ValidateMeasuredFixtureHash(
                match, new string('0', 64)));

            BenchmarkEvidenceReport evidence = ControlledStageBenchmarkMatrixRunner.BuildQualityEvidence(
                new BenchmarkEvidenceReport
                {
                    RunId = Guid.NewGuid(),
                    Kind = BenchmarkEvidenceKind.Benchmark,
                    Scenario = "asr",
                    RunMode = "test",
                    Status = BenchmarkEvidenceStatus.Completed,
                    CompletedAtUtc = DateTimeOffset.UtcNow,
                },
                manifest,
                hash,
                match,
                new StageQualityScores(0.25, 0.5, null));

            Assert.NotNull(evidence.Quality);
            Assert.Equal("[path]", evidence.Quality!.EvalSetId);
            BenchmarkQualityFixtureResult result = Assert.Single(evidence.Quality.Fixtures);
            Assert.Equal("[path]", result.FixtureId);
            Assert.Equal(hash, result.FixtureSha256);
            Assert.Equal(0.25, result.WordErrorRate);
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
    public async Task Matrix_quality_matching_rejects_a_stale_declared_hash_and_returns_no_unmatched_fixture()
    {
        string directory = Path.Join(Path.GetTempPath(), "Trackdub.Benchmarks.Tests", Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(directory);
        try
        {
            string audioPath = Path.Join(directory, "fixture.wav");
            await File.WriteAllBytesAsync(audioPath, [1, 2, 3, 4], TestContext.Current.CancellationToken);
            var stalePin = new QualityEvalManifest(
                "stale",
                [new QualityEvalFixture("clip", "fixture.wav", new string('0', 64), "ref", null, null, [])]);

            await Assert.ThrowsAsync<InvalidDataException>(() => ControlledStageBenchmarkMatrixRunner.MatchFixtureAsync(
                stalePin, audioPath, directory, TestContext.Current.CancellationToken));

            var unmatched = new QualityEvalManifest(
                "other",
                [new QualityEvalFixture("clip", null, new string('0', 64), "ref", null, null, [])]);
            QualityEvalFixtureMatch? match = await ControlledStageBenchmarkMatrixRunner.MatchFixtureAsync(
                unmatched, audioPath, directory, TestContext.Current.CancellationToken);
            Assert.Null(match);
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
    public async Task Matrix_quality_matching_selects_the_stage_reference_for_the_target_language()
    {
        string directory = Path.Join(Path.GetTempPath(), "Trackdub.Benchmarks.Tests", Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(directory);
        try
        {
            string audioPath = Path.Join(directory, "fixture.wav");
            await File.WriteAllBytesAsync(audioPath, [1, 2, 3, 4], TestContext.Current.CancellationToken);
            var manifest = new QualityEvalManifest(
                "multiple-targets",
                [
                    new QualityEvalFixture("french", "fixture.wav", null, null, "bonjour", "fr", []),
                    new QualityEvalFixture("unscored-spanish", "fixture.wav", null, "hola", null, "es-MX", []),
                    new QualityEvalFixture("spanish", "fixture.wav", null, null, "hola", "es-MX", []),
                ]);

            QualityEvalFixtureMatch? match = await ControlledStageBenchmarkMatrixRunner.MatchFixtureAsync(
                manifest,
                audioPath,
                directory,
                TestContext.Current.CancellationToken,
                "translation",
                "es-MX");

            Assert.NotNull(match);
            Assert.Equal("spanish", match.Fixture.Id);

            var ambiguousManifest = manifest with
            {
                Fixtures =
                [
                    manifest.Fixtures[2],
                    manifest.Fixtures[2] with { Id = "another-spanish" },
                ]
            };
            await Assert.ThrowsAsync<InvalidDataException>(() => ControlledStageBenchmarkMatrixRunner.MatchFixtureAsync(
                ambiguousManifest,
                audioPath,
                directory,
                TestContext.Current.CancellationToken,
                "translation",
                "es-MX"));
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
    public async Task Matrix_quality_eval_set_rejects_a_manifest_that_does_not_match_the_audio()
    {
        string directory = Path.Join(Path.GetTempPath(), "Trackdub.Benchmarks.Tests", Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(directory);
        try
        {
            string audioPath = Path.Join(directory, "fixture.wav");
            string manifestPath = Path.Join(directory, "manifest.json");
            await File.WriteAllBytesAsync(audioPath, [1, 2, 3, 4], TestContext.Current.CancellationToken);
            await File.WriteAllTextAsync(manifestPath, JsonSerializer.Serialize(new QualityEvalManifest(
                "unmatched",
                [new QualityEvalFixture("clip", null, new string('0', 64), "ref", null, null, [])])),
                TestContext.Current.CancellationToken);

            using var runner = new ControlledStageBenchmarkMatrixRunner();
            await Assert.ThrowsAsync<InvalidDataException>(() => runner.RunAsync(new ControlledStageBenchmarkMatrixOptions
            {
                FixturePath = audioPath,
                OutputDirectory = Path.Join(directory, "out"),
                Stages = ["asr"],
                QualityEvalSetPath = manifestPath,
            }, TestContext.Current.CancellationToken));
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
    public async Task Matrix_quality_eval_set_rejects_a_translation_language_mismatch_before_running()
    {
        string directory = Path.Join(Path.GetTempPath(), "Trackdub.Benchmarks.Tests", Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(directory);
        try
        {
            string audioPath = Path.Join(directory, "fixture.wav");
            string manifestPath = Path.Join(directory, "manifest.json");
            byte[] audio = [1, 2, 3, 4];
            await File.WriteAllBytesAsync(audioPath, audio, TestContext.Current.CancellationToken);
            string hash = Convert.ToHexString(SHA256.HashData(audio)).ToLowerInvariant();
            await File.WriteAllTextAsync(manifestPath, JsonSerializer.Serialize(new QualityEvalManifest(
                "language-check",
                [new QualityEvalFixture("clip", null, hash, null, "bonjour", "fr", [])])),
                TestContext.Current.CancellationToken);

            using var runner = new ControlledStageBenchmarkMatrixRunner();
            await Assert.ThrowsAsync<InvalidDataException>(() => runner.RunAsync(new ControlledStageBenchmarkMatrixOptions
            {
                FixturePath = audioPath,
                OutputDirectory = Path.Join(directory, "out"),
                Stages = ["translation"],
                TargetLanguage = "es-MX",
                QualityEvalSetPath = manifestPath,
            }, TestContext.Current.CancellationToken));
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
    public void Parser_defaults_to_all_extended_stages()
    {
        using var error = new StringWriter();

        bool parsed = ControlledStageBenchmarkMatrixOptionsParser.TryParse(
            ["fixture.mp4", "--output", "out"],
            error,
            out ControlledStageBenchmarkMatrixOptions? options);

        Assert.True(parsed);
        Assert.NotNull(options);
        Assert.Empty(options.Stages);
        Assert.Equal("fresh-process", options.Mode);
    }

    [Fact]
    public void Parser_accepts_stage_list_and_stage_model_overrides()
    {
        using var error = new StringWriter();

        bool parsed = ControlledStageBenchmarkMatrixOptionsParser.TryParse(
            [
                "fixture.mp4",
                "--output", "out",
                "--stages", "tts,asr",
                "--model", "asr=whisper-small,tts=kokoro",
                "--provider", "cpu",
            ],
            error,
            out ControlledStageBenchmarkMatrixOptions? options);

        Assert.True(parsed);
        Assert.NotNull(options);
        Assert.Equal(["tts", "asr"], options.Stages);
        Assert.Equal("whisper-small", options.ModelOverrides["asr"]);
        Assert.Equal("kokoro", options.ModelOverrides["tts"]);
        Assert.Equal("cpu", options.Provider);
    }

    [Fact]
    public void Parser_accepts_quality_eval_set()
    {
        using var error = new StringWriter();

        bool parsed = ControlledStageBenchmarkMatrixOptionsParser.TryParse(
            ["fixture.mp4", "--output", "out", "--quality-eval-set", "evals.json"],
            error,
            out ControlledStageBenchmarkMatrixOptions? options);

        Assert.True(parsed);
        Assert.NotNull(options);
        Assert.Equal("evals.json", options.QualityEvalSetPath);
    }

    [Fact]
    public void Parser_rejects_unknown_stage()
    {
        using var error = new StringWriter();

        bool parsed = ControlledStageBenchmarkMatrixOptionsParser.TryParse(
            ["fixture.mp4", "--output", "out", "--stages", "asr,not-a-stage"],
            error,
            out ControlledStageBenchmarkMatrixOptions? options);

        Assert.False(parsed);
        Assert.Null(options);
        Assert.Contains("Unknown pipeline stage", error.ToString(), StringComparison.Ordinal);
    }

    [Fact]
    public void Parser_rejects_model_without_stage_qualifier()
    {
        using var error = new StringWriter();

        bool parsed = ControlledStageBenchmarkMatrixOptionsParser.TryParse(
            ["fixture.mp4", "--output", "out", "--model", "whisper-small"],
            error,
            out ControlledStageBenchmarkMatrixOptions? options);

        Assert.False(parsed);
        Assert.Null(options);
        Assert.Contains("stage=alias", error.ToString(), StringComparison.Ordinal);
    }
}
