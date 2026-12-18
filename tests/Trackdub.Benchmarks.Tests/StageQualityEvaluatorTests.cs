using Trackdub.Domain.Projects;
using Trackdub.Domain.StageRuns;
using Trackdub.Domain.Transcript;
using Trackdub.Domain.Translation;
using Trackdub.Infrastructure.Persistence.Sqlite;

namespace Trackdub.Benchmarks.Tests;

public sealed class StageQualityEvaluatorTests
{
    [Fact]
    public async Task Asr_stage_scores_wer_and_cer_against_reference_transcript()
    {
        string testDir = NewTestDir();
        string root = Path.Join(testDir, "run_0");
        try
        {
            await SeedProjectAsync(root, "the cat sat", "el gato", "es");
            QualityEvalFixture fixture = NewFixture();
            CancellationToken ct = TestContext.Current.CancellationToken;

            StageQualityScores? exact = await StageQualityEvaluator.EvaluateAsync(root, StageNames.Asr, fixture, "es", ct);
            Assert.NotNull(exact);
            Assert.Equal(0d, exact.WordErrorRate.GetValueOrDefault(), 6);
            Assert.Equal(0d, exact.CharacterErrorRate.GetValueOrDefault(), 6);
            Assert.Null(exact.ChrF);

            StageQualityScores? substituted = await StageQualityEvaluator.EvaluateAsync(
                root, StageNames.Asr, fixture with { ReferenceTranscript = "the dog sat" }, "es", ct);
            Assert.NotNull(substituted);
            Assert.Equal(1d / 3d, substituted.WordErrorRate.GetValueOrDefault(), 6);
        }
        finally
        {
            DeleteTestDir(testDir);
        }
    }

    [Fact]
    public async Task Translation_stage_scores_chrf_for_the_requested_target_language()
    {
        string testDir = NewTestDir();
        string root = Path.Join(testDir, "run_0");
        try
        {
            await SeedProjectAsync(root, "the cat sat", "el gato", "es");
            QualityEvalFixture fixture = NewFixture();
            CancellationToken ct = TestContext.Current.CancellationToken;

            StageQualityScores? exact = await StageQualityEvaluator.EvaluateAsync(root, StageNames.Translation, fixture, "es", ct);
            Assert.NotNull(exact);
            Assert.Null(exact.WordErrorRate);
            Assert.Null(exact.CharacterErrorRate);
            Assert.Equal(1d, exact.ChrF.GetValueOrDefault(), 6);

            StageQualityScores? differing = await StageQualityEvaluator.EvaluateAsync(
                root,
                StageNames.Translation,
                fixture with { ReferenceTranslation = "el perro" },
                "es-MX",
                ct);
            Assert.NotNull(differing);
            Assert.NotNull(differing.ChrF);
            Assert.True(differing.ChrF < 1d);

            await Assert.ThrowsAsync<InvalidDataException>(() => StageQualityEvaluator.EvaluateAsync(
                root, StageNames.Translation, fixture, "fr", ct));
        }
        finally
        {
            DeleteTestDir(testDir);
        }
    }

    [Fact]
    public async Task Translation_stage_rejects_a_fixture_with_a_different_target_language()
    {
        string testDir = NewTestDir();
        string root = Path.Join(testDir, "run_0");
        try
        {
            await SeedProjectAsync(root, "the cat sat", "el gato", "es");
            await Assert.ThrowsAsync<InvalidDataException>(() => StageQualityEvaluator.EvaluateAsync(
                root,
                StageNames.Translation,
                NewFixture() with { TargetLanguage = "fr" },
                "es",
                TestContext.Current.CancellationToken));
        }
        finally
        {
            DeleteTestDir(testDir);
        }
    }

    [Fact]
    public async Task Non_scorable_stages_and_missing_outputs_return_null()
    {
        string testDir = NewTestDir();
        string root = Path.Join(testDir, "run_0");
        try
        {
            await SeedProjectAsync(root, "the cat sat", "el gato", "es");
            QualityEvalFixture fixture = NewFixture();
            CancellationToken ct = TestContext.Current.CancellationToken;

            Assert.Null(await StageQualityEvaluator.EvaluateAsync(root, StageNames.Tts, fixture, "es", ct));
            Assert.Null(await StageQualityEvaluator.EvaluateAsync(Path.Join(testDir, "missing"), StageNames.Asr, fixture, "es", ct));
            Assert.Null(await StageQualityEvaluator.EvaluateAsync(root, StageNames.Asr, fixture with { ReferenceTranscript = null }, "es", ct));
            Assert.Null(await StageQualityEvaluator.EvaluateAsync(root, StageNames.Translation, fixture with { ReferenceTranslation = null }, "es", ct));
        }
        finally
        {
            DeleteTestDir(testDir);
        }
    }

    private static string NewTestDir() =>
        Path.Join(Path.GetTempPath(), "Trackdub.Benchmarks.Tests", Guid.NewGuid().ToString("N"));

    private static void DeleteTestDir(string testDir)
    {
        if (Directory.Exists(testDir))
        {
            Directory.Delete(testDir, recursive: true);
        }
    }

    private static QualityEvalFixture NewFixture() => new(
        Id: "clip-1",
        AudioPath: null,
        Sha256: null,
        ReferenceTranscript: "the cat sat",
        ReferenceTranslation: "el gato",
        TargetLanguage: "es",
        Results: []);

    private static async Task SeedProjectAsync(string root, string transcriptText, string translationText, string targetLanguage)
    {
        Directory.CreateDirectory(root);
        var database = new SqliteProjectDatabase(root);
        var projects = new SqliteProjectRepository(database);
        CancellationToken ct = TestContext.Current.CancellationToken;
        DateTimeOffset now = DateTimeOffset.UtcNow;
        var project = new TrackdubProject(Guid.NewGuid(), "Quality", now, now);
        await projects.InitializeAsync(project, ct);

        var transcripts = new SqliteTranscriptRepository(database);
        TranscriptRevision revision = TranscriptRevision.Create(project.Id, null, 1, now);
        await transcripts.SaveRevisionAsync(revision,
        [
            TranscriptSegment.Create(revision.Id, 0, 0, 1, transcriptText),
        ], ct);

        var translations = new SqliteTranslationRepository(database);
        TranslationRevision translationRevision = TranslationRevision.Create(project.Id, null, revision.Id, targetLanguage, 1, now);
        await translations.SaveRevisionAsync(translationRevision,
        [
            TranslatedSegment.Create(translationRevision.Id, 0, 0, 1, translationText),
        ], ct);
    }
}
