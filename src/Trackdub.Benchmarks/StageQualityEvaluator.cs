using Trackdub.Application.Transcripts;
using Trackdub.Contracts;
using Trackdub.Contracts.Projects;
using Trackdub.Contracts.Transcripts;
using Trackdub.Domain.Projects;
using Trackdub.Domain.StageRuns;
using Trackdub.Domain.Transcript;
using Trackdub.Domain.Translation;
using Trackdub.Infrastructure.Persistence.Sqlite;

namespace Trackdub.Benchmarks;

internal sealed record StageQualityScores(
    double? WordErrorRate,
    double? CharacterErrorRate,
    double? ChrF);

/// <summary>
/// Reads the outputs of one controlled matrix stage run from its iteration project database
/// and scores them against the matched eval-set fixture references. ASR runs produce WER/CER
/// from the current transcript revision; translation runs produce chrF from the current
/// translation revision for the run's target language. Returns null when the stage is not
/// quality-scorable or its outputs are unavailable (missing database, missing revision).
/// </summary>
internal static class StageQualityEvaluator
{
    public static async Task<StageQualityScores?> EvaluateAsync(
        string iterationProjectRoot,
        string stage,
        QualityEvalFixture fixture,
        string targetLanguage,
        CancellationToken cancellationToken)
    {
        bool isAsr = stage.Equals(StageNames.Asr, StringComparison.OrdinalIgnoreCase);
        bool isTranslation = stage.Equals(StageNames.Translation, StringComparison.OrdinalIgnoreCase);
        if (!isAsr && !isTranslation)
        {
            return null;
        }

        if (!File.Exists(Path.Join(iterationProjectRoot, ProjectArtifactPaths.DatabaseFileName)))
        {
            return null;
        }

        var database = new SqliteProjectDatabase(iterationProjectRoot);
        var projectRepository = new SqliteProjectRepository(database);
        TrackdubProject? project = await projectRepository.GetAsync(cancellationToken).ConfigureAwait(false);
        if (project is null)
        {
            return null;
        }

        if (isAsr)
        {
            if (fixture.ReferenceTranscript is null)
            {
                return null;
            }

            var transcripts = new SqliteTranscriptRepository(database);
            TranscriptRevision? revision = await transcripts.GetCurrentRevisionAsync(project.Id, cancellationToken).ConfigureAwait(false);
            if (revision is null)
            {
                return null;
            }

            IReadOnlyList<TranscriptSegment> segments = await transcripts.GetSegmentsAsync(revision.Id, cancellationToken).ConfigureAwait(false);
            string transcript = string.Join(' ', segments.Select(segment => segment.Text));
            return new StageQualityScores(
                Metrics.TextErrorRate.WordErrorRate(fixture.ReferenceTranscript, transcript),
                Metrics.TextErrorRate.CharacterErrorRate(fixture.ReferenceTranscript, transcript),
                null);
        }

        if (fixture.ReferenceTranslation is null)
        {
            return null;
        }

        string normalizedTargetLanguage = TranscriptWorkflowUtilities.NormalizeTranslationTargetLanguageCode(targetLanguage);
        string? fixtureTargetLanguage = TranscriptWorkflowUtilities.NormalizeTranslationTargetLanguageCodeOrNull(fixture.TargetLanguage);
        if (fixtureTargetLanguage is not null &&
            !fixtureTargetLanguage.Equals(normalizedTargetLanguage, StringComparison.OrdinalIgnoreCase))
        {
            throw new InvalidDataException(
                $"Quality fixture '{fixture.Id}' targets '{fixtureTargetLanguage}', but the benchmark targets '{normalizedTargetLanguage}'.");
        }

        var translations = new SqliteTranslationRepository(database);
        TranslationRevision? translationRevision = await translations.GetCurrentRevisionAsync(project.Id, normalizedTargetLanguage, cancellationToken).ConfigureAwait(false);
        if (translationRevision is null)
        {
            return null;
        }

        IReadOnlyList<TranslatedSegment> translatedSegments = await translations.GetSegmentsAsync(translationRevision.Id, cancellationToken).ConfigureAwait(false);
        string translation = string.Join(' ', translatedSegments.Select(segment => segment.Text));
        return new StageQualityScores(null, null, Metrics.ChrFMetric.Score(fixture.ReferenceTranslation, translation));
    }
}
