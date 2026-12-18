namespace Trackdub.Benchmarks;

public sealed record QualityEvalManifest(
    string EvalSetId,
    IReadOnlyList<QualityEvalFixture> Fixtures);

public sealed record QualityEvalFixture(
    string Id,
    string? AudioPath,
    string? Sha256,
    string? ReferenceTranscript,
    string? ReferenceTranslation,
    string? TargetLanguage,
    IReadOnlyList<QualityEvalResultInput> Results);

public sealed record QualityEvalResultInput(
    string ProfileId,
    string? Transcript,
    string? Translation);

public sealed record QualityEvalProfileReport(
    string ProfileId,
    double? WordErrorRate,
    double? CharacterErrorRate,
    double? ChrF);

public sealed record QualityEvalFixtureReport(
    string FixtureId,
    string? FixtureSha256,
    IReadOnlyList<QualityEvalProfileReport> Profiles,
    QualityEvalComparison? Comparison);

public sealed record QualityEvalComparison(
    double? WordErrorRateDelta,
    double? CharacterErrorRateDelta,
    double? ChrFDelta);

public sealed record QualityEvalAggregate(
    int FixtureCount,
    double? AverageWordErrorRate,
    double? AverageCharacterErrorRate,
    double? AverageChrF,
    double? AverageWordErrorRateDelta,
    double? AverageCharacterErrorRateDelta,
    double? AverageChrFDelta)
{
    /// <summary>Number of fixtures that contributed at least one primary-profile score.</summary>
    public int ScoredFixtureCount { get; init; }
}

public sealed record QualityEvalReport(
    string ManifestPath,
    string ResultsPath,
    string EvidencePath,
    IReadOnlyList<QualityEvalFixtureReport> Fixtures,
    QualityEvalAggregate Aggregate,
    DateTimeOffset GeneratedAtUtc);
