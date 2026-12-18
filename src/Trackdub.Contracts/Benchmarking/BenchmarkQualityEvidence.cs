namespace Trackdub.Contracts.Benchmarking;

/// <summary>
/// Quality evidence for one eval run: which eval set was measured, the aggregate
/// scores (with optional deltas against a baseline), and the per-fixture results.
/// Typed fields only — no string-keyed maps. Null on reports without a quality eval.
/// </summary>
public sealed record BenchmarkQualityEvidence
{
    public required string EvalSetId { get; init; }
    public required string EvalSetSha256 { get; init; }
    public double? WordErrorRate { get; init; }
    public double? CharacterErrorRate { get; init; }
    public double? ChrF { get; init; }
    public double? WordErrorRateDelta { get; init; }
    public double? CharacterErrorRateDelta { get; init; }
    public double? ChrFDelta { get; init; }
    public IReadOnlyList<BenchmarkQualityFixtureResult> Fixtures { get; init; } = [];
}

public sealed record BenchmarkQualityFixtureResult
{
    public required string FixtureId { get; init; }
    public required string FixtureSha256 { get; init; }
    public double? WordErrorRate { get; init; }
    public double? CharacterErrorRate { get; init; }
    public double? ChrF { get; init; }
}
