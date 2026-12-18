using System.Security.Cryptography;
using System.Text.Json;
using Trackdub.Application.Dubbing;
using Trackdub.Benchmarks.Metrics;
using Trackdub.Contracts.Benchmarking;
using Trackdub.Domain.StageRuns;

namespace Trackdub.Benchmarks;

public sealed record ControlledStageBenchmarkMatrixResult(
    string Stage,
    BenchmarkEvidenceReport Evidence,
    LatencyStatistics? Statistics = null);

public sealed record ControlledStageBenchmarkMatrixReport
{
    public required string FixturePath { get; init; }
    public required IReadOnlyList<ControlledStageBenchmarkMatrixResult> Results { get; init; }
    public required BenchmarkEvidenceStatus Status { get; init; }
    public required DateTimeOffset StartedAtUtc { get; init; }
    public required DateTimeOffset CompletedAtUtc { get; init; }
    public string ReportPath { get; init; } = string.Empty;

    public bool Success => Status == BenchmarkEvidenceStatus.Completed;
}

/// <summary>Runs the existing controlled benchmark once for each selected pipeline stage.</summary>
public sealed class ControlledStageBenchmarkMatrixRunner : IDisposable
{
    private readonly ControlledDubbingBenchmarkRunner runner;

    public ControlledStageBenchmarkMatrixRunner(ControlledDubbingBenchmarkRunner? runner = null)
    {
        this.runner = runner ?? new();
    }

    public async Task<ControlledStageBenchmarkMatrixReport> RunAsync(
        ControlledStageBenchmarkMatrixOptions options,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(options);
        IReadOnlyList<string> selectedStages = ResolveStages(options.Stages);
        DateTimeOffset startedAt = DateTimeOffset.UtcNow;
        var results = new List<ControlledStageBenchmarkMatrixResult>(selectedStages.Count);

        QualityEvalManifest? qualityManifest = null;
        string? qualityManifestSha = null;
        QualityEvalFixture? qualityFixture = null;
        if (!string.IsNullOrWhiteSpace(options.QualityEvalSetPath))
        {
            qualityManifest = await LoadQualityManifestAsync(options.QualityEvalSetPath, cancellationToken).ConfigureAwait(false);
            qualityManifestSha = await ComputeFileSha256Async(options.QualityEvalSetPath, cancellationToken).ConfigureAwait(false);
            qualityFixture = qualityManifest is null
                ? null
                : await MatchFixtureAsync(
                    qualityManifest,
                    options.FixturePath,
                    Path.GetDirectoryName(options.QualityEvalSetPath) ?? Environment.CurrentDirectory,
                    cancellationToken).ConfigureAwait(false);
        }

        foreach (string stage in selectedStages)
        {
            cancellationToken.ThrowIfCancellationRequested();
            options.ModelOverrides.TryGetValue(stage, out string? model);
            string stageOutputDirectory = Path.Join(options.OutputDirectory, Path.GetFileName(stage));
            BenchmarkEvidenceReport evidence = await runner.RunAsync(
                new ControlledDubbingBenchmarkOptions
                {
                    FixturePath = options.FixturePath,
                    ExpectedFixtureSha256 = options.ExpectedFixtureSha256,
                    // stage is already constrained to DubbingPipelineStages.ExtendedStageOrder by
                    // ResolveStages, but Path.GetFileName is a cheap extra guard against any
                    // future caller passing an unvalidated stage name straight through.
                    OutputDirectory = stageOutputDirectory,
                    Stage = stage,
                    Model = model,
                    Provider = options.Provider,
                    Mode = options.Mode,
                    ReuseEngineCache = options.ReuseEngineCache,
                    TranslationStreaming = options.TranslationStreaming,
                    TargetLanguage = options.TargetLanguage,
                    SourceLanguage = options.SourceLanguage,
                    ModelDirectory = options.ModelDirectory,
                    FfmpegPath = options.FfmpegPath,
                    FfprobePath = options.FfprobePath,
                    RunCount = options.RunCount,
                    ResourceTelemetryBounds = options.ResourceTelemetryBounds,
                    Mock = options.Mock,
                    DryRun = options.DryRun,
                }, cancellationToken).ConfigureAwait(false);

            if (qualityFixture is not null && qualityManifest is not null && !options.Mock && !options.DryRun &&
                evidence.Status == BenchmarkEvidenceStatus.Completed && runner.LastProjectRoot is not null &&
                options.RunCount > 0)
            {
                // Iterations are 1-based (run_1..run_N) and each iteration project root is a
                // "project.trackdub" directory holding trackdub.db (see MeasureRunsAsync).
                string iterationProjectRoot = Path.Join(
                    runner.LastProjectRoot,
                    $"run_{options.RunCount}",
                    "project.trackdub");
                StageQualityScores? scores = await StageQualityEvaluator.EvaluateAsync(
                    iterationProjectRoot, stage, qualityFixture, options.TargetLanguage, cancellationToken).ConfigureAwait(false);
                if (scores is not null)
                {
                    evidence = evidence with
                    {
                        Quality = new BenchmarkQualityEvidence
                        {
                            EvalSetId = qualityManifest.EvalSetId,
                            EvalSetSha256 = qualityManifestSha ?? string.Empty,
                            WordErrorRate = scores.WordErrorRate,
                            CharacterErrorRate = scores.CharacterErrorRate,
                            ChrF = scores.ChrF,
                            Fixtures =
                            [
                                new BenchmarkQualityFixtureResult
                                {
                                    FixtureId = qualityFixture.Id,
                                    FixtureSha256 = qualityFixture.Sha256 ?? string.Empty,
                                    WordErrorRate = scores.WordErrorRate,
                                    CharacterErrorRate = scores.CharacterErrorRate,
                                    ChrF = scores.ChrF
                                }
                            ]
                        }
                    };
                }
            }

            LatencyStatistics? stats = null;
            if (evidence.TimingsMilliseconds.TryGetValue($"stage:{stage}:p50", out double? p50) && p50.HasValue)
            {
                stats = new LatencyStatistics(
                    MinMilliseconds: evidence.TimingsMilliseconds.GetValueOrDefault($"stage:{stage}:min") ?? p50.Value,
                    MaxMilliseconds: evidence.TimingsMilliseconds.GetValueOrDefault($"stage:{stage}:max") ?? p50.Value,
                    MeanMilliseconds: evidence.TimingsMilliseconds.GetValueOrDefault($"stage:{stage}:mean") ?? p50.Value,
                    P50Milliseconds: p50.Value,
                    P90Milliseconds: evidence.TimingsMilliseconds.GetValueOrDefault($"stage:{stage}:p90") ?? p50.Value,
                    P99Milliseconds: evidence.TimingsMilliseconds.GetValueOrDefault($"stage:{stage}:p99") ?? p50.Value,
                    ThroughputUnitsPerSecond: evidence.TimingsMilliseconds.GetValueOrDefault($"stage:{stage}:throughput") ?? 0d,
                    SampleCount: (int)(evidence.TimingsMilliseconds.GetValueOrDefault($"stage:{stage}:sampleCount") ?? 1d));
            }

            results.Add(new ControlledStageBenchmarkMatrixResult(stage, evidence, stats));
        }

        BenchmarkEvidenceStatus status = results.All(
            result => result.Evidence.Status == BenchmarkEvidenceStatus.Completed)
            ? BenchmarkEvidenceStatus.Completed
            : results.Any(result => result.Evidence.Status == BenchmarkEvidenceStatus.Canceled)
                ? BenchmarkEvidenceStatus.Canceled
                : results.Any(result => result.Evidence.Status == BenchmarkEvidenceStatus.Failed)
                    ? BenchmarkEvidenceStatus.Failed
                    : BenchmarkEvidenceStatus.PartiallyCompleted;

        return new ControlledStageBenchmarkMatrixReport
        {
            FixturePath = options.FixturePath,
            Results = results,
            Status = status,
            StartedAtUtc = startedAt,
            CompletedAtUtc = DateTimeOffset.UtcNow,
            ReportPath = Path.Join(
                options.OutputDirectory,
                $"stage-matrix-{DateTimeOffset.UtcNow:yyyyMMdd-HHmmss}.json"),
        };
    }

    public void Dispose() => runner.Dispose();

    private static async Task<QualityEvalManifest?> LoadQualityManifestAsync(string path, CancellationToken cancellationToken)
    {
        await using FileStream stream = File.OpenRead(path);
        return await JsonSerializer.DeserializeAsync<QualityEvalManifest>(stream, new JsonSerializerOptions
        {
            PropertyNameCaseInsensitive = true
        }, cancellationToken).ConfigureAwait(false);
    }

    private static async Task<string> ComputeFileSha256Async(string path, CancellationToken cancellationToken)
    {
        await using FileStream stream = File.OpenRead(path);
        byte[] hash = await SHA256.HashDataAsync(stream, cancellationToken).ConfigureAwait(false);
        return Convert.ToHexString(hash).ToLowerInvariant();
    }

    /// <summary>Matches the matrix fixture to an eval-set fixture by content hash, so quality
    /// is only attached when the benchmarked media is the eval-set media.</summary>
    private static async Task<QualityEvalFixture?> MatchFixtureAsync(
        QualityEvalManifest manifest,
        string fixturePath,
        string manifestDirectory,
        CancellationToken cancellationToken)
    {
        string fixtureHash = await ComputeFileSha256Async(fixturePath, cancellationToken).ConfigureAwait(false);
        foreach (QualityEvalFixture fixture in manifest.Fixtures)
        {
            if (!string.IsNullOrWhiteSpace(fixture.Sha256) &&
                string.Equals(fixture.Sha256, fixtureHash, StringComparison.OrdinalIgnoreCase))
            {
                return fixture;
            }

            if (string.IsNullOrWhiteSpace(fixture.AudioPath))
            {
                continue;
            }

            string audioPath = Path.IsPathRooted(fixture.AudioPath)
                ? fixture.AudioPath
                : Path.GetFullPath(Path.Join(manifestDirectory, fixture.AudioPath));
            if (File.Exists(audioPath))
            {
                string audioHash = await ComputeFileSha256Async(audioPath, cancellationToken).ConfigureAwait(false);
                if (string.Equals(audioHash, fixtureHash, StringComparison.OrdinalIgnoreCase))
                {
                    return fixture;
                }
            }
        }

        return null;
    }

    private static IReadOnlyList<string> ResolveStages(IReadOnlyList<string> requested)
    {
        if (requested.Count == 0)
        {
            return DubbingPipelineStages.ExtendedStageOrder;
        }

        var requestedSet = new HashSet<string>(requested, StringComparer.OrdinalIgnoreCase);
        string[] unknown = requested
            .Where(stage => !DubbingPipelineStages.ExtendedStageOrder.Contains(
                stage, StringComparer.OrdinalIgnoreCase))
            .ToArray();
        if (unknown.Length > 0)
        {
            throw new ArgumentException(
                $"Unknown pipeline stage(s): {string.Join(", ", unknown)}.",
                nameof(requested));
        }

        return DubbingPipelineStages.ExtendedStageOrder
            .Where(requestedSet.Contains)
            .ToArray();
    }
}
