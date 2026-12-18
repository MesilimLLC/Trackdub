using System.Security.Cryptography;
using System.Text.Json;
using Trackdub.Application.Dubbing;
using Trackdub.Application.Transcripts;
using Trackdub.Benchmarks.Metrics;
using Trackdub.Contracts.Benchmarking;
using Trackdub.Domain.StageRuns;
using Trackdub.Infrastructure.Persistence.Repositories;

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
        var qualityFixtureMatches = new Dictionary<string, QualityEvalFixtureMatch>(StringComparer.OrdinalIgnoreCase);
        if (!string.IsNullOrWhiteSpace(options.QualityEvalSetPath))
        {
            qualityManifest = await LoadQualityManifestAsync(options.QualityEvalSetPath, cancellationToken).ConfigureAwait(false);
            if (qualityManifest is null)
            {
                throw new InvalidDataException("Quality eval set manifest could not be read.");
            }

            QualityEvalRunner.ValidateManifest(qualityManifest);
            qualityManifestSha = await ComputeFileSha256Async(options.QualityEvalSetPath, cancellationToken).ConfigureAwait(false);
            string manifestDirectory = Path.GetDirectoryName(Path.GetFullPath(options.QualityEvalSetPath)) ?? Environment.CurrentDirectory;
            QualityEvalFixtureMatch[] audioMatches = await FindAudioMatchesAsync(
                qualityManifest,
                options.FixturePath,
                manifestDirectory,
                cancellationToken).ConfigureAwait(false);
            if (audioMatches.Length == 0)
            {
                string fixtureHash = await ComputeFileSha256Async(options.FixturePath, cancellationToken).ConfigureAwait(false);
                throw new InvalidDataException(
                    $"Quality eval set '{qualityManifest.EvalSetId}' has no fixture matching audio SHA-256 '{fixtureHash}'.");
            }

            foreach (string stage in selectedStages.Where(IsQualityScorableStage))
            {
                QualityEvalFixtureMatch? match = SelectStageFixture(
                    audioMatches,
                    stage,
                    options.TargetLanguage);
                if (match is not null)
                {
                    qualityFixtureMatches[stage] = match;
                }
            }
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

            qualityFixtureMatches.TryGetValue(stage, out QualityEvalFixtureMatch? qualityFixtureMatch);
            if (qualityFixtureMatch is not null && qualityManifest is not null && !options.Mock && !options.DryRun &&
                evidence.Status == BenchmarkEvidenceStatus.Completed && runner.LastProjectRoot is not null &&
                options.RunCount > 0)
            {
                ValidateMeasuredFixtureHash(qualityFixtureMatch, evidence.FixtureSha256);
                // Iterations are 1-based (run_1..run_N) and each iteration project root is a
                // "project.trackdub" directory holding trackdub.db (see MeasureRunsAsync).
                string iterationProjectRoot = Path.Join(
                    runner.LastProjectRoot,
                    $"run_{options.RunCount}",
                    "project.trackdub");
                StageQualityScores? scores = await StageQualityEvaluator.EvaluateAsync(
                    iterationProjectRoot, stage, qualityFixtureMatch.Fixture, options.TargetLanguage, cancellationToken).ConfigureAwait(false);
                if (scores is not null)
                {
                    evidence = BuildQualityEvidence(evidence, qualityManifest, qualityManifestSha!, qualityFixtureMatch, scores);
                    await runner.SaveEnrichedEvidenceAsync(evidence, cancellationToken).ConfigureAwait(false);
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

    internal static BenchmarkEvidenceReport BuildQualityEvidence(
        BenchmarkEvidenceReport evidence,
        QualityEvalManifest manifest,
        string manifestSha256,
        QualityEvalFixtureMatch match,
        StageQualityScores scores) =>
        BenchmarkEvidenceRepository.Sanitize(evidence with
        {
            Quality = new BenchmarkQualityEvidence
            {
                EvalSetId = manifest.EvalSetId,
                EvalSetSha256 = manifestSha256,
                WordErrorRate = scores.WordErrorRate,
                CharacterErrorRate = scores.CharacterErrorRate,
                ChrF = scores.ChrF,
                Fixtures =
                [
                    new BenchmarkQualityFixtureResult
                    {
                        FixtureId = match.Fixture.Id,
                        FixtureSha256 = match.Sha256,
                        WordErrorRate = scores.WordErrorRate,
                        CharacterErrorRate = scores.CharacterErrorRate,
                        ChrF = scores.ChrF
                    }
                ]
            }
        });

    internal static void ValidateMeasuredFixtureHash(QualityEvalFixtureMatch match, string? measuredFixtureSha256)
    {
        if (!match.Sha256.Equals(measuredFixtureSha256, StringComparison.OrdinalIgnoreCase))
        {
            throw new InvalidDataException(
                $"The matrix measured audio SHA-256 '{measuredFixtureSha256 ?? "<missing>"}', which does not match the quality fixture SHA-256 '{match.Sha256}'.");
        }
    }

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
    internal static async Task<QualityEvalFixtureMatch?> MatchFixtureAsync(
        QualityEvalManifest manifest,
        string fixturePath,
        string manifestDirectory,
        CancellationToken cancellationToken,
        string? stage = null,
        string? targetLanguage = null)
    {
        QualityEvalFixtureMatch[] matches = await FindAudioMatchesAsync(
            manifest,
            fixturePath,
            manifestDirectory,
            cancellationToken).ConfigureAwait(false);
        return SelectStageFixture(matches, stage, targetLanguage);
    }

    private static async Task<QualityEvalFixtureMatch[]> FindAudioMatchesAsync(
        QualityEvalManifest manifest,
        string fixturePath,
        string manifestDirectory,
        CancellationToken cancellationToken)
    {
        string fixtureHash = await ComputeFileSha256Async(fixturePath, cancellationToken).ConfigureAwait(false);
        var matches = new List<QualityEvalFixtureMatch>();
        foreach (QualityEvalFixture fixture in manifest.Fixtures)
        {
            string? declaredHash = string.IsNullOrWhiteSpace(fixture.Sha256) ? null : fixture.Sha256.Trim();
            if (declaredHash is null && string.IsNullOrWhiteSpace(fixture.AudioPath))
            {
                continue;
            }

            string? audioHash = null;
            if (!string.IsNullOrWhiteSpace(fixture.AudioPath))
            {
                string audioPath = Path.IsPathRooted(fixture.AudioPath)
                    ? fixture.AudioPath
                    : Path.GetFullPath(Path.Join(manifestDirectory, fixture.AudioPath));
                if (File.Exists(audioPath))
                {
                    audioHash = await ComputeFileSha256Async(audioPath, cancellationToken).ConfigureAwait(false);
                    if (declaredHash is not null && !declaredHash.Equals(audioHash, StringComparison.OrdinalIgnoreCase))
                    {
                        throw new InvalidDataException($"Quality fixture '{fixture.Id}' SHA-256 does not match its audio file.");
                    }
                }
            }

            string? verifiedHash = audioHash ?? declaredHash;
            if (verifiedHash is not null && verifiedHash.Equals(fixtureHash, StringComparison.OrdinalIgnoreCase))
            {
                matches.Add(new QualityEvalFixtureMatch(fixture with { Sha256 = fixtureHash }, fixtureHash));
            }
        }

        return matches.ToArray();
    }

    private static QualityEvalFixtureMatch? SelectStageFixture(
        IReadOnlyCollection<QualityEvalFixtureMatch> matches,
        string? stage,
        string? targetLanguage)
    {
        if (matches.Count == 0 || stage is null)
        {
            return SelectUniqueMatch(matches, stage);
        }

        IEnumerable<QualityEvalFixtureMatch> stageMatches = matches;
        if (stage.Equals(StageNames.Asr, StringComparison.OrdinalIgnoreCase))
        {
            stageMatches = stageMatches.Where(match => match.Fixture.ReferenceTranscript is not null);
        }
        else if (stage.Equals(StageNames.Translation, StringComparison.OrdinalIgnoreCase))
        {
            stageMatches = stageMatches.Where(match => match.Fixture.ReferenceTranslation is not null);
            if (!string.IsNullOrWhiteSpace(targetLanguage))
            {
                string expectedLanguage = TranscriptWorkflowUtilities.NormalizeTranslationTargetLanguageCode(targetLanguage);
                QualityEvalFixtureMatch[] exactLanguageMatches = stageMatches
                    .Where(match => !string.IsNullOrWhiteSpace(match.Fixture.TargetLanguage) &&
                        TranscriptWorkflowUtilities.NormalizeTranslationTargetLanguageCode(match.Fixture.TargetLanguage)
                            .Equals(expectedLanguage, StringComparison.OrdinalIgnoreCase))
                    .ToArray();
                stageMatches = exactLanguageMatches.Length > 0
                    ? exactLanguageMatches
                    : stageMatches.Where(match => string.IsNullOrWhiteSpace(match.Fixture.TargetLanguage));
            }
        }

        QualityEvalFixtureMatch[] filteredMatches = stageMatches.ToArray();
        if (filteredMatches.Length == 0)
        {
            return null;
        }

        return SelectUniqueMatch(filteredMatches, stage);
    }

    private static bool IsQualityScorableStage(string stage) =>
        stage.Equals(StageNames.Asr, StringComparison.OrdinalIgnoreCase) ||
        stage.Equals(StageNames.Translation, StringComparison.OrdinalIgnoreCase);

    private static QualityEvalFixtureMatch? SelectUniqueMatch(
        IReadOnlyCollection<QualityEvalFixtureMatch> matches,
        string? stage)
    {
        if (matches.Count > 1)
        {
            throw new InvalidDataException(
                $"Multiple quality eval fixtures match the audio for stage '{stage ?? "unspecified"}'; disambiguate the manifest entries.");
        }

        return matches.FirstOrDefault();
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

internal sealed record QualityEvalFixtureMatch(QualityEvalFixture Fixture, string Sha256);
