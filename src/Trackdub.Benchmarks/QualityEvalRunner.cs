using System.Security.Cryptography;
using System.Text.Json;
using System.Text.Json.Serialization;
using Trackdub.Benchmarks.Metrics;
using Trackdub.Benchmarks.Reports;
using Trackdub.Contracts.Benchmarking;

namespace Trackdub.Benchmarks;

/// <summary>
/// Evaluates a quality eval manifest: reference transcripts/translations plus per-profile
/// results (baseline/challenger). Computes WER/CER (ASR) and chrF (translation) with pure C#
/// metrics, writes JSONL results, and emits a schema-v3 BenchmarkEvidenceReport carrying the
/// typed Quality block. The primary profile is "challenger" when present, else "baseline",
/// else the first profile; deltas are challenger minus baseline when both exist.
/// </summary>
public sealed class QualityEvalRunner
{
    private static readonly JsonSerializerOptions SerializerOptions = new()
    {
        PropertyNameCaseInsensitive = true,
        Converters =
        {
            new JsonStringEnumConverter()
        }
    };

    private const string BaselineProfileId = "baseline";
    private const string ChallengerProfileId = "challenger";

    public async Task<QualityEvalReport> RunAsync(
        QualityEvalOptions options,
        CancellationToken cancellationToken)
    {
        ArgumentNullException.ThrowIfNull(options);
        await using FileStream stream = File.OpenRead(options.ManifestPath);
        QualityEvalManifest? manifest = await JsonSerializer.DeserializeAsync<QualityEvalManifest>(
            stream,
            SerializerOptions,
            cancellationToken).ConfigureAwait(false);
        if (manifest is null)
        {
            throw new InvalidOperationException("Quality eval manifest could not be read.");
        }

        string evalSetSha256 = await ComputeSha256Async(options.ManifestPath, cancellationToken).ConfigureAwait(false);
        string manifestDirectory = Path.GetDirectoryName(options.ManifestPath) ?? Environment.CurrentDirectory;
        QualityEvalFixtureReport[] fixtureReports = await Task.WhenAll(
            manifest.Fixtures.Select(fixture => BuildFixtureReport(fixture, manifestDirectory, cancellationToken))).ConfigureAwait(false);
        QualityEvalAggregate aggregate = BuildAggregate(fixtureReports);

        var report = new QualityEvalReport(
            options.ManifestPath,
            options.ResultsPath,
            options.EvidencePath,
            fixtureReports,
            aggregate,
            DateTimeOffset.UtcNow);

        await WriteResultsAsync(report, cancellationToken).ConfigureAwait(false);
        BenchmarkEvidenceReport evidence = BuildEvidence(manifest, evalSetSha256, fixtureReports, aggregate);
        await BenchmarkReportExporter.ExportJsonAsync(evidence, options.EvidencePath, cancellationToken).ConfigureAwait(false);
        return report;
    }

    private static async Task<QualityEvalFixtureReport> BuildFixtureReport(
        QualityEvalFixture fixture,
        string manifestDirectory,
        CancellationToken cancellationToken)
    {
        string? fixtureSha256 = fixture.Sha256;
        if (fixtureSha256 is null && !string.IsNullOrWhiteSpace(fixture.AudioPath))
        {
            string audioPath = Path.IsPathRooted(fixture.AudioPath)
                ? fixture.AudioPath
                : Path.GetFullPath(Path.Join(manifestDirectory, fixture.AudioPath));
            if (File.Exists(audioPath))
            {
                fixtureSha256 = await ComputeSha256Async(audioPath, cancellationToken).ConfigureAwait(false);
            }
        }

        QualityEvalProfileReport[] profiles = fixture.Results
            .Select(result => new QualityEvalProfileReport(
                result.ProfileId,
                string.IsNullOrWhiteSpace(fixture.ReferenceTranscript) || result.Transcript is null
                    ? null
                    : TextErrorRate.WordErrorRate(fixture.ReferenceTranscript, result.Transcript),
                string.IsNullOrWhiteSpace(fixture.ReferenceTranscript) || result.Transcript is null
                    ? null
                    : TextErrorRate.CharacterErrorRate(fixture.ReferenceTranscript, result.Transcript),
                string.IsNullOrWhiteSpace(fixture.ReferenceTranslation) || result.Translation is null
                    ? null
                    : ChrFMetric.Score(fixture.ReferenceTranslation, result.Translation)))
            .ToArray();

        QualityEvalProfileReport? baseline = profiles.FirstOrDefault(profile =>
            profile.ProfileId.Equals(BaselineProfileId, StringComparison.OrdinalIgnoreCase));
        QualityEvalProfileReport? challenger = profiles.FirstOrDefault(profile =>
            profile.ProfileId.Equals(ChallengerProfileId, StringComparison.OrdinalIgnoreCase));
        QualityEvalComparison? comparison = baseline is null || challenger is null
            ? null
            : new QualityEvalComparison(
                Delta(challenger.WordErrorRate, baseline.WordErrorRate),
                Delta(challenger.CharacterErrorRate, baseline.CharacterErrorRate),
                Delta(challenger.ChrF, baseline.ChrF));

        return new QualityEvalFixtureReport(fixture.Id, fixtureSha256, profiles, comparison);
    }

    private static QualityEvalAggregate BuildAggregate(IReadOnlyList<QualityEvalFixtureReport> fixtureReports)
    {
        string? primaryProfileId = PrimaryProfileId(fixtureReports);
        QualityEvalProfileReport[] primary = fixtureReports
            .Select(fixture => fixture.Profiles.FirstOrDefault(profile => profile.ProfileId == primaryProfileId))
            .OfType<QualityEvalProfileReport>()
            .ToArray();
        QualityEvalComparison[] comparisons = fixtureReports
            .Select(fixture => fixture.Comparison)
            .OfType<QualityEvalComparison>()
            .ToArray();

        return new QualityEvalAggregate(
            fixtureReports.Count,
            Average(primary.Select(profile => profile.WordErrorRate)),
            Average(primary.Select(profile => profile.CharacterErrorRate)),
            Average(primary.Select(profile => profile.ChrF)),
            Average(comparisons.Select(comparison => comparison.WordErrorRateDelta)),
            Average(comparisons.Select(comparison => comparison.CharacterErrorRateDelta)),
            Average(comparisons.Select(comparison => comparison.ChrFDelta)));
    }

    private static BenchmarkEvidenceReport BuildEvidence(
        QualityEvalManifest manifest,
        string evalSetSha256,
        IReadOnlyList<QualityEvalFixtureReport> fixtureReports,
        QualityEvalAggregate aggregate)
    {
        string? primaryProfileId = PrimaryProfileId(fixtureReports);
        return new BenchmarkEvidenceReport
        {
            RunId = Guid.NewGuid(),
            Kind = BenchmarkEvidenceKind.Benchmark,
            Scenario = "quality-eval",
            RunMode = "manifest",
            Status = BenchmarkEvidenceStatus.Completed,
            CompletedAtUtc = DateTimeOffset.UtcNow,
            FixtureSha256 = evalSetSha256,
            Quality = new BenchmarkQualityEvidence
            {
                EvalSetId = manifest.EvalSetId,
                EvalSetSha256 = evalSetSha256,
                WordErrorRate = aggregate.AverageWordErrorRate,
                CharacterErrorRate = aggregate.AverageCharacterErrorRate,
                ChrF = aggregate.AverageChrF,
                WordErrorRateDelta = aggregate.AverageWordErrorRateDelta,
                CharacterErrorRateDelta = aggregate.AverageCharacterErrorRateDelta,
                ChrFDelta = aggregate.AverageChrFDelta,
                Fixtures = fixtureReports.Select(fixture =>
                {
                    QualityEvalProfileReport? primary = fixture.Profiles.FirstOrDefault(profile => profile.ProfileId == primaryProfileId);
                    return new BenchmarkQualityFixtureResult
                    {
                        FixtureId = fixture.FixtureId,
                        FixtureSha256 = fixture.FixtureSha256 ?? string.Empty,
                        WordErrorRate = primary?.WordErrorRate,
                        CharacterErrorRate = primary?.CharacterErrorRate,
                        ChrF = primary?.ChrF
                    };
                }).ToArray()
            }
        };
    }

    private static string? PrimaryProfileId(IReadOnlyList<QualityEvalFixtureReport> fixtureReports) =>
        fixtureReports.SelectMany(fixture => fixture.Profiles).Select(profile => profile.ProfileId)
            .FirstOrDefault(id => id.Equals(ChallengerProfileId, StringComparison.OrdinalIgnoreCase))
        ?? fixtureReports.SelectMany(fixture => fixture.Profiles).Select(profile => profile.ProfileId)
            .FirstOrDefault(id => id.Equals(BaselineProfileId, StringComparison.OrdinalIgnoreCase))
        ?? fixtureReports.SelectMany(fixture => fixture.Profiles).Select(profile => profile.ProfileId).FirstOrDefault();

    private static async Task WriteResultsAsync(QualityEvalReport report, CancellationToken cancellationToken)
    {
        string[] lines = report.Fixtures
            .SelectMany(fixture => fixture.Profiles.Select(profile => JsonSerializer.Serialize(new
            {
                fixture.FixtureId,
                profile.ProfileId,
                profile.WordErrorRate,
                profile.CharacterErrorRate,
                profile.ChrF
            })))
            .ToArray();
        await File.WriteAllLinesAsync(report.ResultsPath, lines, cancellationToken).ConfigureAwait(false);
    }

    private static async Task<string> ComputeSha256Async(string path, CancellationToken cancellationToken)
    {
        await using FileStream stream = File.OpenRead(path);
        byte[] hash = await SHA256.HashDataAsync(stream, cancellationToken).ConfigureAwait(false);
        return Convert.ToHexString(hash).ToLowerInvariant();
    }

    private static double? Delta(double? left, double? right) =>
        left is double leftValue && right is double rightValue ? leftValue - rightValue : null;

    private static double? Average(IEnumerable<double?> values)
    {
        double[] concrete = values.OfType<double>().ToArray();
        return concrete.Length == 0 ? null : concrete.Average();
    }
}
