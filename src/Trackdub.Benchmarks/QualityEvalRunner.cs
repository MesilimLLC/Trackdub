using System.Security.Cryptography;
using System.Text.Json;
using System.Text.Json.Serialization;
using Trackdub.Benchmarks.Metrics;
using Trackdub.Benchmarks.Reports;
using Trackdub.Contracts.Benchmarking;
using Trackdub.Infrastructure.Persistence.Repositories;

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
        string manifestPath = Path.GetFullPath(options.ManifestPath);
        string resultsPath = Path.GetFullPath(options.ResultsPath);
        string evidencePath = Path.GetFullPath(options.EvidencePath);
        if (PathsResolveToSameFile(resultsPath, evidencePath) ||
            PathsResolveToSameFile(resultsPath, manifestPath) ||
            PathsResolveToSameFile(evidencePath, manifestPath))
        {
            throw new ArgumentException("Quality-eval manifest, results, and evidence paths must be different.", nameof(options));
        }

        await using FileStream stream = File.OpenRead(manifestPath);
        QualityEvalManifest? manifest = await JsonSerializer.DeserializeAsync<QualityEvalManifest>(
            stream,
            SerializerOptions,
            cancellationToken).ConfigureAwait(false);
        if (manifest is null)
        {
            throw new InvalidOperationException("Quality eval manifest could not be read.");
        }

        ValidateManifest(manifest);
        string manifestDirectory = Path.GetDirectoryName(manifestPath) ?? Environment.CurrentDirectory;
        ValidateOutputPathsDoNotAliasAudio(resultsPath, evidencePath, manifest, manifestDirectory);
        string evalSetSha256 = await ComputeSha256Async(manifestPath, cancellationToken).ConfigureAwait(false);
        QualityEvalFixtureReport[] fixtureReports = await Task.WhenAll(
            manifest.Fixtures.Select(fixture => BuildFixtureReport(fixture, manifestDirectory, cancellationToken))).ConfigureAwait(false);
        QualityEvalAggregate aggregate = BuildAggregate(fixtureReports);
        if (aggregate.ScoredFixtureCount == 0)
        {
            throw new InvalidDataException("Quality eval manifest contains no scoreable results.");
        }

        var report = new QualityEvalReport(
            manifestPath,
            resultsPath,
            evidencePath,
            fixtureReports,
            aggregate,
            DateTimeOffset.UtcNow);

        await WriteResultsAsync(report, cancellationToken).ConfigureAwait(false);
        BenchmarkEvidenceReport evidence = BuildEvidence(manifest, evalSetSha256, fixtureReports, aggregate);
        await WriteAtomicallyAsync(
            evidencePath,
            tempPath => BenchmarkReportExporter.ExportJsonAsync(
                BenchmarkEvidenceRepository.Sanitize(evidence),
                tempPath,
                cancellationToken),
            cancellationToken).ConfigureAwait(false);
        return report;
    }

    private static async Task<QualityEvalFixtureReport> BuildFixtureReport(
        QualityEvalFixture fixture,
        string manifestDirectory,
        CancellationToken cancellationToken)
    {
        string? fixtureSha256 = string.IsNullOrWhiteSpace(fixture.Sha256) ? null : fixture.Sha256.Trim();
        if (!string.IsNullOrWhiteSpace(fixture.AudioPath))
        {
            string audioPath = Path.IsPathRooted(fixture.AudioPath)
                ? fixture.AudioPath
                : Path.GetFullPath(Path.Join(manifestDirectory, fixture.AudioPath));
            if (File.Exists(audioPath))
            {
                string actualSha256 = await ComputeSha256Async(audioPath, cancellationToken).ConfigureAwait(false);
                if (fixtureSha256 is not null &&
                    !fixtureSha256.Equals(actualSha256, StringComparison.OrdinalIgnoreCase))
                {
                    throw new InvalidDataException($"Fixture '{fixture.Id}' SHA-256 does not match its audio file.");
                }

                fixtureSha256 = actualSha256;
            }
        }

        QualityEvalProfileReport[] profiles = fixture.Results
            .Select(result =>
            {
                string profileId = result.ProfileId.Trim();
                return new QualityEvalProfileReport(
                    profileId,
                    fixture.ReferenceTranscript is null || result.Transcript is null
                        ? null
                        : TextErrorRate.WordErrorRate(fixture.ReferenceTranscript, result.Transcript),
                    fixture.ReferenceTranscript is null || result.Transcript is null
                        ? null
                        : TextErrorRate.CharacterErrorRate(fixture.ReferenceTranscript, result.Transcript),
                    fixture.ReferenceTranslation is null || result.Translation is null
                        ? null
                        : ChrFMetric.Score(fixture.ReferenceTranslation, result.Translation));
            })
            .ToArray();

        QualityEvalProfileReport? baseline = FindProfile(profiles, BaselineProfileId);
        QualityEvalProfileReport? challenger = FindProfile(profiles, ChallengerProfileId);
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
        QualityEvalProfileReport?[] primary = fixtureReports
            .Select(PrimaryProfile)
            .ToArray();
        QualityEvalComparison[] comparisons = fixtureReports
            .Select(fixture => fixture.Comparison)
            .OfType<QualityEvalComparison>()
            .ToArray();

        return new QualityEvalAggregate(
            fixtureReports.Count,
            Average(primary.Select(profile => profile?.WordErrorRate)),
            Average(primary.Select(profile => profile?.CharacterErrorRate)),
            Average(primary.Select(profile => profile?.ChrF)),
            Average(comparisons.Select(comparison => comparison.WordErrorRateDelta)),
            Average(comparisons.Select(comparison => comparison.CharacterErrorRateDelta)),
            Average(comparisons.Select(comparison => comparison.ChrFDelta)))
        {
            ScoredFixtureCount = primary.Count(profile =>
                profile is not null &&
                (profile.WordErrorRate is not null || profile.CharacterErrorRate is not null || profile.ChrF is not null))
        };
    }

    private static BenchmarkEvidenceReport BuildEvidence(
        QualityEvalManifest manifest,
        string evalSetSha256,
        IReadOnlyList<QualityEvalFixtureReport> fixtureReports,
        QualityEvalAggregate aggregate)
    {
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
                    QualityEvalProfileReport? primary = PrimaryProfile(fixture);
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

    private static QualityEvalProfileReport? PrimaryProfile(QualityEvalFixtureReport fixture) =>
        FindProfile(fixture.Profiles, ChallengerProfileId)
        ?? FindProfile(fixture.Profiles, BaselineProfileId)
        ?? (fixture.Profiles.Count > 0 ? fixture.Profiles[0] : null);

    private static QualityEvalProfileReport? FindProfile(
        IReadOnlyList<QualityEvalProfileReport> profiles,
        string profileId)
    {
        for (int index = 0; index < profiles.Count; index++)
        {
            QualityEvalProfileReport profile = profiles[index];
            if (profile.ProfileId.Equals(profileId, StringComparison.OrdinalIgnoreCase))
            {
                return profile;
            }
        }

        return null;
    }

    internal static void ValidateManifest(QualityEvalManifest manifest)
    {
        if (string.IsNullOrWhiteSpace(manifest.EvalSetId))
        {
            throw new InvalidDataException("Quality eval manifest requires a non-empty evalSetId.");
        }

        if (manifest.Fixtures is null)
        {
            throw new InvalidDataException("Quality eval manifest requires a fixtures collection.");
        }

        if (manifest.Fixtures.Count == 0)
        {
            throw new InvalidDataException("Quality eval manifest requires at least one fixture.");
        }

        for (int fixtureIndex = 0; fixtureIndex < manifest.Fixtures.Count; fixtureIndex++)
        {
            QualityEvalFixture? fixture = manifest.Fixtures[fixtureIndex];
            if (fixture is null || string.IsNullOrWhiteSpace(fixture.Id))
            {
                throw new InvalidDataException($"Quality eval fixture at index {fixtureIndex} requires a non-empty id.");
            }

            if (fixture.Results is null)
            {
                throw new InvalidDataException($"Quality eval fixture '{fixture.Id}' requires a results collection.");
            }

            string? sha256 = string.IsNullOrWhiteSpace(fixture.Sha256) ? null : fixture.Sha256.Trim();
            if (sha256 is not null &&
                (sha256.Length != 64 || !sha256.All(Uri.IsHexDigit)))
            {
                throw new InvalidDataException($"Quality eval fixture '{fixture.Id}' sha256 must contain 64 hexadecimal characters.");
            }

            var profileIds = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
            for (int resultIndex = 0; resultIndex < fixture.Results.Count; resultIndex++)
            {
                QualityEvalResultInput? result = fixture.Results[resultIndex];
                if (result is null || string.IsNullOrWhiteSpace(result.ProfileId))
                {
                    throw new InvalidDataException($"Quality eval fixture '{fixture.Id}' result at index {resultIndex} requires a non-empty profileId.");
                }

                if (!profileIds.Add(result.ProfileId.Trim()))
                {
                    throw new InvalidDataException($"Quality eval fixture '{fixture.Id}' contains duplicate profileId '{result.ProfileId}'.");
                }
            }
        }
    }

    private static void ValidateOutputPathsDoNotAliasAudio(
        string resultsPath,
        string evidencePath,
        QualityEvalManifest manifest,
        string manifestDirectory)
    {
        foreach (QualityEvalFixture fixture in manifest.Fixtures)
        {
            if (string.IsNullOrWhiteSpace(fixture.AudioPath))
            {
                continue;
            }

            string audioPath = Path.IsPathRooted(fixture.AudioPath)
                ? Path.GetFullPath(fixture.AudioPath)
                : Path.GetFullPath(Path.Join(manifestDirectory, fixture.AudioPath));
            if (File.Exists(audioPath) &&
                (PathsResolveToSameFile(resultsPath, audioPath) || PathsResolveToSameFile(evidencePath, audioPath)))
            {
                throw new ArgumentException(
                    $"Quality-eval output paths must not alias fixture audio '{fixture.Id}'.",
                    nameof(manifest));
            }
        }
    }

    private static bool PathsResolveToSameFile(string first, string second)
    {
        StringComparer comparer = OperatingSystem.IsWindows() || OperatingSystem.IsMacOS()
            ? StringComparer.OrdinalIgnoreCase
            : StringComparer.Ordinal;
        return comparer.Equals(ResolvePathLinks(first), ResolvePathLinks(second));
    }

    private static string ResolvePathLinks(string path)
    {
        string fullPath = Path.GetFullPath(path);
        string root = Path.GetPathRoot(fullPath) ?? string.Empty;
        string current = root;
        foreach (string component in fullPath[root.Length..].Split(
                     [Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar],
                     StringSplitOptions.RemoveEmptyEntries))
        {
            string candidate = Path.Join(current, component);
            FileSystemInfo entry = Directory.Exists(candidate)
                ? new DirectoryInfo(candidate)
                : new FileInfo(candidate);
            FileSystemInfo? linkTarget;
            try
            {
                linkTarget = entry.ResolveLinkTarget(returnFinalTarget: true);
            }
            catch (Exception exception) when (exception is IOException or UnauthorizedAccessException)
            {
                linkTarget = null;
            }

            current = linkTarget is null
                ? candidate
                : ResolvePathLinks(linkTarget.FullName);
        }

        return Path.GetFullPath(current);
    }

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
        await WriteAtomicallyAsync(
            report.ResultsPath,
            tempPath => File.WriteAllLinesAsync(tempPath, lines, cancellationToken),
            cancellationToken).ConfigureAwait(false);
    }

    private static async Task WriteAtomicallyAsync(
        string destinationPath,
        Func<string, Task> write,
        CancellationToken cancellationToken)
    {
        string directory = Path.GetDirectoryName(destinationPath) ?? Environment.CurrentDirectory;
        Directory.CreateDirectory(directory);
        string tempPath = Path.Join(directory, $".{Path.GetFileName(destinationPath)}.{Guid.NewGuid():N}.tmp");
        try
        {
            cancellationToken.ThrowIfCancellationRequested();
            await write(tempPath).ConfigureAwait(false);
            File.Move(tempPath, destinationPath, overwrite: true);
        }
        finally
        {
            if (File.Exists(tempPath))
            {
                File.Delete(tempPath);
            }
        }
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
