using System.Text.Json;

namespace Trackdub.Benchmarks.Portable.Quality;

/// <summary>
/// CLI entry point for <c>quality-corpus</c> subcommands:
/// <list type="bullet">
/// <item><c>quality-corpus validate --evalset &lt;path&gt; [--rubric &lt;path&gt;] [--annotations-dir &lt;dir&gt;]</c></item>
/// <item><c>quality-corpus score --stage &lt;stage&gt; --evalset &lt;path&gt; --rubric &lt;path&gt; --fixture-id &lt;id&gt; --annotation &lt;ref.json&gt; --candidate &lt;path&gt; --output &lt;path&gt; [--baseline &lt;path&gt;]</c></item>
/// <item><c>quality-corpus init-rubric --output &lt;path&gt;</c></item>
/// </list>
/// </summary>
public static class QualityCorpusCli
{
    public const string Usage =
        "quality-corpus <validate|score|init-rubric> [options]\n" +
        "  validate    --evalset <evalset.json> [--rubric <rubric.json>] [--annotations-dir <dir>]\n" +
        "  score       --stage <asr|vad|diarization|forced-alignment|translation|...> --evalset <evalset.json> --rubric <rubric.json> --fixture-id <id> --annotation <reference.json> --candidate <candidate.json> --output <quality.json> [--baseline <baseline.json>]\n" +
        "  init-rubric --output <rubric.json>";

    public static async Task<int> RunCliAsync(
        string[] args,
        TextWriter output,
        TextWriter error,
        CancellationToken cancellationToken)
    {
        ArgumentNullException.ThrowIfNull(args);
        ArgumentNullException.ThrowIfNull(output);
        ArgumentNullException.ThrowIfNull(error);

        if (args.Length == 0 || args[0] is "--help" or "-h")
        {
            output.WriteLine(Usage);
            return 0;
        }

        string subcommand = args[0].Trim().ToLowerInvariant();
        string[] rest = args[1..];

        return subcommand switch
        {
            "validate" => await RunValidateAsync(rest, output, error, cancellationToken).ConfigureAwait(false),
            "score" => await RunScoreAsync(rest, output, error, cancellationToken).ConfigureAwait(false),
            "init-rubric" => await RunInitRubricAsync(rest, output, error, cancellationToken).ConfigureAwait(false),
            _ => WriteUnknownSubcommand(subcommand, error),
        };
    }

    private static int WriteUnknownSubcommand(string subcommand, TextWriter error)
    {
        error.WriteLine($"Unknown quality-corpus subcommand '{subcommand}'.");
        error.WriteLine(Usage);
        return 1;
    }

    private static async Task<int> RunInitRubricAsync(
        string[] args,
        TextWriter output,
        TextWriter error,
        CancellationToken cancellationToken)
    {
        string? outputPath = null;
        for (int i = 0; i < args.Length; i++)
        {
            if (args[i] is "--output" && i + 1 < args.Length)
            {
                outputPath = args[++i];
            }
            else if (args[i] is "--help" or "-h")
            {
                output.WriteLine(Usage);
                return 0;
            }
            else
            {
                error.WriteLine($"Unknown or incomplete option '{args[i]}'.");
                return 1;
            }
        }

        if (string.IsNullOrWhiteSpace(outputPath))
        {
            error.WriteLine("--output is required.");
            return 1;
        }

        QualityRubric rubric = QualityRubric.CreateDefaultPilot();
        string json = JsonSerializer.Serialize(rubric, QualityCorpusJson.Options);
        string? dir = Path.GetDirectoryName(Path.GetFullPath(outputPath));
        if (!string.IsNullOrWhiteSpace(dir))
        {
            Directory.CreateDirectory(dir);
        }
        await File.WriteAllTextAsync(outputPath, json, cancellationToken).ConfigureAwait(false);
        string sha = QualityCorpusValidator.ComputeUtf8Sha256(json);
        output.WriteLine($"Wrote rubric '{rubric.RubricId}' to {outputPath} (sha256: {sha}).");
        return 0;
    }

    private static async Task<int> RunValidateAsync(
        string[] args,
        TextWriter output,
        TextWriter error,
        CancellationToken cancellationToken)
    {
        string? evalSetPath = null;
        string? rubricPath = null;
        string? annotationsDir = null;

        for (int i = 0; i < args.Length; i++)
        {
            if (args[i] is "--help" or "-h")
            {
                output.WriteLine(Usage);
                return 0;
            }
            if (i + 1 >= args.Length)
            {
                error.WriteLine($"Missing value for '{args[i]}'.");
                return 1;
            }
            string val = args[++i];
            switch (args[i - 1])
            {
                case "--evalset": evalSetPath = val; break;
                case "--rubric": rubricPath = val; break;
                case "--annotations-dir": annotationsDir = val; break;
                default:
                    error.WriteLine($"Unknown option '{args[i - 1]}'.");
                    return 1;
            }
        }

        if (string.IsNullOrWhiteSpace(evalSetPath) || !File.Exists(evalSetPath))
        {
            error.WriteLine("--evalset must point to an existing JSON file.");
            return 1;
        }

        string evalJson = await File.ReadAllTextAsync(evalSetPath, cancellationToken).ConfigureAwait(false);
        QualityEvalSetManifest? evalSet = JsonSerializer.Deserialize<QualityEvalSetManifest>(evalJson, QualityCorpusJson.Options);
        if (evalSet is null)
        {
            error.WriteLine("Failed to deserialize evalset JSON.");
            return 1;
        }

        bool ok = true;
        QualityValidationResult evalResult = QualityCorpusValidator.ValidateEvalSet(evalSet);
        string evalSha = await QualityCorpusValidator.ComputeFileSha256Async(evalSetPath, cancellationToken).ConfigureAwait(false);
        output.WriteLine($"EvalSet '{evalSet.EvalSetId}' (sha256: {evalSha}): {evalSet.Entries.Count} entries.");
        foreach (string w in evalResult.Warnings)
        {
            output.WriteLine($"  WARN: {w}");
        }
        foreach (string e in evalResult.Errors)
        {
            error.WriteLine($"  ERROR: {e}");
            ok = false;
        }

        if (!string.IsNullOrWhiteSpace(rubricPath))
        {
            if (!File.Exists(rubricPath))
            {
                error.WriteLine($"Rubric file not found: {rubricPath}");
                return 1;
            }
            string rubricJson = await File.ReadAllTextAsync(rubricPath, cancellationToken).ConfigureAwait(false);
            QualityRubric? rubric = JsonSerializer.Deserialize<QualityRubric>(rubricJson, QualityCorpusJson.Options);
            if (rubric is null)
            {
                error.WriteLine("Failed to deserialize rubric JSON.");
                return 1;
            }
            QualityValidationResult rubricResult = QualityCorpusValidator.ValidateRubric(rubric);
            string rubricSha = await QualityCorpusValidator.ComputeFileSha256Async(rubricPath, cancellationToken).ConfigureAwait(false);
            output.WriteLine($"Rubric '{rubric.RubricId}' (sha256: {rubricSha}).");
            foreach (string w in rubricResult.Warnings)
            {
                output.WriteLine($"  WARN: {w}");
            }
            foreach (string e in rubricResult.Errors)
            {
                error.WriteLine($"  ERROR: {e}");
                ok = false;
            }
        }

        if (!string.IsNullOrWhiteSpace(annotationsDir))
        {
            foreach (QualityEvalSetEntry entry in evalSet.Entries)
            {
                string refPath = Path.Join(annotationsDir, entry.FixtureId, entry.AnnotationRevision, "reference.json");
                if (!File.Exists(refPath))
                {
                    if (QualityAnnotationStatuses.IsGold(entry.AnnotationStatus))
                    {
                        error.WriteLine($"  ERROR: Missing gold annotation file: {refPath}");
                        ok = false;
                    }
                    else
                    {
                        output.WriteLine($"  WARN: Annotation file not yet present for '{entry.FixtureId}' ({entry.AnnotationStatus}): {refPath}");
                    }
                    continue;
                }

                string refJson = await File.ReadAllTextAsync(refPath, cancellationToken).ConfigureAwait(false);
                QualityAnnotationReference? annotation = JsonSerializer.Deserialize<QualityAnnotationReference>(refJson, QualityCorpusJson.Options);
                if (annotation is null)
                {
                    error.WriteLine($"  ERROR: Failed to deserialize annotation: {refPath}");
                    ok = false;
                    continue;
                }
                string refSha = await QualityCorpusValidator.ComputeFileSha256Async(refPath, cancellationToken).ConfigureAwait(false);
                QualityValidationResult refResult = QualityCorpusValidator.ValidateAnnotationAgainstEntry(entry, annotation, refSha);
                foreach (string e in refResult.Errors)
                {
                    error.WriteLine($"  ERROR ({entry.FixtureId}): {e}");
                    ok = false;
                }
            }
        }

        output.WriteLine(ok ? "Validation PASSED." : "Validation FAILED.");
        return ok ? 0 : 2;
    }

    private static async Task<int> RunScoreAsync(
        string[] args,
        TextWriter output,
        TextWriter error,
        CancellationToken cancellationToken)
    {
        string? stage = null;
        string? evalSetPath = null;
        string? rubricPath = null;
        string? fixtureId = null;
        string? annotationPath = null;
        string? candidatePath = null;
        string? outputPath = null;
        string? baselinePath = null;

        for (int i = 0; i < args.Length; i++)
        {
            if (args[i] is "--help" or "-h")
            {
                output.WriteLine(Usage);
                return 0;
            }
            if (i + 1 >= args.Length)
            {
                error.WriteLine($"Missing value for '{args[i]}'.");
                return 1;
            }
            string val = args[++i];
            switch (args[i - 1])
            {
                case "--stage": stage = val; break;
                case "--evalset": evalSetPath = val; break;
                case "--rubric": rubricPath = val; break;
                case "--fixture-id": fixtureId = val; break;
                case "--annotation": annotationPath = val; break;
                case "--candidate": candidatePath = val; break;
                case "--output": outputPath = val; break;
                case "--baseline": baselinePath = val; break;
                default:
                    error.WriteLine($"Unknown option '{args[i - 1]}'.");
                    return 1;
            }
        }

        if (string.IsNullOrWhiteSpace(stage) ||
            string.IsNullOrWhiteSpace(evalSetPath) ||
            string.IsNullOrWhiteSpace(rubricPath) ||
            string.IsNullOrWhiteSpace(fixtureId) ||
            string.IsNullOrWhiteSpace(annotationPath) ||
            string.IsNullOrWhiteSpace(candidatePath) ||
            string.IsNullOrWhiteSpace(outputPath))
        {
            error.WriteLine("Required options: --stage, --evalset, --rubric, --fixture-id, --annotation, --candidate, --output.");
            return 1;
        }

        // Read each input file once, hash the exact bytes read, and deserialize from those same bytes (avoids TOCTOU).
        byte[] evalBytes = await File.ReadAllBytesAsync(evalSetPath, cancellationToken).ConfigureAwait(false);
        byte[] rubricBytes = await File.ReadAllBytesAsync(rubricPath, cancellationToken).ConfigureAwait(false);
        byte[] annotationBytes = await File.ReadAllBytesAsync(annotationPath, cancellationToken).ConfigureAwait(false);
        byte[] candidateBytes = await File.ReadAllBytesAsync(candidatePath, cancellationToken).ConfigureAwait(false);

        QualityEvalSetManifest? evalSet = JsonSerializer.Deserialize<QualityEvalSetManifest>(evalBytes, QualityCorpusJson.Options);
        QualityRubric? rubric = JsonSerializer.Deserialize<QualityRubric>(rubricBytes, QualityCorpusJson.Options);
        QualityAnnotationReference? annotation = JsonSerializer.Deserialize<QualityAnnotationReference>(annotationBytes, QualityCorpusJson.Options);
        QualityCandidateOutput? candidate = JsonSerializer.Deserialize<QualityCandidateOutput>(candidateBytes, QualityCorpusJson.Options);

        if (evalSet is null || rubric is null || annotation is null || candidate is null)
        {
            error.WriteLine("Failed to deserialize one or more input JSON files.");
            return 1;
        }

        QualityEvalSetEntry? entry = evalSet.Entries.FirstOrDefault(e =>
            string.Equals(e.FixtureId, fixtureId, StringComparison.OrdinalIgnoreCase));
        if (entry is null)
        {
            error.WriteLine($"Fixture '{fixtureId}' not found in evalset '{evalSet.EvalSetId}'.");
            return 1;
        }

        QualityBaselineManifest? baseline = null;
        if (!string.IsNullOrWhiteSpace(baselinePath))
        {
            byte[] baselineBytes = await File.ReadAllBytesAsync(baselinePath, cancellationToken).ConfigureAwait(false);
            baseline = JsonSerializer.Deserialize<QualityBaselineManifest>(baselineBytes, QualityCorpusJson.Options);
        }

        string evalSha = Convert.ToHexString(System.Security.Cryptography.SHA256.HashData(evalBytes)).ToLowerInvariant();
        string rubricSha = Convert.ToHexString(System.Security.Cryptography.SHA256.HashData(rubricBytes)).ToLowerInvariant();
        string annotationSha = Convert.ToHexString(System.Security.Cryptography.SHA256.HashData(annotationBytes)).ToLowerInvariant();

        QualityScoreReport report = QualityStageScorer.Score(
            stage, evalSet, evalSha, entry, rubric, rubricSha, annotation, annotationSha, candidate, baseline);

        string? dir = Path.GetDirectoryName(Path.GetFullPath(outputPath));
        if (!string.IsNullOrWhiteSpace(dir))
        {
            Directory.CreateDirectory(dir);
        }
        await File.WriteAllTextAsync(
            outputPath,
            JsonSerializer.Serialize(report, QualityCorpusJson.Options),
            cancellationToken).ConfigureAwait(false);

        output.WriteLine($"Scored '{stage}' on fixture '{fixtureId}': QualityStatus={report.QualityStatus}");
        output.WriteLine($"  Report: {outputPath}");
        return report.QualityStatus == QualityGateStatuses.Fail ? 2 : 0;
    }
}
