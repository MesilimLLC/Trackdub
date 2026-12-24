using System.Text;
using System.Text.Json;
using Trackdub.Inference.Runtime.ModelManifest;

namespace Trackdub.Benchmarks.Portable;

/// <summary>
/// Dynamically discovers the bundled model catalog and joins raw
/// <see cref="PortableBenchmarkReport"/> JSON files into one sortable
/// compatibility and recommendation matrix (<c>compatibility-matrix.json</c> + <c>.md</c>).
/// </summary>
public static class CatalogMatrixGenerator
{
    public const string Usage =
        "catalog-matrix --evidence-dir <dir> --output-dir <dir> [--manifest <path>]";

    public static async Task<int> RunCliAsync(
        string[] args,
        TextWriter output,
        TextWriter error,
        CancellationToken cancellationToken)
    {
        ArgumentNullException.ThrowIfNull(args);
        ArgumentNullException.ThrowIfNull(output);
        ArgumentNullException.ThrowIfNull(error);

        string? evidenceDir = null;
        string? outputDir = null;
        string? manifestPath = null;

        for (int i = 0; i < args.Length; i++)
        {
            string arg = args[i];
            if (arg is "--help" or "-h")
            {
                output.WriteLine(Usage);
                return 0;
            }
            if (i + 1 >= args.Length)
            {
                error.WriteLine($"Missing value for {arg}.");
                return 1;
            }
            string value = args[++i];
            switch (arg)
            {
                case "--evidence-dir": evidenceDir = value; break;
                case "--output-dir": outputDir = value; break;
                case "--manifest": manifestPath = value; break;
                default:
                    error.WriteLine($"Unknown option '{arg}'.");
                    return 1;
            }
        }

        if (string.IsNullOrWhiteSpace(evidenceDir) || string.IsNullOrWhiteSpace(outputDir))
        {
            error.WriteLine("--evidence-dir and --output-dir are required.");
            error.WriteLine(Usage);
            return 1;
        }

        BundledModelManifestRegistry? registry;
        if (!string.IsNullOrWhiteSpace(manifestPath))
        {
            registry = BundledModelManifestRegistry.Load(manifestPath);
        }
        else if (!BundledModelManifestRegistry.TryLoadDefault(out registry, out string? manifestError) || registry is null)
        {
            error.WriteLine(manifestError ?? "Bundled model manifest unavailable.");
            return 1;
        }

        (CatalogCompatibilityMatrix matrix, int skipped) = await GenerateFromDirectoryAsync(
            registry, evidenceDir, cancellationToken).ConfigureAwait(false);

        Directory.CreateDirectory(outputDir);
        string jsonPath = Path.Join(outputDir, "compatibility-matrix.json");
        string mdPath = Path.Join(outputDir, "compatibility-matrix.md");

        await File.WriteAllTextAsync(
            jsonPath,
            JsonSerializer.Serialize(matrix, PortableBenchmarkJson.Options),
            cancellationToken).ConfigureAwait(false);
        await File.WriteAllTextAsync(
            mdPath,
            RenderMarkdown(matrix),
            cancellationToken).ConfigureAwait(false);

        output.WriteLine($"Catalog matrix generated: {matrix.TotalCatalogModels} models across {matrix.TotalCatalogStages} stages, {matrix.RawReportsLoaded} report(s) joined ({skipped} skipped).");
        output.WriteLine($"  JSON: {jsonPath}");
        output.WriteLine($"  Markdown: {mdPath}");
        return 0;
    }

    public static async Task<(CatalogCompatibilityMatrix Matrix, int SkippedFiles)> GenerateFromDirectoryAsync(
        BundledModelManifestRegistry registry,
        string evidenceDir,
        CancellationToken cancellationToken)
    {
        ArgumentNullException.ThrowIfNull(registry);
        var reports = new List<PortableBenchmarkReport>();
        int skipped = 0;

        if (Directory.Exists(evidenceDir))
        {
            foreach (string file in Directory.EnumerateFiles(evidenceDir, "*.json", SearchOption.AllDirectories))
            {
                cancellationToken.ThrowIfCancellationRequested();
                try
                {
                    string json = await File.ReadAllTextAsync(file, cancellationToken).ConfigureAwait(false);
                    PortableBenchmarkReport? report = JsonSerializer.Deserialize<PortableBenchmarkReport>(json, PortableBenchmarkJson.Options);
                    if (report is null || report.ModelIdentity is null || report.HardwareRuntime is null ||
                        report.FixtureIdentity is null || report.Performance?.Summary is null ||
                        string.IsNullOrWhiteSpace(report.Outcome))
                    {
                        skipped++;
                        continue;
                    }
                    reports.Add(report);
                }
                catch (Exception ex) when (ex is JsonException or IOException or UnauthorizedAccessException)
                {
                    skipped++;
                }
            }
        }

        return (Generate(registry, reports, skipped), skipped);
    }

    public static CatalogCompatibilityMatrix Generate(
        BundledModelManifestRegistry registry,
        IReadOnlyList<PortableBenchmarkReport> reports,
        int skippedMalformedFiles = 0)
    {
        ArgumentNullException.ThrowIfNull(registry);
        ArgumentNullException.ThrowIfNull(reports);

        Dictionary<string, int> modelsByStage = registry.Entries
            .GroupBy(e => e.Task, StringComparer.OrdinalIgnoreCase)
            .OrderBy(g => g.Key, StringComparer.OrdinalIgnoreCase)
            .ToDictionary(g => g.Key, g => g.Count(), StringComparer.OrdinalIgnoreCase);

        // Index verified CPU baselines by (modelId, revision, variant, cpuModel, fixtureSha256)
        var cpuBaselines = new Dictionary<string, double>(StringComparer.OrdinalIgnoreCase);
        foreach (PortableBenchmarkReport report in reports)
        {
            if (report.Outcome == PortableBenchmarkOutcomes.Pass &&
                !report.HardwareRuntime.FallbackOccurred &&
                string.Equals(report.HardwareRuntime.ActualProvider, "cpu", StringComparison.OrdinalIgnoreCase) &&
                report.Mode is "quick" or "full" &&
                (report.Performance.Summary.MedianMs ?? report.Performance.Summary.ColdMs) is double baselineMs and > 0)
            {
                string key = BaselineKey(report);
                if (!cpuBaselines.TryGetValue(key, out double existing) || baselineMs < existing)
                {
                    cpuBaselines[key] = baselineMs;
                }
            }
        }

        var reportsByModel = reports
            .GroupBy(r => r.ModelIdentity.ModelId, StringComparer.OrdinalIgnoreCase)
            .ToDictionary(g => g.Key, g => g.ToArray(), StringComparer.OrdinalIgnoreCase);

        var rows = new List<CatalogMatrixRow>();

        foreach (BundledModelManifestEntry entry in registry.Entries
                     .OrderBy(e => e.Task, StringComparer.OrdinalIgnoreCase)
                     .ThenBy(e => e.ModelId, StringComparer.OrdinalIgnoreCase))
        {
            string defaultAlias = entry.Aliases.FirstOrDefault() ?? entry.ModelId;
            if (!reportsByModel.TryGetValue(entry.ModelId, out PortableBenchmarkReport[]? modelReports) ||
                modelReports.Length == 0)
            {
                rows.Add(new CatalogMatrixRow
                {
                    Stage = entry.Task,
                    Family = entry.EngineFamily,
                    ModelId = entry.ModelId,
                    ModelAlias = defaultAlias,
                    Revision = entry.Revision,
                    Variant = "default",
                    Precision = null,
                    License = entry.License,
                    CommercialAllowed = entry.CommercialAllowed,
                    RedistributionAllowed = entry.RedistributionAllowed,
                    QualificationStatus = CatalogQualificationStatuses.Untested,
                    Notes = "Untested",
                });
                continue;
            }

            foreach (IGrouping<string, PortableBenchmarkReport> group in modelReports
                         .GroupBy(r => JoinKey(r), StringComparer.OrdinalIgnoreCase)
                         .OrderBy(g => g.Key, StringComparer.OrdinalIgnoreCase))
            {
                // Prefer full > quick > smoke, then Pass over failure, then newest timestamp.
                PortableBenchmarkReport best = group
                    .OrderByDescending(ModeRank)
                    .ThenByDescending(r => r.Outcome == PortableBenchmarkOutcomes.Pass ? 1 : 0)
                    .ThenByDescending(r => r.TimestampUtc)
                    .First();

                string qual = ClassifyQualification(best);
                double? candidateMs = best.Performance.Summary.MedianMs ?? best.Performance.Summary.ColdMs;
                double? speedup = null;
                if (qual == CatalogQualificationStatuses.Qualified &&
                    candidateMs is > 0 &&
                    cpuBaselines.TryGetValue(BaselineKey(best), out double cpuMs) &&
                    cpuMs > 0)
                {
                    speedup = Math.Round(cpuMs / candidateMs.Value, 3);
                }

                string? notes = qual switch
                {
                    CatalogQualificationStatuses.SmokeOnly => "SmokeOnly (not a performance recommendation)",
                    CatalogQualificationStatuses.Disqualified => best.FailureReason ?? best.Outcome,
                    _ => best.Caveats.Count > 0 ? string.Join(" ", best.Caveats) : null,
                };

                rows.Add(new CatalogMatrixRow
                {
                    Stage = entry.Task,
                    Family = entry.EngineFamily,
                    ModelId = entry.ModelId,
                    ModelAlias = best.ModelIdentity.ModelAlias,
                    Revision = best.ModelIdentity.Revision,
                    Variant = best.ModelIdentity.Variant,
                    Precision = best.ModelIdentity.Precision,
                    License = entry.License,
                    CommercialAllowed = entry.CommercialAllowed,
                    RedistributionAllowed = entry.RedistributionAllowed,
                    HardwareKey = $"{best.HardwareRuntime.OsPlatform}:{best.HardwareRuntime.CpuModel}",
                    CpuModel = best.HardwareRuntime.CpuModel,
                    OsPlatform = best.HardwareRuntime.OsPlatform,
                    RequestedProvider = best.HardwareRuntime.RequestedProvider,
                    ActualProvider = best.HardwareRuntime.ActualProvider,
                    FixtureSha256 = best.FixtureIdentity.Sha256,
                    QualificationStatus = qual,
                    Outcome = best.Outcome,
                    Mode = best.Mode,
                    WarmSampleCount = best.Performance.Summary.WarmSampleCount,
                    ColdMs = best.Performance.Summary.ColdMs,
                    MedianMs = best.Performance.Summary.MedianMs,
                    P95Ms = best.Performance.Summary.P95Ms,
                    Rtf = best.Performance.Summary.Rtf,
                    SpeedupVsCpuBaseline = speedup,
                    PeakWorkingSetBytes = best.Memory.PeakWorkingSetBytes,
                    PeakGpuDedicatedBytes = best.Memory.PeakGpuDedicatedBytes,
                    WordErrorRate = best.Quality.WordErrorRate,
                    CharacterErrorRate = best.Quality.CharacterErrorRate,
                    ReportId = best.ReportId.ToString("N"),
                    Notes = notes,
                });
            }
        }

        return new CatalogCompatibilityMatrix
        {
            GeneratedAtUtc = DateTimeOffset.UtcNow,
            TotalCatalogModels = registry.Entries.Count,
            TotalCatalogStages = modelsByStage.Count,
            RawReportsLoaded = reports.Count,
            SkippedMalformedFiles = skippedMalformedFiles,
            ModelsByStage = modelsByStage,
            Rows = rows,
        };
    }

    public static string RenderMarkdown(CatalogCompatibilityMatrix matrix)
    {
        ArgumentNullException.ThrowIfNull(matrix);
        var sb = new StringBuilder();
        sb.AppendLine("# Trackdub Model Compatibility Matrix");
        sb.AppendLine();
        sb.AppendLine($"Generated: `{matrix.GeneratedAtUtc:O}`  ");
        sb.AppendLine($"Catalog: **{matrix.TotalCatalogModels}** models across **{matrix.TotalCatalogStages}** stages  ");
        sb.AppendLine($"Evidence joined: **{matrix.RawReportsLoaded}** raw report(s) ({matrix.SkippedMalformedFiles} skipped)");
        sb.AppendLine();
        sb.AppendLine("| Stage | Model | Variant | OS | CPU | Req -> Actual EP | Status | Mode | Cold ms | Median ms | P95 ms | RTF | Speedup vs CPU | Peak RAM MB | WER | CER |");
        sb.AppendLine("| --- | --- | --- | --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |");

        foreach (CatalogMatrixRow row in matrix.Rows)
        {
            string ep = row.RequestedProvider is null
                ? "—"
                : $"{row.RequestedProvider} → {row.ActualProvider ?? "none"}";
            string peakRamMb = row.PeakWorkingSetBytes.HasValue
                ? (row.PeakWorkingSetBytes.Value / (1024.0 * 1024.0)).ToString("F1")
                : "null";
            sb.Append("| ").Append(row.Stage)
                .Append(" | `").Append(row.ModelId).Append('`')
                .Append(" | ").Append(row.Variant)
                .Append(" | ").Append(row.OsPlatform ?? "—")
                .Append(" | ").Append(row.CpuModel ?? "—")
                .Append(" | ").Append(ep)
                .Append(" | ").Append(row.QualificationStatus)
                .Append(" | ").Append(row.Mode ?? "—")
                .Append(" | ").Append(FormatDouble(row.ColdMs, "F1"))
                .Append(" | ").Append(FormatDouble(row.MedianMs, "F1"))
                .Append(" | ").Append(FormatDouble(row.P95Ms, "F1"))
                .Append(" | ").Append(FormatDouble(row.Rtf, "F3"))
                .Append(" | ").Append(row.SpeedupVsCpuBaseline.HasValue ? $"{row.SpeedupVsCpuBaseline:F2}x" : "null")
                .Append(" | ").Append(peakRamMb)
                .Append(" | ").Append(FormatDouble(row.WordErrorRate, "F4"))
                .Append(" | ").Append(FormatDouble(row.CharacterErrorRate, "F4"))
                .AppendLine(" |");
        }

        return sb.ToString();
    }

    private static string ClassifyQualification(PortableBenchmarkReport report)
    {
        if (report.Outcome != PortableBenchmarkOutcomes.Pass || report.HardwareRuntime.FallbackOccurred)
        {
            return CatalogQualificationStatuses.Disqualified;
        }
        if (string.Equals(report.Mode, "smoke", StringComparison.OrdinalIgnoreCase))
        {
            return CatalogQualificationStatuses.SmokeOnly;
        }
        return CatalogQualificationStatuses.Qualified;
    }

    private static int ModeRank(PortableBenchmarkReport report) => report.Mode.ToLowerInvariant() switch
    {
        "full" => 3,
        "quick" => 2,
        "smoke" => 1,
        _ => 0,
    };

    private static string BaselineKey(PortableBenchmarkReport report) =>
        string.Join('|',
            report.ModelIdentity.ModelId,
            report.ModelIdentity.Revision,
            report.ModelIdentity.Variant,
            report.HardwareRuntime.OsPlatform,
            report.HardwareRuntime.CpuModel,
            report.FixtureIdentity.Sha256);

    private static string JoinKey(PortableBenchmarkReport report) =>
        string.Join('|',
            report.ModelIdentity.ModelId,
            report.ModelIdentity.Revision,
            report.ModelIdentity.Variant,
            report.HardwareRuntime.OsPlatform,
            report.HardwareRuntime.CpuModel,
            report.HardwareRuntime.RequestedProvider,
            report.HardwareRuntime.ActualProvider ?? "none",
            report.FixtureIdentity.Sha256);

    private static string FormatDouble(double? value, string format) =>
        value.HasValue ? value.Value.ToString(format) : "null";
}
