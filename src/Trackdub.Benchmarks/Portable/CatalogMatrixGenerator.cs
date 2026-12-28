using System.Text;
using System.Text.Json;
using Trackdub.Benchmarks.Portable.Quality;
using Trackdub.Domain;
using Trackdub.Inference.Runtime.ModelManifest;

namespace Trackdub.Benchmarks.Portable;

public sealed record CatalogQualificationPolicy(
    double AsrMaxWordErrorRate = 0.20,
    bool RequireCpuBaselineForAccelerators = true,
    bool RequireQualityForAsr = true,
    bool RequireFullProfileForQualification = true,
    bool RequirePerOperatorVerificationForAccelerators = true);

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
        int skippedMalformedFiles = 0) =>
        Generate(registry, reports, skippedMalformedFiles, policy: null);

    public static CatalogCompatibilityMatrix Generate(
        BundledModelManifestRegistry registry,
        IReadOnlyList<PortableBenchmarkReport> reports,
        int skippedMalformedFiles,
        CatalogQualificationPolicy? policy)
    {
        ArgumentNullException.ThrowIfNull(registry);
        ArgumentNullException.ThrowIfNull(reports);
        policy ??= new CatalogQualificationPolicy();

        Dictionary<string, int> modelsByStage = registry.Entries
            .GroupBy(e => e.Task, StringComparer.OrdinalIgnoreCase)
            .OrderBy(g => g.Key, StringComparer.OrdinalIgnoreCase)
            .ToDictionary(g => g.Key, g => g.Count(), StringComparer.OrdinalIgnoreCase);

        // Index verified CPU baselines separately for warm and cold runs so speedups stay apples-to-apples.
        var cpuWarmBaselines = new Dictionary<string, double>(StringComparer.OrdinalIgnoreCase);
        var cpuColdBaselines = new Dictionary<string, double>(StringComparer.OrdinalIgnoreCase);
        foreach (PortableBenchmarkReport report in reports)
        {
            if (report.Outcome == PortableBenchmarkOutcomes.Pass &&
                !report.HardwareRuntime.FallbackOccurred &&
                IsHardwareEvidenceEligible(report.HardwareRuntime) &&
                string.Equals(report.HardwareRuntime.ActualProvider, "cpu", StringComparison.OrdinalIgnoreCase) &&
                report.Mode is "quick" or "full")
            {
                string key = BaselineKey(report);
                if (report.Performance.Summary.WarmSampleCount > 0 &&
                    report.Performance.Summary.MedianMs is double warmMs and > 0 &&
                    (!cpuWarmBaselines.TryGetValue(key, out double existingWarm) || warmMs < existingWarm))
                {
                    cpuWarmBaselines[key] = warmMs;
                }

                if (report.Performance.Summary.ColdMs is double coldMs and > 0 &&
                    (!cpuColdBaselines.TryGetValue(key, out double existingCold) || coldMs < existingCold))
                {
                    cpuColdBaselines[key] = coldMs;
                }
            }
        }

        var reportsByModel = reports
            .GroupBy(r => r.ModelIdentity.ModelId, StringComparer.OrdinalIgnoreCase)
            .ToDictionary(g => g.Key, g => g.ToArray(), StringComparer.OrdinalIgnoreCase);

        var rows = new List<CatalogMatrixRow>();

        var catalogModels = registry.Entries
            .GroupBy(e => e.ModelId, StringComparer.OrdinalIgnoreCase)
            .ToDictionary(g => g.Key, g => g.ToArray(), StringComparer.OrdinalIgnoreCase);
        IEnumerable<string> modelIds = catalogModels.Keys.Concat(reportsByModel.Keys)
            .Distinct(StringComparer.OrdinalIgnoreCase)
            .OrderBy(id => catalogModels.TryGetValue(id, out BundledModelManifestEntry[]? modelEntries) &&
                         modelEntries is { Length: > 0 }
                ? modelEntries[0].Task : reportsByModel[id][0].ModelIdentity.Stage, StringComparer.OrdinalIgnoreCase)
            .ThenBy(id => id, StringComparer.OrdinalIgnoreCase);

        foreach (string modelId in modelIds)
        {
            catalogModels.TryGetValue(modelId, out BundledModelManifestEntry[]? entries);
            entries ??= [];
            if (!reportsByModel.TryGetValue(modelId, out PortableBenchmarkReport[]? modelReports) ||
                modelReports.Length == 0)
            {
                foreach (BundledModelManifestEntry entry in entries)
                {
                    string defaultAlias = entry.Aliases.FirstOrDefault() ?? entry.ModelId;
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
                }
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

                (string? gpuModel, string? gpuDriverVersion, string? execDeviceKind, int? execDeviceIndex) =
                    ResolveAcceleratorIdentity(best.HardwareRuntime);
                double? speedup = ComputeApplesToApplesSpeedup(best, cpuWarmBaselines, cpuColdBaselines);
                bool hasComparableCpuBaseline = IsCpuRun(best.HardwareRuntime) || speedup.HasValue;

                string qualityStatus = ResolveQualityStatus(best, policy);
                (string qual, string? qualNote) = ClassifyQualification(best, hasComparableCpuBaseline, qualityStatus, policy);

                var notesList = new List<string>();
                if (!string.IsNullOrWhiteSpace(qualNote))
                {
                    notesList.Add(qualNote);
                }
                if (qual is not CatalogQualificationStatuses.Disqualified && best.Caveats.Count > 0)
                {
                    notesList.AddRange(best.Caveats);
                }
                if (entries.Length == 0)
                {
                    notesList.Add("Report-only: no bundled-manifest entry; license and commercial/redistribution status are unverified.");
                }
                string? notes = notesList.Count > 0 ? string.Join(" ", notesList) : null;

                string hostSegment = !string.IsNullOrWhiteSpace(best.HardwareRuntime.HostId)
                    ? $"{best.HardwareRuntime.HostId}:"
                    : string.Empty;
                string hardwareKey = gpuModel is null
                    ? $"{best.HardwareRuntime.OsPlatform}:{hostSegment}{best.HardwareRuntime.CpuModel}"
                    : $"{best.HardwareRuntime.OsPlatform}:{hostSegment}{best.HardwareRuntime.CpuModel}:{gpuModel}:{gpuDriverVersion}";

                IEnumerable<BundledModelManifestEntry?> catalogEntries = entries.Length == 0
                    ? [null]
                    : entries.Select(catalogEntry => (BundledModelManifestEntry?)catalogEntry);
                foreach (BundledModelManifestEntry? entry in catalogEntries)
                {
                    rows.Add(new CatalogMatrixRow
                    {
                        Stage = entry?.Task ?? best.ModelIdentity.Stage,
                        Family = entry?.EngineFamily ?? best.ModelIdentity.Family,
                        ModelId = entry?.ModelId ?? best.ModelIdentity.ModelId,
                        ModelAlias = best.ModelIdentity.ModelAlias,
                        Revision = best.ModelIdentity.Revision,
                        Variant = best.ModelIdentity.Variant,
                        Precision = best.ModelIdentity.Precision,
                        // Report JSON is unverified input: license facts come only from the manifest.
                        License = entry?.License ?? "unknown",
                        CommercialAllowed = entry?.CommercialAllowed ?? false,
                        RedistributionAllowed = entry?.RedistributionAllowed ?? false,
                        ReportOnly = entry is null,
                        HardwareKey = hardwareKey,
                        HostId = best.HardwareRuntime.HostId,
                        CpuModel = best.HardwareRuntime.CpuModel,
                        GpuModel = gpuModel,
                        GpuDriverVersion = gpuDriverVersion,
                        ExecutionDeviceKind = execDeviceKind,
                        ExecutionDeviceIndex = execDeviceIndex,
                        OsPlatform = best.HardwareRuntime.OsPlatform,
                        BackendId = RuntimeBackendIds.Normalize(best.HardwareRuntime.BackendId),
                        BackendVersion = best.HardwareRuntime.BackendVersion,
                        RequestedProvider = best.HardwareRuntime.RequestedProvider,
                        ActualProvider = best.HardwareRuntime.ActualProvider,
                        RequestedAcceleration = best.HardwareRuntime.RequestedAcceleration,
                        PlannedAcceleration = best.HardwareRuntime.PlannedAcceleration,
                        VerifiedAcceleration = best.HardwareRuntime.VerifiedAcceleration,
                        ExecutionVerificationLevel = best.HardwareRuntime.ExecutionVerificationLevel,
                        EvidenceClass = best.HardwareRuntime.EvidenceClass,
                        HostEligibility = best.HardwareRuntime.HostEligibility,
                        FixtureSha256 = best.FixtureIdentity.Sha256,
                        WorkloadSha256 = best.FixtureIdentity.WorkloadSha256,
                        QualificationStatus = qual,
                        QualityStatus = qualityStatus,
                        EvalSetSha256 = best.Quality.EvalSetSha256,
                        RubricSha256 = best.Quality.RubricSha256,
                        BaselineId = best.Quality.BaselineId,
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
                        SharedUmaMemoryBytes = best.Memory.SharedUmaMemoryBytes,
                        WordErrorRate = best.Quality.WordErrorRate,
                        CharacterErrorRate = best.Quality.CharacterErrorRate,
                        ReportId = best.ReportId.ToString("N"),
                        Notes = notes,
                    });
                }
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
        sb.AppendLine("| Stage | Model | Variant | Backend | OS | CPU | GPU | Driver | Req -> Actual EP | Status | Quality | Mode | Cold ms | Median ms | P95 ms | RTF | Speedup vs CPU | Peak RAM MB | WER | CER |");
        sb.AppendLine("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |");

        foreach (CatalogMatrixRow row in matrix.Rows)
        {
            string ep = row.RequestedProvider is null
                ? "—"
                : $"{EscapeMarkdownCell(row.RequestedProvider)} → {EscapeMarkdownCell(row.ActualProvider ?? "none")}";
            string peakRamMb = row.PeakWorkingSetBytes.HasValue
                ? (row.PeakWorkingSetBytes.Value / (1024.0 * 1024.0)).ToString("F1")
                : "null";
            sb.Append("| ").Append(EscapeMarkdownCell(row.Stage))
                .Append(" | `").Append(EscapeMarkdownCell(row.ModelId)).Append('`')
                .Append(" | ").Append(EscapeMarkdownCell(row.Variant))
                .Append(" | ").Append(EscapeMarkdownCell(row.BackendId))
                .Append(" | ").Append(EscapeMarkdownCell(row.OsPlatform))
                .Append(" | ").Append(EscapeMarkdownCell(row.CpuModel))
                .Append(" | ").Append(EscapeMarkdownCell(row.GpuModel))
                .Append(" | ").Append(EscapeMarkdownCell(row.GpuDriverVersion))
                .Append(" | ").Append(ep)
                .Append(" | ").Append(EscapeMarkdownCell(row.QualificationStatus))
                .Append(" | ").Append(EscapeMarkdownCell(row.QualityStatus ?? "—"))
                .Append(" | ").Append(EscapeMarkdownCell(row.Mode))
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

    private static string ResolveQualityStatus(PortableBenchmarkReport report, CatalogQualificationPolicy policy)
    {
        if (!string.IsNullOrWhiteSpace(report.Quality.QualityStatus))
        {
            return report.Quality.QualityStatus;
        }
        if (report.Quality.CriticalErrors is { Count: > 0 })
        {
            return QualityGateStatuses.Fail;
        }
        if (!string.IsNullOrWhiteSpace(report.Quality.AnnotationStatus) &&
            !QualityAnnotationStatuses.IsGold(report.Quality.AnnotationStatus))
        {
            return QualityGateStatuses.Unscored;
        }

        bool isAsr = string.Equals(report.ModelIdentity.Stage, "asr", StringComparison.OrdinalIgnoreCase);
        if (isAsr && report.Quality.WordErrorRate.HasValue)
        {
            return report.Quality.WordErrorRate.Value <= policy.AsrMaxWordErrorRate
                ? QualityGateStatuses.Pass
                : QualityGateStatuses.Fail;
        }

        return QualityGateStatuses.Unscored;
    }

    private static (string Status, string? Note) ClassifyQualification(
        PortableBenchmarkReport report,
        bool hasComparableCpuBaseline,
        string qualityStatus,
        CatalogQualificationPolicy policy)
    {
        if (report.Outcome != PortableBenchmarkOutcomes.Pass || report.HardwareRuntime.FallbackOccurred)
        {
            return (CatalogQualificationStatuses.Disqualified, report.FailureReason ?? report.Outcome);
        }
        if (string.Equals(report.HardwareRuntime.HostEligibility, PortableHostEligibilities.DeviceNotEligible, StringComparison.OrdinalIgnoreCase))
        {
            return (CatalogQualificationStatuses.Disqualified, "Host is marked DeviceNotEligible and cannot qualify hardware execution");
        }
        if (!IsHardwareEvidenceEligible(report.HardwareRuntime))
        {
            return (CatalogQualificationStatuses.SmokeOnly, "Hosted/unverified packaging evidence cannot qualify hardware execution");
        }

        if (string.Equals(report.Mode, "smoke", StringComparison.OrdinalIgnoreCase))
        {
            return (CatalogQualificationStatuses.SmokeOnly, "SmokeOnly (not a performance recommendation)");
        }

        if (report.Quality.CriticalErrors is { Count: > 0 })
        {
            return (CatalogQualificationStatuses.Disqualified,
                $"Critical quality error: {string.Join("; ", report.Quality.CriticalErrors)}");
        }

        bool isAsr = string.Equals(report.ModelIdentity.Stage, "asr", StringComparison.OrdinalIgnoreCase);
        if (isAsr && report.Quality.WordErrorRate.HasValue && report.Quality.WordErrorRate.Value > policy.AsrMaxWordErrorRate)
        {
            return (CatalogQualificationStatuses.Disqualified,
                $"WER {report.Quality.WordErrorRate.Value:F4} exceeds qualification threshold {policy.AsrMaxWordErrorRate:F2}");
        }

        if (string.Equals(qualityStatus, QualityGateStatuses.Fail, StringComparison.OrdinalIgnoreCase))
        {
            return (CatalogQualificationStatuses.Disqualified, "Failed quality gate (QualityStatus=Fail)");
        }

        if (policy.RequireFullProfileForQualification &&
            (!string.Equals(report.Mode, "full", StringComparison.OrdinalIgnoreCase) ||
             report.Performance.Summary.WarmSampleCount < PortableBenchmarkJson.MinSamplesForPercentiles))
        {
            return (CatalogQualificationStatuses.Preliminary,
                $"Screening evidence only (full profile with >= {PortableBenchmarkJson.MinSamplesForPercentiles} warm samples required for Qualified status)");
        }

        if (!IsCpuRun(report.HardwareRuntime) &&
            policy.RequirePerOperatorVerificationForAccelerators &&
            !RuntimeExecutionVerificationLevels.IsRuntimeVerified(report.HardwareRuntime.ExecutionVerificationLevel))
        {
            string note = string.IsNullOrWhiteSpace(report.HardwareRuntime.ExecutionVerificationLevel) ||
                          string.Equals(report.HardwareRuntime.ExecutionVerificationLevel, ExecutionVerificationLevels.SelectedProviderOnly, StringComparison.OrdinalIgnoreCase)
                ? "Execution verified via SelectedProvider only; per-operator EP partition verification required for Qualified status"
                : $"Execution verified via {report.HardwareRuntime.ExecutionVerificationLevel} only; runtime acceleration verification required for Qualified status";
            return (CatalogQualificationStatuses.Preliminary, note);
        }

        if (!IsCpuRun(report.HardwareRuntime) &&
            !string.IsNullOrWhiteSpace(report.HardwareRuntime.VerifiedAcceleration) &&
            !RuntimeExecutionVerificationLevels.IsRuntimeVerified(report.HardwareRuntime.ExecutionVerificationLevel))
        {
            return (CatalogQualificationStatuses.Preliminary,
                $"Inconsistent acceleration verification: VerifiedAcceleration '{report.HardwareRuntime.VerifiedAcceleration}' requires a runtime verification level");
        }

        if (!IsCpuRun(report.HardwareRuntime) &&
            !RuntimeBackendIds.IsOnnx(report.HardwareRuntime.BackendId))
        {
            if (string.IsNullOrWhiteSpace(report.HardwareRuntime.VerifiedAcceleration) ||
                !RuntimeExecutionVerificationLevels.IsRuntimeVerified(report.HardwareRuntime.ExecutionVerificationLevel))
            {
                return (CatalogQualificationStatuses.Preliminary,
                    "Native backend has no runtime-verified acceleration; VerifiedAcceleration with runtime verification is required for Qualified status");
            }

            if (string.Equals(report.HardwareRuntime.VerifiedAcceleration, "cpu", StringComparison.OrdinalIgnoreCase))
            {
                return (CatalogQualificationStatuses.Preliminary,
                    "Native backend executed on CPU (VerifiedAcceleration=cpu); attested non-CPU acceleration is required for Qualified status");
            }
        }

        if (!IsCpuRun(report.HardwareRuntime) && policy.RequireCpuBaselineForAccelerators && !hasComparableCpuBaseline)
        {
            return (CatalogQualificationStatuses.Preliminary, "Missing comparable same-host CPU baseline");
        }

        if (isAsr && !string.IsNullOrWhiteSpace(report.Quality.AnnotationStatus) &&
            !QualityAnnotationStatuses.IsGold(report.Quality.AnnotationStatus))
        {
            return (CatalogQualificationStatuses.Preliminary,
                $"Annotation status '{report.Quality.AnnotationStatus}' is not gold; gold quality reference required for Qualified status");
        }

        if (string.Equals(qualityStatus, QualityGateStatuses.Provisional, StringComparison.OrdinalIgnoreCase))
        {
            return (CatalogQualificationStatuses.Preliminary,
                "Quality evidence is Provisional (pilot/uncalibrated rubric); calibrated gold Pass required for Qualified status");
        }

        if (isAsr && policy.RequireQualityForAsr && !report.Quality.WordErrorRate.HasValue)
        {
            return (CatalogQualificationStatuses.Preliminary, "Missing quality evaluation (WER is null)");
        }

        return (CatalogQualificationStatuses.Qualified, null);
    }

    private static double? ComputeApplesToApplesSpeedup(
        PortableBenchmarkReport report,
        IReadOnlyDictionary<string, double> cpuWarmBaselines,
        IReadOnlyDictionary<string, double> cpuColdBaselines)
    {
        if (report.Outcome != PortableBenchmarkOutcomes.Pass || report.HardwareRuntime.FallbackOccurred)
        {
            return null;
        }
        if (string.Equals(report.Mode, "smoke", StringComparison.OrdinalIgnoreCase))
        {
            return null;
        }

        string key = BaselineKey(report);
        if (report.Performance.Summary.WarmSampleCount > 0 &&
            report.Performance.Summary.MedianMs is double warmCandidateMs and > 0)
        {
            if (cpuWarmBaselines.TryGetValue(key, out double warmCpuMs) && warmCpuMs > 0)
            {
                return Math.Round(warmCpuMs / warmCandidateMs, 3);
            }
            return null;
        }

        if (report.Performance.Summary.ColdMs is double coldCandidateMs and > 0 &&
            cpuColdBaselines.TryGetValue(key, out double coldCpuMs) &&
            coldCpuMs > 0)
        {
            return Math.Round(coldCpuMs / coldCandidateMs, 3);
        }

        return null;
    }

    private static bool IsHardwareEvidenceEligible(PortableHardwareRuntime hr) =>
        !string.Equals(hr.EvidenceClass, PortableEvidenceClasses.HostedPackaging, StringComparison.OrdinalIgnoreCase) &&
        !string.Equals(hr.HostEligibility, PortableHostEligibilities.Unverified, StringComparison.OrdinalIgnoreCase) &&
        !string.Equals(hr.HostEligibility, PortableHostEligibilities.DeviceNotEligible, StringComparison.OrdinalIgnoreCase);

    private static bool IsCpuRun(PortableHardwareRuntime hr) =>
        string.Equals(hr.RequestedProvider, "cpu", StringComparison.OrdinalIgnoreCase) &&
        string.Equals(hr.ActualProvider, "cpu", StringComparison.OrdinalIgnoreCase);

    internal static (string? GpuModel, string? DriverVersion, string? DeviceKind, int? DeviceIndex) ResolveAcceleratorIdentity(PortableHardwareRuntime hr)
    {
        if (IsCpuRun(hr))
        {
            return (null, null, "Cpu", 0);
        }

        if (!string.IsNullOrWhiteSpace(hr.ExecutionDeviceName))
        {
            PortableDeviceRecord? matched = hr.Devices.FirstOrDefault(d =>
                string.Equals(d.Name, hr.ExecutionDeviceName, StringComparison.OrdinalIgnoreCase) &&
                (!hr.ExecutionDeviceIndex.HasValue || d.DeviceIndex == hr.ExecutionDeviceIndex.Value));
            string driver = !string.IsNullOrWhiteSpace(matched?.DriverVersion)
                ? matched.DriverVersion
                : !string.IsNullOrWhiteSpace(hr.GpuDriverVersion)
                    ? hr.GpuDriverVersion
                    : "unknown";
            return (hr.ExecutionDeviceName, driver, hr.ExecutionDeviceKind ?? matched?.Kind, hr.ExecutionDeviceIndex ?? matched?.DeviceIndex);
        }

        string provider = !string.IsNullOrWhiteSpace(hr.ActualProvider) ? hr.ActualProvider : hr.RequestedProvider;
        List<PortableDeviceRecord> nonCpu = hr.Devices
            .Where(d => !string.Equals(d.Kind, "Cpu", StringComparison.OrdinalIgnoreCase))
            .ToList();
        List<PortableDeviceRecord> providerMatches = nonCpu
            .Where(d => d.SupportedProviders.Any(p => BenchmarkComparison.ProviderMatches(provider, p)))
            .ToList();

        PortableDeviceRecord? unique = providerMatches.Count == 1
            ? providerMatches[0]
            : providerMatches.Count == 0 && nonCpu.Count == 1
                ? nonCpu[0]
                : null;

        if (unique is not null)
        {
            string gpuModel = !string.IsNullOrWhiteSpace(unique.Name) ? unique.Name : "unknown-accelerator";
            string driverVersion = !string.IsNullOrWhiteSpace(unique.DriverVersion)
                ? unique.DriverVersion
                : !string.IsNullOrWhiteSpace(hr.GpuDriverVersion)
                    ? hr.GpuDriverVersion
                    : "unknown";
            return (gpuModel, driverVersion, unique.Kind, unique.DeviceIndex);
        }

        string fallbackName = providerMatches.Count > 1 || nonCpu.Count > 1 ? "ambiguous-accelerator" : "unknown-accelerator";
        return (fallbackName, !string.IsNullOrWhiteSpace(hr.GpuDriverVersion) ? hr.GpuDriverVersion : "unknown", null, null);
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
            RuntimeBackendIds.Normalize(report.HardwareRuntime.BackendId),
            report.ModelIdentity.ModelId,
            report.ModelIdentity.Revision,
            report.ModelIdentity.Variant,
            !string.IsNullOrWhiteSpace(report.HardwareRuntime.HostId)
                ? $"host:{report.HardwareRuntime.HostId}"
                : $"{report.HardwareRuntime.OsPlatform}:{report.HardwareRuntime.CpuModel}",
            report.FixtureIdentity.WorkloadSha256 ?? report.FixtureIdentity.Sha256);

    private static string JoinKey(PortableBenchmarkReport report)
    {
        (string? gpuModel, string? gpuDriverVersion, _, int? deviceIndex) = ResolveAcceleratorIdentity(report.HardwareRuntime);
        string backendId = RuntimeBackendIds.Normalize(report.HardwareRuntime.BackendId);
        string accelerationRoute = !RuntimeBackendIds.IsOnnx(backendId) ||
                                   !string.IsNullOrWhiteSpace(report.HardwareRuntime.RequestedAcceleration)
            ? (string.IsNullOrWhiteSpace(report.HardwareRuntime.RequestedAcceleration)
                ? "default"
                : report.HardwareRuntime.RequestedAcceleration.Trim().ToLowerInvariant())
            : "default";
        return string.Join('|',
            backendId,
            report.ModelIdentity.ModelId,
            report.ModelIdentity.Revision,
            report.ModelIdentity.Variant,
            report.HardwareRuntime.OsPlatform,
            report.HardwareRuntime.HostId ?? "legacy-host",
            report.HardwareRuntime.CpuModel,
            gpuModel ?? "cpu",
            deviceIndex?.ToString() ?? "na",
            gpuDriverVersion ?? "none",
            report.HardwareRuntime.RequestedProvider,
            report.HardwareRuntime.ActualProvider ?? "none",
            accelerationRoute,
            report.FixtureIdentity.WorkloadSha256 ?? report.FixtureIdentity.Sha256);
    }

    private static string EscapeMarkdownCell(string? value) =>
        value?.Replace("|", "\\|", StringComparison.Ordinal) ?? "—";

    private static string FormatDouble(double? value, string format) =>
        value.HasValue ? value.Value.ToString(format) : "null";
}
