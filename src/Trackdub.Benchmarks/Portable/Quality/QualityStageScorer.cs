using Trackdub.Benchmarks.Metrics;

namespace Trackdub.Benchmarks.Portable.Quality;

/// <summary>Candidate stage output passed into <see cref="QualityStageScorer"/>.</summary>
public sealed record QualityCandidateOutput
{
    public string? Transcript { get; init; }
    public string? Translation { get; init; }
    public string? TargetLanguage { get; init; }

    /// <summary>Transcript actually fed to translation (gold transcript or ASR output).</summary>
    public string? InputTranscript { get; init; }

    /// <summary>Must match the evalset entry's translationInputMode.</summary>
    public string? TranslationInputMode { get; init; }

    /// <summary>Optional ASR report hash for ASR-to-translation pipeline candidates.</summary>
    public string? UpstreamAsrReportSha256 { get; init; }

    /// <summary>Independent bilingual semantic/naturalness reviews of this candidate translation.</summary>
    public IReadOnlyList<QualityHumanReviewRecord> HumanReviews { get; init; } = [];

    public IReadOnlyList<QualityWordTiming> Words { get; init; } = [];
    public IReadOnlyList<QualityTimeRegion> VadRegions { get; init; } = [];
    public IReadOnlyList<DiarizationTurn> SpeakerTurns { get; init; } = [];
    public string? OutputSha256 { get; init; }
    public string? ModelId { get; init; }
    public string? ModelRevision { get; init; }
    public string? ModelArtifactSha256 { get; init; }
    public string RequestedProvider { get; init; } = "cpu";
    public string? PlannedAcceleration { get; init; }
    public string? ActualProvider { get; init; }
    public string? ExecutionVerificationLevel { get; init; }
}

/// <summary>
/// Deterministic local quality scorers and rubric gate evaluator for Quality Evaluation Corpus v1.
/// Implemented validated stages: <c>asr</c>, <c>vad</c>, <c>diarization</c>, <c>forced-alignment</c>,
/// and <c>translation</c>. All other catalog stages return explicit <c>NotApplicable</c> / <c>Unscored</c>
/// with reasons and <c>null</c> metrics.
/// </summary>
public static class QualityStageScorer
{
    public const string ScorerVersion = "1.0.0";

    public static readonly IReadOnlySet<string> ValidatedStages = new HashSet<string>(StringComparer.OrdinalIgnoreCase)
    {
        "asr",
        "vad",
        "diarization",
        "forced-alignment",
        "translation",
    };

    public static QualityScoreReport Score(
        string stage,
        QualityEvalSetManifest evalSet,
        string evalSetSha256,
        QualityEvalSetEntry entry,
        QualityRubric rubric,
        string rubricSha256,
        QualityAnnotationReference annotation,
        string annotationSha256,
        QualityCandidateOutput candidate,
        QualityBaselineManifest? baseline = null)
    {
        ArgumentNullException.ThrowIfNull(evalSet);
        ArgumentNullException.ThrowIfNull(entry);
        ArgumentNullException.ThrowIfNull(rubric);
        ArgumentNullException.ThrowIfNull(annotation);
        ArgumentNullException.ThrowIfNull(candidate);

        string normalizedStage = stage.Trim().ToLowerInvariant();
        IReadOnlyList<QualityExcludedRegion> excludedRegions = annotation.ExcludedRegions ?? [];
        IReadOnlyList<QualityTimeRegion> scoredRegions = annotation.ScoredRegions ?? [];
        IReadOnlyList<string> applicableStages = entry.ApplicableStages ?? [];
        long excludedMs = excludedRegions.Sum(static r => Math.Max(0, r.EndMs - r.StartMs));
        QualityEvaluatorIdentity evaluator = BuildEvaluatorIdentity(normalizedStage, rubric);

        // 1. Validate evalset, rubric, annotation, and baseline alignment before scoring.
        var missingReasons = new List<string>();
        QualityValidationResult evalValidation = QualityCorpusValidator.ValidateEvalSet(evalSet);
        if (!evalValidation.IsValid)
        {
            missingReasons.AddRange(evalValidation.Errors);
        }
        QualityValidationResult rubricValidation = QualityCorpusValidator.ValidateRubric(rubric);
        if (!rubricValidation.IsValid)
        {
            missingReasons.AddRange(rubricValidation.Errors);
        }
        QualityValidationResult refValidation = QualityCorpusValidator.ValidateAnnotationAgainstEntry(
            entry, annotation, annotationSha256, normalizedStage);
        if (!refValidation.IsValid)
        {
            missingReasons.AddRange(refValidation.Errors);
        }
        if (missingReasons.Count > 0)
        {
            return BuildReport(
                normalizedStage, evalSetSha256, rubricSha256, entry, annotation, annotationSha256,
                rubric.NormalizerVersion, evaluator, null, candidate,
                new QualityStageMetrics { ExcludedDurationMs = excludedMs },
                QualityGateStatuses.Unscored, [], missingReasons);
        }

        if (baseline is not null)
        {
            if (!string.Equals(baseline.EvalSetSha256, evalSetSha256, StringComparison.OrdinalIgnoreCase))
            {
                missingReasons.Add($"Baseline evalSetSha256 '{baseline.EvalSetSha256}' does not match '{evalSetSha256}'.");
            }
            if (!string.Equals(baseline.RubricSha256, rubricSha256, StringComparison.OrdinalIgnoreCase))
            {
                missingReasons.Add($"Baseline rubricSha256 '{baseline.RubricSha256}' does not match '{rubricSha256}'.");
            }
            if (!string.Equals(baseline.NormalizerVersion, rubric.NormalizerVersion, StringComparison.Ordinal))
            {
                missingReasons.Add($"Baseline normalizerVersion '{baseline.NormalizerVersion}' does not match rubric '{rubric.NormalizerVersion}'.");
            }
            if (missingReasons.Count > 0)
            {
                return BuildReport(
                    normalizedStage, evalSetSha256, rubricSha256, entry, annotation, annotationSha256,
                    rubric.NormalizerVersion, evaluator, null, candidate,
                    new QualityStageMetrics { ExcludedDurationMs = excludedMs },
                    QualityGateStatuses.Unscored, [], missingReasons);
            }
        }

        // 2. Check fixture/stage applicability and reject non-gold annotations.
        if (string.Equals(annotation.AnnotationStatus, QualityAnnotationStatuses.NotApplicable, StringComparison.OrdinalIgnoreCase) ||
            (applicableStages.Count > 0 && !applicableStages.Contains(normalizedStage, StringComparer.OrdinalIgnoreCase)))
        {
            missingReasons.Add($"Stage '{normalizedStage}' is not applicable to fixture '{entry.FixtureId}'.");
            return BuildReport(
                normalizedStage, evalSetSha256, rubricSha256, entry, annotation, annotationSha256,
                rubric.NormalizerVersion, evaluator, baseline?.BaselineId, candidate,
                new QualityStageMetrics { ExcludedDurationMs = excludedMs },
                QualityGateStatuses.NotApplicable, [], missingReasons);
        }

        // 3. Missing scorer implementations remain Unscored (do not imply the stage is inapplicable).
        if (!ValidatedStages.Contains(normalizedStage))
        {
            missingReasons.Add($"Stage '{normalizedStage}' has no validated local objective scorer implemented yet in Quality Evaluation Corpus v1.");
            return BuildReport(
                normalizedStage, evalSetSha256, rubricSha256, entry, annotation, annotationSha256,
                rubric.NormalizerVersion, evaluator, baseline?.BaselineId, candidate,
                new QualityStageMetrics { ExcludedDurationMs = excludedMs },
                QualityGateStatuses.Unscored, [], missingReasons);
        }

        if (!QualityAnnotationStatuses.IsGold(annotation.AnnotationStatus))
        {
            missingReasons.Add($"Annotation status is '{annotation.AnnotationStatus}'; adjudicated 'gold' reference is required for objective scoring.");
            return BuildReport(
                normalizedStage, evalSetSha256, rubricSha256, entry, annotation, annotationSha256,
                rubric.NormalizerVersion, evaluator, baseline?.BaselineId, candidate,
                new QualityStageMetrics { ExcludedDurationMs = excludedMs },
                QualityGateStatuses.Unscored, [], missingReasons);
        }

        if (excludedRegions.Count > 0 && scoredRegions.Count == 0 && !annotation.DurationMs.HasValue)
        {
            missingReasons.Add("ExcludedRegions present without ScoredRegions or DurationMs; cannot construct bounded scored mask.");
            return BuildReport(
                normalizedStage, evalSetSha256, rubricSha256, entry, annotation, annotationSha256,
                rubric.NormalizerVersion, evaluator, null, candidate,
                new QualityStageMetrics { ExcludedDurationMs = excludedMs },
                QualityGateStatuses.Unscored, [], missingReasons);
        }

        QualityBaselineFixtureMetrics? baselineFixture = (baseline?.Fixtures ?? []).FirstOrDefault(f =>
            string.Equals(f.FixtureId, entry.FixtureId, StringComparison.OrdinalIgnoreCase) &&
            string.Equals(f.StageInputSha256, entry.StageInputSha256, StringComparison.OrdinalIgnoreCase) &&
            string.Equals(f.AnnotationSha256, annotationSha256, StringComparison.OrdinalIgnoreCase));

        if (baseline is not null)
        {
            bool hasRequiredBaselineMetric = baselineFixture?.Metrics is { } bm && normalizedStage switch
            {
                "asr" => bm.WordErrorRate.HasValue,
                "vad" => bm.VadF1.HasValue,
                "diarization" => bm.DiarizationErrorRate.HasValue,
                "forced-alignment" => bm.TimestampMedianErrorMs.HasValue,
                "translation" => bm.ChrF.HasValue,
                _ => false,
            };
            if (baselineFixture is null || !hasRequiredBaselineMetric)
            {
                missingReasons.Add($"Supplied baseline '{baseline.BaselineId}' does not contain matching fixture '{entry.FixtureId}' with required '{normalizedStage}' metric.");
                return BuildReport(
                    normalizedStage, evalSetSha256, rubricSha256, entry, annotation, annotationSha256,
                    rubric.NormalizerVersion, evaluator, null, candidate,
                    new QualityStageMetrics { ExcludedDurationMs = excludedMs },
                    QualityGateStatuses.Unscored, [], missingReasons);
            }
        }

        return normalizedStage switch
        {
            "asr" => ScoreAsr(evalSet, evalSetSha256, entry, rubric, rubricSha256, annotation, annotationSha256, evaluator, baseline, baselineFixture, candidate, excludedMs),
            "vad" => ScoreVad(evalSet, evalSetSha256, entry, rubric, rubricSha256, annotation, annotationSha256, evaluator, baseline, baselineFixture, candidate, excludedMs),
            "diarization" => ScoreDiarization(evalSet, evalSetSha256, entry, rubric, rubricSha256, annotation, annotationSha256, evaluator, baseline, baselineFixture, candidate, excludedMs),
            "forced-alignment" => ScoreForcedAlignment(evalSet, evalSetSha256, entry, rubric, rubricSha256, annotation, annotationSha256, evaluator, baseline, baselineFixture, candidate, excludedMs),
            "translation" => ScoreTranslation(evalSet, evalSetSha256, entry, rubric, rubricSha256, annotation, annotationSha256, evaluator, baseline, baselineFixture, candidate, excludedMs),
            _ => BuildReport(
                normalizedStage, evalSetSha256, rubricSha256, entry, annotation, annotationSha256,
                rubric.NormalizerVersion, evaluator, baseline?.BaselineId, candidate,
                new QualityStageMetrics { ExcludedDurationMs = excludedMs },
                QualityGateStatuses.NotApplicable, [], [$"Unsupported stage '{normalizedStage}'."]),
        };
    }

    public static QualityAggregateSummary Aggregate(string stage, IReadOnlyList<QualityScoreReport> reports)
    {
        ArgumentNullException.ThrowIfNull(reports);
        string normalizedStage = stage.Trim().ToLowerInvariant();
        QualityScoreReport[] matching = reports
            .Where(r => string.Equals(r.Stage, normalizedStage, StringComparison.OrdinalIgnoreCase))
            .ToArray();

        // Deliberately includes Fail reports in metric aggregation so high-WER failures remain visible in denominators.
        QualityScoreReport[] scored = matching
            .Where(r => r.QualityStatus is QualityGateStatuses.Pass or QualityGateStatuses.Fail or QualityGateStatuses.Provisional)
            .ToArray();

        int failedOrMissing = matching.Count(r =>
            r.QualityStatus is QualityGateStatuses.Fail or QualityGateStatuses.Unscored);

        var groups = scored
            .GroupBy(r => r.SourceGroupId, StringComparer.OrdinalIgnoreCase)
            .ToArray();

        // Micro WER = sum(S+D+I) / sum(N)
        int totalWords = scored.Where(r => r.Metrics.ReferenceWordCount.HasValue).Sum(r => r.Metrics.ReferenceWordCount!.Value);
        int totalErrors = scored
            .Where(r => r.Metrics.ReferenceWordCount is > 0 && r.Metrics.WordSubstitutions.HasValue && r.Metrics.WordDeletions.HasValue && r.Metrics.WordInsertions.HasValue)
            .Sum(r => r.Metrics.WordSubstitutions!.Value + r.Metrics.WordDeletions!.Value + r.Metrics.WordInsertions!.Value);
        double? microWer = totalWords > 0 ? Math.Round(totalErrors / (double)totalWords, 6) : null;

        // Macro source-group WER (avoids double-counting Cosmonaut excerpt + full).
        double[] groupWers = groups
            .Select(g =>
            {
                double[] vals = g.Select(r => r.Metrics.WordErrorRate).OfType<double>().ToArray();
                return vals.Length > 0 ? vals.Average() : (double?)null;
            })
            .OfType<double>()
            .ToArray();
        double? macroGroupWer = groupWers.Length > 0 ? Math.Round(groupWers.Average(), 6) : null;

        // Time-weighted DER
        double totalDerDur = scored
            .Where(r => r.Metrics.DiarizationErrorRate.HasValue && r.Metrics.DiarizationScoredDurationSeconds is > 0)
            .Sum(r => r.Metrics.DiarizationScoredDurationSeconds!.Value);
        double? weightedDer = totalDerDur > 0
            ? Math.Round(
                scored
                    .Where(r => r.Metrics.DiarizationErrorRate.HasValue && r.Metrics.DiarizationScoredDurationSeconds is > 0)
                    .Sum(r => r.Metrics.DiarizationErrorRate!.Value * r.Metrics.DiarizationScoredDurationSeconds!.Value) / totalDerDur,
                6)
            : null;

        // Macro source-group chrF & VAD F1
        double[] groupChrF = groups
            .Select(g =>
            {
                double[] vals = g.Select(r => r.Metrics.ChrF).OfType<double>().ToArray();
                return vals.Length > 0 ? vals.Average() : (double?)null;
            })
            .OfType<double>()
            .ToArray();
        double? macroChrF = groupChrF.Length > 0 ? Math.Round(groupChrF.Average(), 4) : null;

        double[] groupVadF1 = groups
            .Select(g =>
            {
                double[] vals = g.Select(r => r.Metrics.VadF1).OfType<double>().ToArray();
                return vals.Length > 0 ? vals.Average() : (double?)null;
            })
            .OfType<double>()
            .ToArray();
        double? macroVadF1 = groupVadF1.Length > 0 ? Math.Round(groupVadF1.Average(), 6) : null;

        double[] alignMedians = scored.Select(r => r.Metrics.TimestampMedianErrorMs).OfType<double>().ToArray();
        double? medianAlign = alignMedians.Length > 0 ? Math.Round(Median(alignMedians), 3) : null;

        int totalSilenceHallucinations = scored.Sum(r => r.Metrics.SilenceHallucinationWordCount ?? 0);
        int criticalCount = matching.Sum(r => r.CriticalErrors.Count);

        var worstSlice = new Dictionary<string, double?>(StringComparer.OrdinalIgnoreCase);
        foreach (IGrouping<string, QualityScoreReport> group in groups)
        {
            double? worst = normalizedStage switch
            {
                "asr" => group.Select(r => r.Metrics.WordErrorRate).OfType<double>().DefaultIfEmpty().Max(),
                "diarization" => group.Select(r => r.Metrics.DiarizationErrorRate).OfType<double>().DefaultIfEmpty().Max(),
                "forced-alignment" => group.Select(r => r.Metrics.TimestampMedianErrorMs).OfType<double>().DefaultIfEmpty().Max(),
                "translation" => group.Select(r => r.Metrics.ChrF).OfType<double>().Any()
                    ? group.Select(r => r.Metrics.ChrF).OfType<double>().Min()
                    : null,
                "vad" => group.Select(r => r.Metrics.VadF1).OfType<double>().Any()
                    ? group.Select(r => r.Metrics.VadF1).OfType<double>().Min()
                    : null,
                _ => null,
            };
            worstSlice[group.Key] = worst;
        }

        string? powerNote = groups.Length < 10
            ? $"Small independent source-group count ({groups.Length}); insufficient statistical power for definitive model ranking."
            : null;

        return new QualityAggregateSummary
        {
            Stage = normalizedStage,
            TotalFixtures = matching.Length,
            ScoredFixtures = scored.Length,
            FailedOrMissingFixtures = failedOrMissing,
            IndependentSourceGroupCount = groups.Length,
            MicroWordErrorRate = microWer,
            MacroSourceGroupWordErrorRate = macroGroupWer,
            TimeWeightedDiarizationErrorRate = weightedDer,
            MacroSourceGroupChrF = macroChrF,
            MacroSourceGroupVadF1 = macroVadF1,
            MedianAlignmentErrorMs = medianAlign,
            TotalSilenceHallucinationWords = totalSilenceHallucinations,
            CriticalErrorCount = criticalCount,
            StatisticalPowerNote = powerNote,
            WorstSliceBySourceGroup = worstSlice,
        };
    }

    private static QualityScoreReport ScoreAsr(
        QualityEvalSetManifest evalSet,
        string evalSetSha256,
        QualityEvalSetEntry entry,
        QualityRubric rubric,
        string rubricSha256,
        QualityAnnotationReference annotation,
        string annotationSha256,
        QualityEvaluatorIdentity evaluator,
        QualityBaselineManifest? baseline,
        QualityBaselineFixtureMetrics? baselineFixture,
        QualityCandidateOutput candidate,
        long excludedMs)
    {
        if (annotation.ReferenceTranscript is null)
        {
            return BuildReport(
                "asr", evalSetSha256, rubricSha256, entry, annotation, annotationSha256,
                rubric.NormalizerVersion, evaluator, baseline?.BaselineId, candidate,
                new QualityStageMetrics { ExcludedDurationMs = excludedMs },
                QualityGateStatuses.Unscored, [], ["ReferenceTranscript is null in gold annotation."]);
        }

        if (candidate.Transcript is null)
        {
            return BuildReport(
                "asr", evalSetSha256, rubricSha256, entry, annotation, annotationSha256,
                rubric.NormalizerVersion, evaluator, baseline?.BaselineId, candidate,
                new QualityStageMetrics { ExcludedDurationMs = excludedMs },
                QualityGateStatuses.Fail, ["Candidate ASR transcript is null."], []);
        }

        TextAlignmentCounts wordCounts = QualityTextNormalizer.ComputeWordAlignment(annotation.ReferenceTranscript, candidate.Transcript);
        TextAlignmentCounts charCounts = QualityTextNormalizer.ComputeCharacterAlignment(annotation.ReferenceTranscript, candidate.Transcript);

        var criticalErrors = new List<string>();
        CheckWordTimestampsStructural(candidate.Words, annotation.DurationMs, criticalErrors);

        // Silence fixture: ReferenceWordCount == 0 => WER stays null, hallucinations counted explicitly.
        if (wordCounts.ReferenceCount == 0 && wordCounts.SilenceHallucinationCount > 0)
        {
            criticalErrors.Add($"Silence hallucination: {wordCounts.SilenceHallucinationCount} fabricated word(s) on silent reference.");
        }

        var metrics = new QualityStageMetrics
        {
            WordErrorRate = wordCounts.ErrorRate,
            CharacterErrorRate = charCounts.ErrorRate,
            WordSubstitutions = wordCounts.Substitutions,
            WordDeletions = wordCounts.Deletions,
            WordInsertions = wordCounts.Insertions,
            ReferenceWordCount = wordCounts.ReferenceCount,
            SilenceHallucinationWordCount = wordCounts.ReferenceCount == 0 ? wordCounts.SilenceHallucinationCount : 0,
            ExcludedDurationMs = excludedMs,
        };

        bool failedGate = criticalErrors.Count > 0;
        if (metrics.WordErrorRate.HasValue && metrics.WordErrorRate.Value > rubric.AsrMaxWordErrorRate)
        {
            failedGate = true;
        }
        if (metrics.WordErrorRate.HasValue &&
            baselineFixture?.Metrics.WordErrorRate is double baseWer &&
            metrics.WordErrorRate.Value > baseWer + rubric.AsrMaxDeltaVsBaseline)
        {
            failedGate = true;
        }

        string status = ResolveFinalStatus(failedGate, evalSet.IsProvisionalPilot, rubric.CalibratedOnDev);
        return BuildReport(
            "asr", evalSetSha256, rubricSha256, entry, annotation, annotationSha256,
            rubric.NormalizerVersion, evaluator, baseline?.BaselineId, candidate,
            metrics, status, criticalErrors, []);
    }

    private static QualityScoreReport ScoreVad(
        QualityEvalSetManifest evalSet,
        string evalSetSha256,
        QualityEvalSetEntry entry,
        QualityRubric rubric,
        string rubricSha256,
        QualityAnnotationReference annotation,
        string annotationSha256,
        QualityEvaluatorIdentity evaluator,
        QualityBaselineManifest? baseline,
        QualityBaselineFixtureMetrics? baselineFixture,
        QualityCandidateOutput candidate,
        long excludedMs)
    {
        if (annotation.VadRegions.Count == 0 && annotation.ScoredRegions.Count == 0)
        {
            return BuildReport(
                "vad", evalSetSha256, rubricSha256, entry, annotation, annotationSha256,
                rubric.NormalizerVersion, evaluator, baseline?.BaselineId, candidate,
                new QualityStageMetrics { ExcludedDurationMs = excludedMs },
                QualityGateStatuses.Unscored, [], ["No gold VAD regions present in annotation."]);
        }

        List<(double Start, double End)> refIntervals = MergeIntervals(annotation.VadRegions.Select(static r => (r.StartMs / 1000.0, r.EndMs / 1000.0)));
        List<(double Start, double End)> hypIntervals = MergeIntervals(candidate.VadRegions.Select(static r => (r.StartMs / 1000.0, r.EndMs / 1000.0)));

        List<(double Start, double End)>? scoredMask = BuildScoredMask(annotation);
        if (scoredMask is not null)
        {
            refIntervals = IntersectIntervalLists(refIntervals, scoredMask);
            hypIntervals = IntersectIntervalLists(hypIntervals, scoredMask);
        }

        double refSec = TotalDuration(refIntervals);
        double hypSec = TotalDuration(hypIntervals);
        double tpSec = TotalDuration(IntersectIntervalLists(refIntervals, hypIntervals));
        double fpSec = Math.Max(0.0, hypSec - tpSec);
        double fnSec = Math.Max(0.0, refSec - tpSec);

        double? precision = hypSec > 1e-9 ? Math.Round(tpSec / hypSec, 6) : (refSec <= 1e-9 ? 1.0 : 0.0);
        double? recall = refSec > 1e-9 ? Math.Round(tpSec / refSec, 6) : (hypSec <= 1e-9 ? 1.0 : 0.0);
        double? f1 = (precision.HasValue && recall.HasValue && precision.Value + recall.Value > 1e-9)
            ? Math.Round(2.0 * precision.Value * recall.Value / (precision.Value + recall.Value), 6)
            : 0.0;

        (double? onsetMedianMs, double? offsetMedianMs) = ComputeVadBoundaryErrorsMs(refIntervals, hypIntervals);

        var metrics = new QualityStageMetrics
        {
            VadPrecision = precision,
            VadRecall = recall,
            VadF1 = f1,
            VadFalseAlarmSeconds = Math.Round(fpSec, 6),
            VadMissSeconds = Math.Round(fnSec, 6),
            VadOnsetMedianErrorMs = onsetMedianMs,
            VadOffsetMedianErrorMs = offsetMedianMs,
            VadReferenceSpeechSeconds = Math.Round(refSec, 6),
            ExcludedDurationMs = excludedMs,
        };

        bool failedGate = false;
        if (f1.HasValue &&
            baselineFixture?.Metrics.VadF1 is double baseF1 &&
            f1.Value < baseF1 - rubric.VadMaxF1DropVsBaseline)
        {
            failedGate = true;
        }

        var vadReasons = new List<string>();
        bool vadMissingBaseline = baselineFixture?.Metrics.VadF1 is not double;
        if (vadMissingBaseline)
        {
            vadReasons.Add("No baseline VadF1 supplied; relative VAD regression gate could not be evaluated.");
        }
        string status = ResolveFinalStatus(failedGate, evalSet.IsProvisionalPilot, rubric.CalibratedOnDev, missingRelativeBaseline: vadMissingBaseline);
        return BuildReport(
            "vad", evalSetSha256, rubricSha256, entry, annotation, annotationSha256,
            rubric.NormalizerVersion, evaluator, baseline?.BaselineId, candidate,
            metrics, status, [], vadReasons);
    }

    private static QualityScoreReport ScoreDiarization(
        QualityEvalSetManifest evalSet,
        string evalSetSha256,
        QualityEvalSetEntry entry,
        QualityRubric rubric,
        string rubricSha256,
        QualityAnnotationReference annotation,
        string annotationSha256,
        QualityEvaluatorIdentity evaluator,
        QualityBaselineManifest? baseline,
        QualityBaselineFixtureMetrics? baselineFixture,
        QualityCandidateOutput candidate,
        long excludedMs)
    {
        if (annotation.SpeakerTurns.Count == 0)
        {
            return BuildReport(
                "diarization", evalSetSha256, rubricSha256, entry, annotation, annotationSha256,
                rubric.NormalizerVersion, evaluator, baseline?.BaselineId, candidate,
                new QualityStageMetrics { ExcludedDurationMs = excludedMs },
                QualityGateStatuses.Unscored, [], ["No gold speakerTurns present in annotation."]);
        }

        List<(double Start, double End)>? baseMask = BuildScoredMask(annotation);
        IReadOnlyList<DiarizationTurn> maskedRefs = baseMask is null
            ? annotation.SpeakerTurns
            : ClipTurnsToMask(annotation.SpeakerTurns, baseMask);
        IReadOnlyList<DiarizationTurn> maskedHyps = baseMask is null
            ? candidate.SpeakerTurns
            : ClipTurnsToMask(candidate.SpeakerTurns, baseMask);

        if (maskedRefs.Count == 0)
        {
            return BuildReport(
                "diarization", evalSetSha256, rubricSha256, entry, annotation, annotationSha256,
                rubric.NormalizerVersion, evaluator, baseline?.BaselineId, candidate,
                new QualityStageMetrics { ExcludedDurationMs = excludedMs },
                QualityGateStatuses.Unscored, [], ["No reference speaker speech remains inside scored regions."]);
        }

        // Overlap-only diagnostic DER: restrict strictly to intervals where >= 2 reference speakers overlap.
        double? overlapOnlyDer = null;
        List<(double Start, double End)> overlapMask = FindOverlapIntervals(maskedRefs);
        if (overlapMask.Count > 0)
        {
            IReadOnlyList<DiarizationTurn> ovRefs = ClipTurnsToMask(maskedRefs, overlapMask);
            IReadOnlyList<DiarizationTurn> ovHyps = ClipTurnsToMask(maskedHyps, overlapMask);
            if (ovRefs.Count > 0)
            {
                overlapOnlyDer = DiarizationErrorRate.Evaluate(ovRefs, ovHyps).DiarizationErrorRate;
            }
        }

        // Honor rubric.DiarizationIncludeOverlap for primary and zero-collar evaluations.
        IReadOnlyList<DiarizationTurn> scoredRefs = maskedRefs;
        IReadOnlyList<DiarizationTurn> scoredHyps = maskedHyps;
        if (!rubric.DiarizationIncludeOverlap && overlapMask.Count > 0)
        {
            scoredRefs = SubtractMaskFromTurns(maskedRefs, overlapMask);
            scoredHyps = SubtractMaskFromTurns(maskedHyps, overlapMask);
            if (scoredRefs.Count == 0)
            {
                return BuildReport(
                    "diarization", evalSetSha256, rubricSha256, entry, annotation, annotationSha256,
                    rubric.NormalizerVersion, evaluator, baseline?.BaselineId, candidate,
                    new QualityStageMetrics { ExcludedDurationMs = excludedMs, DiarizationErrorRateOverlapOnly = overlapOnlyDer },
                    QualityGateStatuses.Unscored, [], ["No non-overlapping reference speaker speech remains after excluding overlap."]);
            }
        }

        DiarizationEvaluationResult zeroCollar = DiarizationErrorRate.Evaluate(scoredRefs, scoredHyps);

        // Primary DER: apply collar around reference turn boundaries (default 250 ms).
        DiarizationEvaluationResult primary = zeroCollar;
        if (rubric.DiarizationCollarSeconds > 1e-9)
        {
            List<(double Start, double End)> collarExclusions = MergeIntervals(
                scoredRefs.SelectMany(t => new[]
                {
                    (Math.Max(0.0, t.StartSeconds - rubric.DiarizationCollarSeconds), t.StartSeconds + rubric.DiarizationCollarSeconds),
                    (Math.Max(0.0, t.EndSeconds - rubric.DiarizationCollarSeconds), t.EndSeconds + rubric.DiarizationCollarSeconds),
                }));
            IReadOnlyList<DiarizationTurn> collarRefs = SubtractMaskFromTurns(scoredRefs, collarExclusions);
            IReadOnlyList<DiarizationTurn> collarHyps = SubtractMaskFromTurns(scoredHyps, collarExclusions);
            if (collarRefs.Count > 0)
            {
                primary = DiarizationErrorRate.Evaluate(collarRefs, collarHyps);
            }
        }

        var metrics = new QualityStageMetrics
        {
            DiarizationErrorRate = primary.DiarizationErrorRate,
            DiarizationErrorRateZeroCollar = zeroCollar.DiarizationErrorRate,
            DiarizationErrorRateOverlapOnly = overlapOnlyDer,
            DiarizationMissedSpeechRate = primary.MissedSpeechRate,
            DiarizationFalseAlarmRate = primary.FalseAlarmRate,
            DiarizationSpeakerConfusionRate = primary.SpeakerConfusionRate,
            DiarizationScoredDurationSeconds = primary.TotalReferenceSpeechSeconds,
            ReferenceSpeakerCount = zeroCollar.ReferenceSpeakerCount,
            HypothesisSpeakerCount = zeroCollar.HypothesisSpeakerCount,
            ExcludedDurationMs = excludedMs,
        };

        bool failedGate = false;
        if (baselineFixture?.Metrics.DiarizationErrorRate is double baseDer &&
            primary.DiarizationErrorRate > baseDer + rubric.DiarizationMaxDeltaVsBaseline)
        {
            failedGate = true;
        }

        var diarReasons = new List<string>();
        bool diarMissingBaseline = baselineFixture?.Metrics.DiarizationErrorRate is not double;
        if (diarMissingBaseline)
        {
            diarReasons.Add("No baseline DiarizationErrorRate supplied; relative diarization regression gate could not be evaluated.");
        }
        string status = ResolveFinalStatus(failedGate, evalSet.IsProvisionalPilot, rubric.CalibratedOnDev, missingRelativeBaseline: diarMissingBaseline);
        return BuildReport(
            "diarization", evalSetSha256, rubricSha256, entry, annotation, annotationSha256,
            rubric.NormalizerVersion, evaluator, baseline?.BaselineId, candidate,
            metrics, status, [], diarReasons);
    }

    private static QualityScoreReport ScoreForcedAlignment(
        QualityEvalSetManifest evalSet,
        string evalSetSha256,
        QualityEvalSetEntry entry,
        QualityRubric rubric,
        string rubricSha256,
        QualityAnnotationReference annotation,
        string annotationSha256,
        QualityEvaluatorIdentity evaluator,
        QualityBaselineManifest? baseline,
        QualityBaselineFixtureMetrics? baselineFixture,
        QualityCandidateOutput candidate,
        long excludedMs)
    {
        if (annotation.Words.Count == 0)
        {
            return BuildReport(
                "forced-alignment", evalSetSha256, rubricSha256, entry, annotation, annotationSha256,
                rubric.NormalizerVersion, evaluator, baseline?.BaselineId, candidate,
                new QualityStageMetrics { ExcludedDurationMs = excludedMs },
                QualityGateStatuses.Unscored, [], ["No gold word timestamps present in annotation."]);
        }

        var criticalErrors = new List<string>();
        CheckWordTimestampsStructural(candidate.Words, annotation.DurationMs, criticalErrors);

        // Monotonic LCS alignment on normalized word text so skipped/extra words never shift subsequent matches.
        List<(QualityWordTiming Ref, QualityWordTiming Hyp)> matched = AlignWordsLcs(annotation.Words, candidate.Words);
        double coverage = matched.Count / (double)annotation.Words.Count;

        var boundaryErrorsMs = new List<double>(matched.Count * 2);
        int withinToleranceCount = 0;
        foreach ((QualityWordTiming r, QualityWordTiming h) in matched)
        {
            double startErr = Math.Abs(h.StartMs - r.StartMs);
            double endErr = Math.Abs(h.EndMs - r.EndMs);
            boundaryErrorsMs.Add(startErr);
            boundaryErrorsMs.Add(endErr);
            if (startErr <= rubric.AlignmentBoundaryToleranceMs && endErr <= rubric.AlignmentBoundaryToleranceMs)
            {
                withinToleranceCount++;
            }
        }

        double? medianMs = boundaryErrorsMs.Count > 0 ? Math.Round(Median(boundaryErrorsMs), 3) : null;
        double? meanMs = boundaryErrorsMs.Count > 0 ? Math.Round(boundaryErrorsMs.Average(), 3) : null;
        double? p95Ms = boundaryErrorsMs.Count >= 2 ? Math.Round(Percentile(boundaryErrorsMs, 0.95), 3) : null;
        double? tolPassRate = matched.Count > 0 ? Math.Round(withinToleranceCount / (double)matched.Count, 6) : 0.0;

        var metrics = new QualityStageMetrics
        {
            TimestampMedianErrorMs = medianMs,
            TimestampMeanErrorMs = meanMs,
            TimestampP95ErrorMs = p95Ms,
            TimestampCoverage = Math.Round(coverage, 6),
            BoundaryTolerancePassRate = tolPassRate,
            ReferenceWordTimingCount = annotation.Words.Count,
            MatchedWordTimingCount = matched.Count,
            ExcludedDurationMs = excludedMs,
        };

        bool failedGate = criticalErrors.Count > 0 || coverage < rubric.AlignmentMinCoverage;
        if (medianMs.HasValue &&
            baselineFixture?.Metrics.TimestampMedianErrorMs is double baseMedian &&
            medianMs.Value > baseMedian + rubric.AlignmentMaxMedianDeltaMs)
        {
            failedGate = true;
        }

        string status = ResolveFinalStatus(failedGate, evalSet.IsProvisionalPilot, rubric.CalibratedOnDev);
        return BuildReport(
            "forced-alignment", evalSetSha256, rubricSha256, entry, annotation, annotationSha256,
            rubric.NormalizerVersion, evaluator, baseline?.BaselineId, candidate,
            metrics, status, criticalErrors, []);
    }

    private static QualityScoreReport ScoreTranslation(
        QualityEvalSetManifest evalSet,
        string evalSetSha256,
        QualityEvalSetEntry entry,
        QualityRubric rubric,
        string rubricSha256,
        QualityAnnotationReference annotation,
        string annotationSha256,
        QualityEvaluatorIdentity evaluator,
        QualityBaselineManifest? baseline,
        QualityBaselineFixtureMetrics? baselineFixture,
        QualityCandidateOutput candidate,
        long excludedMs)
    {
        string? locale = candidate.TargetLanguage;
        if (string.IsNullOrWhiteSpace(locale))
        {
            return BuildReport(
                "translation", evalSetSha256, rubricSha256, entry, annotation, annotationSha256,
                rubric.NormalizerVersion, evaluator, baseline?.BaselineId, candidate,
                new QualityStageMetrics { ExcludedDurationMs = excludedMs },
                QualityGateStatuses.Unscored, [], ["No target language supplied for translation scoring."]);
        }

        List<string> references = CollectReferenceTranslations(annotation, locale);
        if (references.Count == 0)
        {
            return BuildReport(
                "translation", evalSetSha256, rubricSha256, entry, annotation, annotationSha256,
                rubric.NormalizerVersion, evaluator, baseline?.BaselineId, candidate,
                new QualityStageMetrics { ExcludedDurationMs = excludedMs },
                QualityGateStatuses.Unscored, [], [$"No gold reference translation for target language '{locale}'."]);
        }

        if (candidate.Translation is null)
        {
            return BuildReport(
                "translation", evalSetSha256, rubricSha256, entry, annotation, annotationSha256,
                rubric.NormalizerVersion, evaluator, baseline?.BaselineId, candidate,
                new QualityStageMetrics { ExcludedDurationMs = excludedMs },
                QualityGateStatuses.Fail, ["Candidate translation is null."], []);
        }

        string? inputContractError = ValidateTranslationInputContract(entry, annotation, candidate);
        if (inputContractError is not null)
        {
            return BuildReport(
                "translation", evalSetSha256, rubricSha256, entry, annotation, annotationSha256,
                rubric.NormalizerVersion, evaluator, baseline?.BaselineId, candidate,
                new QualityStageMetrics { ExcludedDurationMs = excludedMs },
                QualityGateStatuses.Unscored, [], [inputContractError]);
        }

        // Multiple valid references: retain the best chrF and its stable zero-based index.
        int bestReferenceIndex = 0;
        double bestChrF = -1d;
        for (int i = 0; i < references.Count; i++)
        {
            double score = ChrFMetric.Score(references[i], candidate.Translation);
            if (score > bestChrF)
            {
                bestChrF = score;
                bestReferenceIndex = i;
            }
        }

        string bestReference = references[bestReferenceIndex];
        double chrF100 = Math.Round(bestChrF * 100.0, 4);
        var criticalErrors = new List<string>();
        CheckTranslationCriticalErrors(annotation, candidate, bestReference, locale, criticalErrors);

        QualityHumanReviewRecord[] bilingualReviews = candidate.HumanReviews
            .Where(static r => r.IsBilingual && !string.IsNullOrWhiteSpace(r.ReviewerId))
            .ToArray();
        QualityHumanReviewRecord? invalidRatingReview = bilingualReviews
            .FirstOrDefault(static r => r.SemanticFidelity is < 1 or > 5);
        if (invalidRatingReview is not null)
        {
            return BuildReport(
                "translation", evalSetSha256, rubricSha256, entry, annotation, annotationSha256,
                rubric.NormalizerVersion, evaluator, baseline?.BaselineId, candidate,
                new QualityStageMetrics { ExcludedDurationMs = excludedMs },
                QualityGateStatuses.Unscored, [],
                [$"Candidate review by '{invalidRatingReview.ReviewerId}' has semanticFidelity outside the 1-5 range."]);
        }

        foreach (QualityHumanReviewRecord review in bilingualReviews
                     .GroupBy(static r => r.ReviewerId, StringComparer.OrdinalIgnoreCase)
                     .Where(static g => g.Any(static r => r.CriticalError))
                     .Select(static g => g.First(static r => r.CriticalError)))
        {
            string detail = string.IsNullOrWhiteSpace(review.MainDefect) ? "unspecified critical error" : review.MainDefect;
            criticalErrors.Add($"Bilingual reviewer '{review.ReviewerId}' reported a critical error: {detail}.");
        }

        double[] semanticRatings = bilingualReviews
            .Where(static r => r.SemanticFidelity.HasValue)
            .GroupBy(static r => r.ReviewerId, StringComparer.OrdinalIgnoreCase)
            .Select(static g => g.First().SemanticFidelity!.Value)
            .Select(static rating => (double)rating)
            .ToArray();
        int semanticReviewCount = semanticRatings.Length;
        double? semanticQuality = semanticReviewCount > 0
            ? Math.Round(Median(semanticRatings) * 20.0, 4)
            : null;

        string? inputTranscriptSha256 = string.IsNullOrEmpty(candidate.InputTranscript)
            ? null
            : QualityCorpusValidator.ComputeUtf8Sha256(candidate.InputTranscript);
        var metrics = new QualityStageMetrics
        {
            ChrF = chrF100,
            Comet = null,
            SemanticQuality = semanticQuality,
            SemanticReviewCount = semanticReviewCount,
            ReferenceCharacterCount = bestReference.Length,
            ReferenceTranslationCount = references.Count,
            SelectedReferenceIndex = bestReferenceIndex,
            TranslationInputMode = entry.TranslationInputMode,
            InputTranscriptSha256 = inputTranscriptSha256,
            UpstreamAsrReportSha256 = candidate.UpstreamAsrReportSha256,
            ExcludedDurationMs = excludedMs,
        };

        bool failedGate = criticalErrors.Count > 0;
        if (semanticQuality.HasValue && semanticQuality.Value < rubric.MinHumanMedianRating * 20.0)
        {
            failedGate = true;
        }
        if (baselineFixture?.Metrics.ChrF is double baseChrF &&
            chrF100 < baseChrF + rubric.TranslationMinChrFDeltaVsBaseline)
        {
            failedGate = true;
        }

        var trReasons = new List<string> { "COMET local checkpoint not configured; comet reported as null." };
        bool trMissingBaseline = baselineFixture?.Metrics.ChrF is not double;
        if (trMissingBaseline)
        {
            trReasons.Add("No baseline ChrF supplied; relative translation regression gate could not be evaluated.");
        }
        bool missingSemanticReview = rubric.TranslationRequireSemanticReview &&
                                     semanticReviewCount < rubric.MinHumanReviewersForProduction;
        if (missingSemanticReview)
        {
            trReasons.Add(
                $"Independent bilingual semantic review incomplete: {semanticReviewCount}/{rubric.MinHumanReviewersForProduction} reviewers.");
        }
        string status = ResolveFinalStatus(
            failedGate,
            evalSet.IsProvisionalPilot,
            rubric.CalibratedOnDev,
            missingRelativeBaseline: trMissingBaseline || missingSemanticReview);
        return BuildReport(
            "translation", evalSetSha256, rubricSha256, entry, annotation, annotationSha256,
            rubric.NormalizerVersion, evaluator, baseline?.BaselineId, candidate,
            metrics, status, criticalErrors, trReasons);
    }

    private static List<string> CollectReferenceTranslations(
        QualityAnnotationReference annotation,
        string locale)
    {
        var references = new List<string>();
        if (!annotation.ReferenceTranslations.TryGetValue(locale, out string? primary) ||
            string.IsNullOrWhiteSpace(primary))
        {
            return references;
        }
        references.Add(primary);
        if (annotation.ReferenceTranslationAlternatives.TryGetValue(locale, out IReadOnlyList<string>? alternatives))
        {
            foreach (string alternative in alternatives.Where(static a => !string.IsNullOrWhiteSpace(a)))
            {
                if (!references.Contains(alternative, StringComparer.Ordinal))
                {
                    references.Add(alternative);
                }
            }
        }
        return references;
    }

    private static string? ValidateTranslationInputContract(
        QualityEvalSetEntry entry,
        QualityAnnotationReference annotation,
        QualityCandidateOutput candidate)
    {
        // Backward compatibility: pre-r9 evalsets did not pin a translation input contract.
        if (string.IsNullOrWhiteSpace(entry.TranslationInputMode) &&
            string.IsNullOrWhiteSpace(candidate.TranslationInputMode))
        {
            return null;
        }

        if (!string.Equals(entry.TranslationInputMode, candidate.TranslationInputMode, StringComparison.OrdinalIgnoreCase))
        {
            return $"Candidate translationInputMode '{candidate.TranslationInputMode ?? "(null)"}' does not match evalset mode '{entry.TranslationInputMode ?? "(null)"}'.";
        }
        if (string.IsNullOrWhiteSpace(candidate.InputTranscript))
        {
            return "Candidate must record the transcript actually supplied to the translation model.";
        }

        if (string.Equals(entry.TranslationInputMode, "gold-transcript", StringComparison.OrdinalIgnoreCase))
        {
            if (string.IsNullOrWhiteSpace(annotation.ReferenceTranscript))
            {
                return "Gold annotation is missing ReferenceTranscript; cannot validate gold-transcript input contract.";
            }
            if (!string.Equals(
                    candidate.InputTranscript.Trim(),
                    annotation.ReferenceTranscript.Trim(),
                    StringComparison.Ordinal))
            {
                return "Translation-only candidate did not use the pinned gold/reference source transcript.";
            }
        }
        else if (string.Equals(entry.TranslationInputMode, "asr-output", StringComparison.OrdinalIgnoreCase))
        {
            if (!QualityCorpusValidator.IsValidSha256(candidate.UpstreamAsrReportSha256))
            {
                return "ASR-to-translation candidate must record a valid upstreamAsrReportSha256.";
            }
        }
        else
        {
            return $"Unsupported translationInputMode '{entry.TranslationInputMode}'.";
        }

        return null;
    }

    private static void CheckTranslationCriticalErrors(
        QualityAnnotationReference annotation,
        QualityCandidateOutput candidate,
        string reference,
        string locale,
        List<string> criticalErrors)
    {
        string translated = candidate.Translation ?? string.Empty;
        if (string.IsNullOrWhiteSpace(translated))
        {
            criticalErrors.Add("Candidate translation is empty or whitespace.");
            return;
        }

        if (!string.IsNullOrWhiteSpace(annotation.ReferenceTranscript) &&
            !string.Equals(annotation.Language, locale, StringComparison.OrdinalIgnoreCase) &&
            string.Equals(
                NormalizeTranslationComparison(annotation.ReferenceTranscript),
                NormalizeTranslationComparison(translated),
                StringComparison.Ordinal))
        {
            criticalErrors.Add("Candidate translation is an untranslated copy of the source transcript.");
        }

        if (annotation.TranslationCriticalTerms.TryGetValue(locale, out IReadOnlyList<string>? criticalTerms))
        {
            foreach (string term in criticalTerms.Where(static term => !string.IsNullOrWhiteSpace(term)))
            {
                if (!ContainsCompleteTerm(translated, term))
                {
                    criticalErrors.Add($"Critical term/entity not preserved: '{term}'.");
                }
            }
        }

        // Negation polarity is compared within the target locale against the best gold reference.
        if (ContainsNegation(reference, locale) != ContainsNegation(translated, locale))
        {
            criticalErrors.Add("Negation polarity differs from the reference translation.");
        }

        if (!string.Equals(
                NormalizeTranslationComparison(reference),
                NormalizeTranslationComparison(translated),
                StringComparison.Ordinal))
        {
            string[] candidateNumbers = ExtractSortedDigitNumbers(translated);
            string[] referenceNumbers = ExtractSortedDigitNumbers(reference);
            bool hasSourceTranscript = !string.IsNullOrWhiteSpace(annotation.ReferenceTranscript);
            string[] sourceNumbers = hasSourceTranscript
                ? ExtractSortedDigitNumbers(annotation.ReferenceTranscript!)
                : [];
            bool matchesReferenceNumbers = referenceNumbers.SequenceEqual(candidateNumbers, StringComparer.Ordinal);
            bool matchesSourceNumbers = hasSourceTranscript &&
                                        sourceNumbers.SequenceEqual(candidateNumbers, StringComparer.Ordinal);
            if (!matchesReferenceNumbers && !matchesSourceNumbers)
            {
                string expectedLabel = hasSourceTranscript ? "source" : "reference";
                string[] expectedNumbers = hasSourceTranscript ? sourceNumbers : referenceNumbers;
                criticalErrors.Add(
                    $"Numeric content differs: {expectedLabel} [{string.Join(", ", expectedNumbers)}], candidate [{string.Join(", ", candidateNumbers)}].");
            }
        }
    }

    private static string NormalizeTranslationComparison(string value) =>
        string.Join(' ', value.Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries)).Trim();

    private static bool ContainsCompleteTerm(string text, string term)
    {
        int index = text.IndexOf(term, StringComparison.OrdinalIgnoreCase);
        while (index >= 0)
        {
            bool leftBoundary = index == 0 || !char.IsLetterOrDigit(text[index - 1]);
            int end = index + term.Length;
            bool rightBoundary = end == text.Length || !char.IsLetterOrDigit(text[end]);
            if (leftBoundary && rightBoundary)
            {
                return true;
            }
            index = text.IndexOf(term, index + 1, StringComparison.OrdinalIgnoreCase);
        }
        return false;
    }

    private static string[] ExtractSortedDigitNumbers(string text)
    {
        string[] numbers = ExtractDigitNumbers(text);
        Array.Sort(numbers, StringComparer.Ordinal);
        return numbers;
    }

    private static bool ContainsNegation(string text, string locale)
    {
        string normalized = text.Replace('\u2019', '\'').Replace('\u2018', '\'');
        string[] words = locale.StartsWith("es", StringComparison.OrdinalIgnoreCase)
            ? ["no", "nunca", "jamas", "jamás", "tampoco", "nadie", "nada", "ningun", "ningún", "ninguna", "ni"]
            : locale.StartsWith("en", StringComparison.OrdinalIgnoreCase)
                ? ["no", "not", "never", "none", "nobody", "nothing", "neither", "nor", "cannot", "n't"]
                : [];
        if (words.Length == 0)
        {
            return false;
        }

        // English contractions carry negation in the "n't" suffix (don't, isn't, won't).
        if (locale.StartsWith("en", StringComparison.OrdinalIgnoreCase) &&
            normalized.Contains("n't", StringComparison.OrdinalIgnoreCase))
        {
            return true;
        }

        foreach (string word in words)
        {
            int index = normalized.IndexOf(word, StringComparison.OrdinalIgnoreCase);
            while (index >= 0)
            {
                bool leftBoundary = index == 0 || !char.IsLetter(normalized[index - 1]);
                int end = index + word.Length;
                bool rightBoundary = end == normalized.Length || !char.IsLetter(normalized[end]);
                if (leftBoundary && rightBoundary)
                {
                    return true;
                }
                index = normalized.IndexOf(word, index + word.Length, StringComparison.OrdinalIgnoreCase);
            }
        }
        return false;
    }

    private static string[] ExtractDigitNumbers(string text)
    {
        var numbers = new List<string>();
        int index = 0;
        while (index < text.Length)
        {
            if (!char.IsDigit(text[index]))
            {
                index++;
                continue;
            }

            int start = index;
            while (index < text.Length && (char.IsDigit(text[index]) || text[index] is '.' or ','))
            {
                index++;
            }
            numbers.Add(text[start..index].TrimEnd('.', ',').Replace(',', '.'));
        }
        return numbers.ToArray();
    }

    private static string ResolveFinalStatus(
        bool failedGate,
        bool isProvisionalPilot,
        bool calibratedOnDev,
        bool missingRelativeBaseline = false)
    {
        if (failedGate)
        {
            return QualityGateStatuses.Fail;
        }
        return (isProvisionalPilot || !calibratedOnDev || missingRelativeBaseline)
            ? QualityGateStatuses.Provisional
            : QualityGateStatuses.Pass;
    }

    private static QualityEvaluatorIdentity BuildEvaluatorIdentity(string stage, QualityRubric rubric)
    {
        string configSignature = stage switch
        {
            "asr" => $"stage=asr;norm={rubric.NormalizerVersion};maxWer={rubric.AsrMaxWordErrorRate:F4}",
            "vad" => $"stage=vad;maxF1Drop={rubric.VadMaxF1DropVsBaseline:F4}",
            "diarization" => $"stage=diarization;collar={rubric.DiarizationCollarSeconds:F3};overlap={rubric.DiarizationIncludeOverlap}",
            "forced-alignment" => $"stage=forced-alignment;tolMs={rubric.AlignmentBoundaryToleranceMs:F1};minCov={rubric.AlignmentMinCoverage:F3}",
            "translation" => $"stage=translation;metric=chrf;order=6;beta=2;scale=0-100;refs=primary+alternatives;semantic=human-median-x20;semanticRequired={rubric.TranslationRequireSemanticReview}",
            _ => $"stage={stage};unvalidated",
        };
        string units = stage switch
        {
            "asr" => "WER/CER ratio (lower is better)",
            "vad" => "Precision/Recall/F1 ratio (higher is better); FA/Miss seconds & boundary ms (lower is better)",
            "diarization" => "DER ratio (lower is better); 250ms collar primary + zero-collar/overlap diagnostics",
            "forced-alignment" => "Boundary error ms (lower is better); Coverage & pass rate ratio (higher is better)",
            "translation" => "chrF 0-100 (higher is better); semantic quality 0-100 from independent bilingual reviews; critical errors fail",
            _ => "unvalidated",
        };
        return new QualityEvaluatorIdentity
        {
            Id = $"trackdub-quality-{stage}",
            Version = ScorerVersion,
            ConfigSha256 = QualityCorpusValidator.ComputeUtf8Sha256(configSignature),
            UnitsAndDirection = units,
        };
    }

    private static QualityScoreReport BuildReport(
        string stage,
        string evalSetSha256,
        string rubricSha256,
        QualityEvalSetEntry entry,
        QualityAnnotationReference annotation,
        string annotationSha256,
        string normalizerVersion,
        QualityEvaluatorIdentity evaluator,
        string? baselineId,
        QualityCandidateOutput candidate,
        QualityStageMetrics metrics,
        string status,
        IReadOnlyList<string> criticalErrors,
        IReadOnlyList<string> missingReasons) => new()
        {
            EvalSetSha256 = evalSetSha256,
            RubricSha256 = rubricSha256,
            FixtureId = entry.FixtureId,
            SourceGroupId = entry.SourceGroupId,
            OriginalSha256 = entry.OriginalSha256,
            StageInputSha256 = entry.StageInputSha256,
            AnnotationRevision = annotation.AnnotationRevision,
            AnnotationSha256 = annotationSha256,
            AnnotationStatus = annotation.AnnotationStatus,
            Stage = stage,
            ModelId = candidate.ModelId ?? "unknown",
            ModelRevision = candidate.ModelRevision ?? "unknown",
            ModelArtifactSha256 = candidate.ModelArtifactSha256,
            RequestedProvider = candidate.RequestedProvider,
            PlannedAcceleration = candidate.PlannedAcceleration,
            ActualProvider = candidate.ActualProvider,
            ExecutionVerificationLevel = candidate.ExecutionVerificationLevel,
            OutputSha256 = candidate.OutputSha256,
            NormalizerVersion = normalizerVersion,
            Evaluator = evaluator,
            BaselineId = baselineId,
            Metrics = metrics,
            QualityStatus = status,
            CriticalErrors = criticalErrors,
            MissingReasons = missingReasons,
        };

    private static void CheckWordTimestampsStructural(
        IReadOnlyList<QualityWordTiming> words,
        long? durationMs,
        List<string> criticalErrors)
    {
        long previousStart = -1;
        for (int i = 0; i < words.Count; i++)
        {
            QualityWordTiming w = words[i];
            if (w.StartMs < 0 || w.EndMs <= w.StartMs)
            {
                criticalErrors.Add($"Invalid word timestamp range [{w.StartMs}, {w.EndMs}) at index {i} ('{w.Text}').");
                break;
            }
            if (durationMs.HasValue && w.EndMs > durationMs.Value + 50)
            {
                criticalErrors.Add($"Out-of-range word timestamp end {w.EndMs}ms exceeds fixture duration {durationMs.Value}ms at index {i}.");
                break;
            }
            if (previousStart >= 0 && w.StartMs < previousStart)
            {
                criticalErrors.Add($"Non-monotonic word timestamp at index {i}: {w.StartMs}ms < previous start {previousStart}ms.");
                break;
            }
            previousStart = w.StartMs;
        }
    }

    private static List<(QualityWordTiming Ref, QualityWordTiming Hyp)> AlignWordsLcs(
        IReadOnlyList<QualityWordTiming> reference,
        IReadOnlyList<QualityWordTiming> hypothesis)
    {
        int n = reference.Count;
        int m = hypothesis.Count;
        string[] refNorm = reference.Select(static w => QualityTextNormalizer.Normalize(w.Text)).ToArray();
        string[] hypNorm = hypothesis.Select(static w => QualityTextNormalizer.Normalize(w.Text)).ToArray();

        int[,] dp = new int[n + 1, m + 1];
        for (int i = n - 1; i >= 0; i--)
        {
            for (int j = m - 1; j >= 0; j--)
            {
                if (!string.IsNullOrEmpty(refNorm[i]) && string.Equals(refNorm[i], hypNorm[j], StringComparison.Ordinal))
                {
                    dp[i, j] = dp[i + 1, j + 1] + 1;
                }
                else
                {
                    dp[i, j] = Math.Max(dp[i + 1, j], dp[i, j + 1]);
                }
            }
        }

        var matched = new List<(QualityWordTiming, QualityWordTiming)>();
        int r = 0;
        int c = 0;
        while (r < n && c < m)
        {
            if (!string.IsNullOrEmpty(refNorm[r]) && string.Equals(refNorm[r], hypNorm[c], StringComparison.Ordinal))
            {
                matched.Add((reference[r], hypothesis[c]));
                r++;
                c++;
            }
            else if (dp[r + 1, c] >= dp[r, c + 1])
            {
                r++;
            }
            else
            {
                c++;
            }
        }
        return matched;
    }

    private static List<(double Start, double End)>? BuildScoredMask(QualityAnnotationReference annotation)
    {
        IReadOnlyList<QualityTimeRegion> scoredRegions = annotation.ScoredRegions ?? [];
        IReadOnlyList<QualityExcludedRegion> excludedRegions = annotation.ExcludedRegions ?? [];
        bool hasScored = scoredRegions.Count > 0;
        bool hasExcluded = excludedRegions.Count > 0;
        if (!hasScored && !hasExcluded)
        {
            return null;
        }

        List<(double Start, double End)> baseMask = hasScored
            ? MergeIntervals(scoredRegions.Select(static r => (r.StartMs / 1000.0, r.EndMs / 1000.0)))
            : [(0.0, annotation.DurationMs!.Value / 1000.0)];

        if (!hasExcluded)
        {
            return baseMask;
        }

        List<(double Start, double End)> excluded = MergeIntervals(
            excludedRegions.Select(static r => (r.StartMs / 1000.0, r.EndMs / 1000.0)));
        return SubtractIntervals(baseMask, excluded);
    }

    private static List<(double Start, double End)> MergeIntervals(IEnumerable<(double Start, double End)> intervals)
    {
        var sorted = intervals
            .Where(static x => x.End > x.Start + 1e-9)
            .OrderBy(static x => x.Start)
            .ThenBy(static x => x.End)
            .ToList();
        var merged = new List<(double Start, double End)>(sorted.Count);
        foreach ((double start, double end) in sorted)
        {
            if (merged.Count == 0 || start > merged[^1].End + 1e-9)
            {
                merged.Add((start, end));
            }
            else
            {
                merged[^1] = (merged[^1].Start, Math.Max(merged[^1].End, end));
            }
        }
        return merged;
    }

    private static List<(double Start, double End)> IntersectIntervalLists(
        IReadOnlyList<(double Start, double End)> first,
        IReadOnlyList<(double Start, double End)> second)
    {
        var result = new List<(double Start, double End)>();
        int i = 0;
        int j = 0;
        while (i < first.Count && j < second.Count)
        {
            double start = Math.Max(first[i].Start, second[j].Start);
            double end = Math.Min(first[i].End, second[j].End);
            if (end > start + 1e-9)
            {
                result.Add((start, end));
            }
            if (first[i].End < second[j].End)
            {
                i++;
            }
            else
            {
                j++;
            }
        }
        return result;
    }

    private static List<(double Start, double End)> SubtractIntervals(
        IReadOnlyList<(double Start, double End)> source,
        IReadOnlyList<(double Start, double End)> exclusions)
    {
        var result = new List<(double Start, double End)>();
        foreach ((double s, double e) in source)
        {
            double cur = s;
            foreach ((double xs, double xe) in exclusions)
            {
                if (xe <= cur + 1e-9)
                {
                    continue;
                }
                if (xs >= e - 1e-9)
                {
                    break;
                }
                if (xs > cur + 1e-9)
                {
                    result.Add((cur, xs));
                }
                cur = Math.Max(cur, xe);
            }
            if (e > cur + 1e-9)
            {
                result.Add((cur, e));
            }
        }
        return result;
    }

    private static IReadOnlyList<DiarizationTurn> ClipTurnsToMask(
        IReadOnlyList<DiarizationTurn> turns,
        IReadOnlyList<(double Start, double End)> mask)
    {
        var clipped = new List<DiarizationTurn>();
        foreach (DiarizationTurn turn in turns)
        {
            foreach ((double s, double e) in IntersectIntervalLists([(turn.StartSeconds, turn.EndSeconds)], mask))
            {
                clipped.Add(new DiarizationTurn(turn.SpeakerId, s, e));
            }
        }
        return clipped;
    }

    private static IReadOnlyList<DiarizationTurn> SubtractMaskFromTurns(
        IReadOnlyList<DiarizationTurn> turns,
        IReadOnlyList<(double Start, double End)> exclusions)
    {
        var result = new List<DiarizationTurn>();
        foreach (DiarizationTurn turn in turns)
        {
            foreach ((double s, double e) in SubtractIntervals([(turn.StartSeconds, turn.EndSeconds)], exclusions))
            {
                result.Add(new DiarizationTurn(turn.SpeakerId, s, e));
            }
        }
        return result;
    }

    private static List<(double Start, double End)> FindOverlapIntervals(IReadOnlyList<DiarizationTurn> turns)
    {
        var pts = new SortedSet<double>();
        foreach (DiarizationTurn t in turns)
        {
            pts.Add(t.StartSeconds);
            pts.Add(t.EndSeconds);
        }
        double[] arr = pts.ToArray();
        var overlaps = new List<(double Start, double End)>();
        for (int i = 0; i < arr.Length - 1; i++)
        {
            double a = arr[i];
            double b = arr[i + 1];
            if (b - a <= 1e-9)
            {
                continue;
            }
            int distinctSpeakers = turns
                .Where(t => t.StartSeconds <= a + 1e-9 && t.EndSeconds >= b - 1e-9)
                .Select(static t => t.SpeakerId.Trim())
                .Distinct(StringComparer.Ordinal)
                .Count();
            if (distinctSpeakers >= 2)
            {
                overlaps.Add((a, b));
            }
        }
        return MergeIntervals(overlaps);
    }

    private static (double? OnsetMedianMs, double? OffsetMedianMs) ComputeVadBoundaryErrorsMs(
        IReadOnlyList<(double Start, double End)> refs,
        IReadOnlyList<(double Start, double End)> hyps)
    {
        if (refs.Count == 0 || hyps.Count == 0)
        {
            return (null, null);
        }

        var onsetErrors = new List<double>();
        var offsetErrors = new List<double>();
        foreach ((double rs, double re) in refs)
        {
            (double hs, double he)? best = null;
            double bestOverlap = 0.0;
            foreach ((double s, double e) in hyps)
            {
                double ov = Math.Min(re, e) - Math.Max(rs, s);
                if (ov > bestOverlap)
                {
                    bestOverlap = ov;
                    best = (s, e);
                }
            }
            if (best is not null)
            {
                onsetErrors.Add(Math.Abs(best.Value.hs - rs) * 1000.0);
                offsetErrors.Add(Math.Abs(best.Value.he - re) * 1000.0);
            }
        }

        return (
            onsetErrors.Count > 0 ? Math.Round(Median(onsetErrors), 3) : null,
            offsetErrors.Count > 0 ? Math.Round(Median(offsetErrors), 3) : null);
    }

    private static double TotalDuration(IReadOnlyList<(double Start, double End)> intervals) =>
        intervals.Sum(static x => Math.Max(0.0, x.End - x.Start));

    private static double Median(IReadOnlyList<double> values)
    {
        double[] sorted = values.OrderBy(static v => v).ToArray();
        int mid = sorted.Length / 2;
        return sorted.Length % 2 == 1
            ? sorted[mid]
            : (sorted[mid - 1] + sorted[mid]) / 2.0;
    }

    private static double Percentile(IReadOnlyList<double> values, double p)
    {
        double[] sorted = values.OrderBy(static v => v).ToArray();
        double index = p * (sorted.Length - 1);
        int lo = (int)Math.Floor(index);
        int hi = (int)Math.Ceiling(index);
        if (lo == hi)
        {
            return sorted[lo];
        }
        return sorted[lo] + ((sorted[hi] - sorted[lo]) * (index - lo));
    }
}
