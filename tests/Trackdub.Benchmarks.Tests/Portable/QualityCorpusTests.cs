using System.Text.Json;
using Trackdub.Benchmarks.Metrics;
using Trackdub.Benchmarks.Portable;
using Trackdub.Benchmarks.Portable.Quality;
using Trackdub.Domain;
using Trackdub.Inference.Runtime.ModelManifest;
using Xunit;

namespace Trackdub.Benchmarks.Tests.Portable;

public sealed class QualityCorpusTests
{
    private const string FakeShaA = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
    private const string FakeShaB = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";
    private const string FakeShaC = "cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc";
    private const string FakeShaD = "dddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddd";

    private static QualityRubric CreateCalibratedRubric() => QualityRubric.CreateDefaultPilot() with
    {
        CalibratedOnDev = true,
    };

    private static (QualityEvalSetManifest EvalSet, string EvalSha, QualityEvalSetEntry Entry, QualityRubric Rubric, string RubricSha) CreateFixtureHarness(
        string fixtureId = "fx-001",
        string sourceGroupId = "grp-001",
        string annotationStatus = QualityAnnotationStatuses.Gold,
        bool isProvisionalPilot = false,
        bool calibratedOnDev = true)
    {
        var entry = new QualityEvalSetEntry
        {
            FixtureId = fixtureId,
            SourceGroupId = sourceGroupId,
            OriginalSha256 = FakeShaA,
            StageInputSha256 = FakeShaB,
            DurationMs = 10_000,
            Language = "en",
            Split = QualityCorpusSplits.Dev,
            ApplicableStages = ["asr", "vad", "diarization", "forced-alignment", "translation"],
            AnnotationRevision = "rev1",
            AnnotationSha256 = FakeShaC,
            AnnotationStatus = annotationStatus,
        };
        var evalSet = new QualityEvalSetManifest
        {
            EvalSetId = "quality-v1-test",
            SourceManifestSha256 = FakeShaD,
            CreatedAtUtc = DateTimeOffset.UtcNow,
            IsProvisionalPilot = isProvisionalPilot,
            Entries = [entry],
        };
        QualityRubric rubric = QualityRubric.CreateDefaultPilot() with { CalibratedOnDev = calibratedOnDev };
        return (
            evalSet,
            QualityCorpusValidator.ComputeCanonicalJsonSha256(evalSet),
            entry,
            rubric,
            QualityCorpusValidator.ComputeCanonicalJsonSha256(rubric));
    }

    [Theory]
    [InlineData(FakeShaA, FakeShaC)]
    [InlineData(FakeShaC, FakeShaB)]
    [InlineData(FakeShaB, FakeShaC)]
    [InlineData(FakeShaC, FakeShaA)]
    public void ValidateEvalSet_RejectsSharedMediaAcrossGroupsOnlyWhenSplitDiffers(string original, string input)
    {
        var fixture = CreateFixtureHarness();
        var other = fixture.Entry with
        {
            FixtureId = "fx-002",
            SourceGroupId = "grp-002",
            OriginalSha256 = original.ToUpperInvariant(),
            StageInputSha256 = input.ToUpperInvariant(),
        };
        var sameSplit = fixture.EvalSet with { Entries = [fixture.Entry, other] };
        Assert.True(QualityCorpusValidator.ValidateEvalSet(sameSplit).IsValid);

        var mixed = sameSplit with { Entries = [fixture.Entry, other with { Split = QualityCorpusSplits.Holdout }] };
        var result = QualityCorpusValidator.ValidateEvalSet(mixed);
        Assert.False(result.IsValid);
        Assert.Contains(result.Errors, e => e.Contains("media SHA-256", StringComparison.Ordinal));
    }

    [Fact]
    public void ValidateEvalSet_RejectsSourceGroupSplitLeakage()
    {
        var evalSet = new QualityEvalSetManifest
        {
            EvalSetId = "leakage-test",
            SourceManifestSha256 = FakeShaD,
            CreatedAtUtc = DateTimeOffset.UtcNow,
            Entries =
            [
                new QualityEvalSetEntry
                {
                    FixtureId = "cosmonaut-full",
                    SourceGroupId = "grp-cosmonaut",
                    OriginalSha256 = FakeShaA,
                    StageInputSha256 = FakeShaB,
                    Split = QualityCorpusSplits.Dev,
                    AnnotationRevision = "rev1",
                    AnnotationSha256 = FakeShaC,
                    AnnotationStatus = QualityAnnotationStatuses.Gold,
                },
                new QualityEvalSetEntry
                {
                    FixtureId = "cosmonaut-excerpt",
                    SourceGroupId = "grp-cosmonaut",
                    OriginalSha256 = FakeShaD,
                    StageInputSha256 = FakeShaB,
                    Split = QualityCorpusSplits.Holdout,
                    AnnotationRevision = "rev1",
                    AnnotationSha256 = FakeShaC,
                    AnnotationStatus = QualityAnnotationStatuses.Gold,
                },
            ],
        };

        QualityValidationResult result = QualityCorpusValidator.ValidateEvalSet(evalSet);
        Assert.False(result.IsValid);
        Assert.Contains(result.Errors, e => e.Contains("Split leakage", StringComparison.OrdinalIgnoreCase));
    }

    [Fact]
    public void ScoreReport_CarriesProviderAccelerationAndVerificationEvidence()
    {
        (QualityEvalSetManifest evalSet, string evalSha, QualityEvalSetEntry entry, QualityRubric rubric, string rubricSha) = CreateFixtureHarness();
        var annotation = new QualityAnnotationReference
        {
            FixtureId = entry.FixtureId,
            SourceGroupId = entry.SourceGroupId,
            OriginalSha256 = entry.OriginalSha256,
            StageInputSha256 = entry.StageInputSha256,
            AnnotationRevision = entry.AnnotationRevision,
            AnnotationStatus = QualityAnnotationStatuses.Gold,
            DurationMs = 10_000,
            ReferenceTranscript = "The train leaves at noon.",
        };

        QualityScoreReport report = QualityStageScorer.Score(
            "asr",
            evalSet,
            evalSha,
            entry,
            rubric,
            rubricSha,
            annotation,
            FakeShaC,
            new QualityCandidateOutput
            {
                Transcript = "the train leaves at noon",
                ModelId = "whisper-medium",
                ModelRevision = "r1",
                RequestedProvider = "automatic",
                PlannedAcceleration = "cpu",
                ActualProvider = "cpu",
                ExecutionVerificationLevel = RuntimeExecutionVerificationLevels.CompilePlanOnly,
            });

        Assert.Equal("automatic", report.RequestedProvider);
        Assert.Equal("cpu", report.PlannedAcceleration);
        Assert.Equal("cpu", report.ActualProvider);
        Assert.Equal(RuntimeExecutionVerificationLevels.CompilePlanOnly, report.ExecutionVerificationLevel);

        string json = JsonSerializer.Serialize(report, QualityCorpusJson.Options);
        Assert.Contains("\"plannedAcceleration\": \"cpu\"", json, StringComparison.Ordinal);
        Assert.Contains("\"executionVerificationLevel\": \"CompilePlanOnly\"", json, StringComparison.Ordinal);
    }

    [Fact]
    public void ScoreAsr_ExactMatchAndSubstitutionsDeletionsInsertions()
    {
        (QualityEvalSetManifest evalSet, string evalSha, QualityEvalSetEntry entry, QualityRubric rubric, string rubricSha) = CreateFixtureHarness();
        var annotation = new QualityAnnotationReference
        {
            FixtureId = entry.FixtureId,
            SourceGroupId = entry.SourceGroupId,
            OriginalSha256 = entry.OriginalSha256,
            StageInputSha256 = entry.StageInputSha256,
            AnnotationRevision = entry.AnnotationRevision,
            AnnotationStatus = QualityAnnotationStatuses.Gold,
            DurationMs = 10_000,
            ReferenceTranscript = "The train leaves at noon.",
        };

        // Exact match -> WER 0, CER 0, Pass
        QualityScoreReport exact = QualityStageScorer.Score(
            "asr", evalSet, evalSha, entry, rubric, rubricSha, annotation, FakeShaC,
            new QualityCandidateOutput { Transcript = "the train leaves at noon", ModelId = "whisper-medium", ModelRevision = "r1" });

        Assert.Equal(QualityGateStatuses.Pass, exact.QualityStatus);
        Assert.Equal(0.0, exact.Metrics.WordErrorRate);
        Assert.Equal(0.0, exact.Metrics.CharacterErrorRate);
        Assert.Equal(5, exact.Metrics.ReferenceWordCount);
        Assert.Equal(0, exact.Metrics.WordSubstitutions);
        Assert.Equal(0, exact.Metrics.WordDeletions);
        Assert.Equal(0, exact.Metrics.WordInsertions);

        // Negative control: intentionally wrong transcript -> Fail
        QualityScoreReport wrong = QualityStageScorer.Score(
            "asr", evalSet, evalSha, entry, rubric, rubricSha, annotation, FakeShaC,
            new QualityCandidateOutput { Transcript = "a bus arrives after midnight tomorrow", ModelId = "whisper-medium", ModelRevision = "r1" });

        Assert.Equal(QualityGateStatuses.Fail, wrong.QualityStatus);
        Assert.True(wrong.Metrics.WordErrorRate > 0.80);
        Assert.Equal(5, wrong.Metrics.ReferenceWordCount);
    }

    [Fact]
    public void ScoreAsr_SilenceReference_ReportsNullWerAndHallucinationCount()
    {
        (QualityEvalSetManifest evalSet, string evalSha, QualityEvalSetEntry entry, QualityRubric rubric, string rubricSha) = CreateFixtureHarness();
        var annotation = new QualityAnnotationReference
        {
            FixtureId = entry.FixtureId,
            SourceGroupId = entry.SourceGroupId,
            OriginalSha256 = entry.OriginalSha256,
            StageInputSha256 = entry.StageInputSha256,
            AnnotationRevision = entry.AnnotationRevision,
            AnnotationStatus = QualityAnnotationStatuses.Gold,
            DurationMs = 5_000,
            ReferenceTranscript = "",
        };

        // Negative control: silence hallucination -> WER is null (NOT synthetic 0), CriticalErrors populated, Fail
        QualityScoreReport hallucinated = QualityStageScorer.Score(
            "asr", evalSet, evalSha, entry, rubric, rubricSha, annotation, FakeShaC,
            new QualityCandidateOutput { Transcript = "thank you for watching", ModelId = "whisper-tiny", ModelRevision = "r1" });

        Assert.Null(hallucinated.Metrics.WordErrorRate);
        Assert.Equal(0, hallucinated.Metrics.ReferenceWordCount);
        Assert.Equal(4, hallucinated.Metrics.SilenceHallucinationWordCount);
        Assert.Equal(QualityGateStatuses.Fail, hallucinated.QualityStatus);
        Assert.Contains(hallucinated.CriticalErrors, e => e.Contains("Silence hallucination", StringComparison.OrdinalIgnoreCase));

        // Clean silence -> WER null, 0 hallucinations, Pass
        QualityScoreReport cleanSilence = QualityStageScorer.Score(
            "asr", evalSet, evalSha, entry, rubric, rubricSha, annotation, FakeShaC,
            new QualityCandidateOutput { Transcript = "   ", ModelId = "whisper-tiny", ModelRevision = "r1" });

        Assert.Null(cleanSilence.Metrics.WordErrorRate);
        Assert.Equal(0, cleanSilence.Metrics.SilenceHallucinationWordCount);
        Assert.Equal(QualityGateStatuses.Pass, cleanSilence.QualityStatus);
    }

    [Fact]
    public void Score_DraftAnnotation_CannotBeScoredAsGold()
    {
        (QualityEvalSetManifest evalSet, string evalSha, QualityEvalSetEntry entry, QualityRubric rubric, string rubricSha) =
            CreateFixtureHarness(annotationStatus: QualityAnnotationStatuses.Draft);
        var draftAnnotation = new QualityAnnotationReference
        {
            FixtureId = entry.FixtureId,
            SourceGroupId = entry.SourceGroupId,
            OriginalSha256 = entry.OriginalSha256,
            StageInputSha256 = entry.StageInputSha256,
            AnnotationRevision = entry.AnnotationRevision,
            AnnotationStatus = QualityAnnotationStatuses.Draft,
            ReferenceTranscript = "The train leaves at noon.",
        };

        QualityScoreReport report = QualityStageScorer.Score(
            "asr", evalSet, evalSha, entry, rubric, rubricSha, draftAnnotation, FakeShaC,
            new QualityCandidateOutput { Transcript = "The train leaves at noon." });

        Assert.Equal(QualityGateStatuses.Unscored, report.QualityStatus);
        Assert.Null(report.Metrics.WordErrorRate);
        Assert.Contains(report.MissingReasons, r => r.Contains("gold", StringComparison.OrdinalIgnoreCase));
    }

    [Fact]
    public void Score_MismatchedHashes_ReturnsUnscoredWithReason()
    {
        (QualityEvalSetManifest evalSet, string evalSha, QualityEvalSetEntry entry, QualityRubric rubric, string rubricSha) = CreateFixtureHarness();
        var annotation = new QualityAnnotationReference
        {
            FixtureId = entry.FixtureId,
            SourceGroupId = entry.SourceGroupId,
            OriginalSha256 = entry.OriginalSha256,
            StageInputSha256 = entry.StageInputSha256,
            AnnotationRevision = entry.AnnotationRevision,
            AnnotationStatus = QualityAnnotationStatuses.Gold,
            ReferenceTranscript = "hello world",
        };

        // Mismatched annotation SHA-256
        QualityScoreReport badAnnotSha = QualityStageScorer.Score(
            "asr", evalSet, evalSha, entry, rubric, rubricSha, annotation, FakeShaD,
            new QualityCandidateOutput { Transcript = "hello world" });

        Assert.Equal(QualityGateStatuses.Unscored, badAnnotSha.QualityStatus);
        Assert.Contains(badAnnotSha.MissingReasons, r => r.Contains("SHA-256 mismatch", StringComparison.OrdinalIgnoreCase));

        // Mismatched baseline rubric SHA-256
        var staleBaseline = new QualityBaselineManifest
        {
            BaselineId = "base-1",
            Stage = "asr",
            ModelId = "whisper-medium",
            ModelRevision = "r1",
            Variant = "fp32",
            Provider = "cpu",
            EvalSetSha256 = evalSha,
            RubricSha256 = FakeShaD, // wrong rubric hash
            NormalizerVersion = rubric.NormalizerVersion,
            Evaluator = new QualityEvaluatorIdentity { Id = "trackdub-quality-asr", Version = "1.0.0", ConfigSha256 = FakeShaA },
            CreatedAtUtc = DateTimeOffset.UtcNow,
            Fixtures = [],
        };

        QualityScoreReport badBaseline = QualityStageScorer.Score(
            "asr", evalSet, evalSha, entry, rubric, rubricSha, annotation, FakeShaC,
            new QualityCandidateOutput { Transcript = "hello world" },
            staleBaseline);

        Assert.Equal(QualityGateStatuses.Unscored, badBaseline.QualityStatus);
        Assert.Contains(badBaseline.MissingReasons, r => r.Contains("rubricSha256", StringComparison.OrdinalIgnoreCase));
    }

    [Fact]
    public void ScoreDiarization_CollarOverlapAndSpeakerSwapNegativeControl()
    {
        (QualityEvalSetManifest evalSet, string evalSha, QualityEvalSetEntry entry, QualityRubric rubric, string rubricSha) = CreateFixtureHarness();
        var annotation = new QualityAnnotationReference
        {
            FixtureId = entry.FixtureId,
            SourceGroupId = entry.SourceGroupId,
            OriginalSha256 = entry.OriginalSha256,
            StageInputSha256 = entry.StageInputSha256,
            AnnotationRevision = entry.AnnotationRevision,
            AnnotationStatus = QualityAnnotationStatuses.Gold,
            DurationMs = 10_000,
            SpeakerTurns =
            [
                new DiarizationTurn("SPK_01", 0.0, 4.0),
                new DiarizationTurn("SPK_02", 3.0, 8.0), // 1.0s overlap in [3.0, 4.0]
            ],
        };

        // Exact match with small 100ms boundary shift -> 250ms collar absorbs boundary error, zero-collar catches it
        QualityScoreReport shifted = QualityStageScorer.Score(
            "diarization", evalSet, evalSha, entry, rubric, rubricSha, annotation, FakeShaC,
            new QualityCandidateOutput
            {
                SpeakerTurns =
                [
                    new DiarizationTurn("A", 0.0, 4.1),
                    new DiarizationTurn("B", 3.1, 8.0),
                ],
            });

        Assert.Equal(0.0, shifted.Metrics.DiarizationErrorRate);
        Assert.True(shifted.Metrics.DiarizationErrorRateZeroCollar > 0.0);
        Assert.NotNull(shifted.Metrics.DiarizationErrorRateOverlapOnly);

        // Negative control: single speaker collapsing both speakers -> high speaker confusion + missed overlap
        QualityScoreReport collapsed = QualityStageScorer.Score(
            "diarization", evalSet, evalSha, entry, rubric, rubricSha, annotation, FakeShaC,
            new QualityCandidateOutput
            {
                SpeakerTurns =
                [
                    new DiarizationTurn("A", 0.0, 8.0),
                ],
            });

        Assert.True(collapsed.Metrics.DiarizationErrorRate > 0.30);
        Assert.Equal(2, collapsed.Metrics.ReferenceSpeakerCount);
        Assert.Equal(1, collapsed.Metrics.HypothesisSpeakerCount);

        // DiarizationIncludeOverlap = false excludes overlapping reference intervals from primary DER
        QualityRubric noOverlapRubric = rubric with { DiarizationIncludeOverlap = false };
        string noOverlapSha = QualityCorpusValidator.ComputeCanonicalJsonSha256(noOverlapRubric);
        QualityScoreReport noOverlap = QualityStageScorer.Score(
            "diarization", evalSet, evalSha, entry, noOverlapRubric, noOverlapSha, annotation, FakeShaC,
            new QualityCandidateOutput
            {
                SpeakerTurns =
                [
                    new DiarizationTurn("A", 0.0, 8.0),
                ],
            });
        Assert.NotEqual(collapsed.Metrics.DiarizationErrorRate, noOverlap.Metrics.DiarizationErrorRate);
        Assert.NotNull(noOverlap.Metrics.DiarizationErrorRateOverlapOnly);
    }

    [Fact]
    public void ScoreForcedAlignment_PartialCoverageAndShiftedTimingNegativeControl()
    {
        (QualityEvalSetManifest evalSet, string evalSha, QualityEvalSetEntry entry, QualityRubric rubric, string rubricSha) = CreateFixtureHarness();
        var annotation = new QualityAnnotationReference
        {
            FixtureId = entry.FixtureId,
            SourceGroupId = entry.SourceGroupId,
            OriginalSha256 = entry.OriginalSha256,
            StageInputSha256 = entry.StageInputSha256,
            AnnotationRevision = entry.AnnotationRevision,
            AnnotationStatus = QualityAnnotationStatuses.Gold,
            DurationMs = 5_000,
            Words =
            [
                new QualityWordTiming("the", 500, 700),
                new QualityWordTiming("train", 800, 1200),
                new QualityWordTiming("leaves", 1300, 1700),
                new QualityWordTiming("noon", 1800, 2200),
            ],
        };

        // Partial coverage (skips 2 of 4 words) -> coverage 0.5 < minCoverage 0.9 -> Fail even if matched words have 0ms error
        QualityScoreReport partial = QualityStageScorer.Score(
            "forced-alignment", evalSet, evalSha, entry, rubric, rubricSha, annotation, FakeShaC,
            new QualityCandidateOutput
            {
                Words =
                [
                    new QualityWordTiming("the", 500, 700),
                    new QualityWordTiming("noon", 1800, 2200),
                ],
            });

        Assert.Equal(0.5, partial.Metrics.TimestampCoverage);
        Assert.Equal(0.0, partial.Metrics.TimestampMedianErrorMs);
        Assert.Equal(QualityGateStatuses.Fail, partial.QualityStatus);

        // Negative control: shifted timing by +150ms -> boundary tolerance pass rate 0, median error 150ms
        QualityScoreReport shifted = QualityStageScorer.Score(
            "forced-alignment", evalSet, evalSha, entry, rubric, rubricSha, annotation, FakeShaC,
            new QualityCandidateOutput
            {
                Words =
                [
                    new QualityWordTiming("the", 650, 850),
                    new QualityWordTiming("train", 950, 1350),
                    new QualityWordTiming("leaves", 1450, 1850),
                    new QualityWordTiming("noon", 1950, 2350),
                ],
            });

        Assert.Equal(1.0, shifted.Metrics.TimestampCoverage);
        Assert.Equal(150.0, shifted.Metrics.TimestampMedianErrorMs);
        Assert.Equal(0.0, shifted.Metrics.BoundaryTolerancePassRate);

        // Negative control: non-monotonic timestamps -> CriticalError + Fail
        QualityScoreReport nonMono = QualityStageScorer.Score(
            "forced-alignment", evalSet, evalSha, entry, rubric, rubricSha, annotation, FakeShaC,
            new QualityCandidateOutput
            {
                Words =
                [
                    new QualityWordTiming("the", 500, 700),
                    new QualityWordTiming("train", 400, 1200),
                    new QualityWordTiming("leaves", 1300, 1700),
                    new QualityWordTiming("noon", 1800, 2200),
                ],
            });

        Assert.Equal(QualityGateStatuses.Fail, nonMono.QualityStatus);
        Assert.Contains(nonMono.CriticalErrors, e => e.Contains("Non-monotonic", StringComparison.OrdinalIgnoreCase));
    }

    [Fact]
    public void ScoreVad_AndTranslation_AndUnsupportedStage()
    {
        (QualityEvalSetManifest evalSet, string evalSha, QualityEvalSetEntry entry, QualityRubric rubric, string rubricSha) = CreateFixtureHarness();
        var annotation = new QualityAnnotationReference
        {
            FixtureId = entry.FixtureId,
            SourceGroupId = entry.SourceGroupId,
            OriginalSha256 = entry.OriginalSha256,
            StageInputSha256 = entry.StageInputSha256,
            AnnotationRevision = entry.AnnotationRevision,
            AnnotationStatus = QualityAnnotationStatuses.Gold,
            DurationMs = 10_000,
            VadRegions = [new QualityTimeRegion(1000, 4000), new QualityTimeRegion(6000, 8000)],
            ReferenceTranslations = new Dictionary<string, string> { ["es"] = "El tren sale al mediodía." },
            TranslationReviews =
            [
                new QualityTranslationReview
                {
                    ReviewerId = "reviewer-a",
                    ReviewedAtUtc = DateTimeOffset.UtcNow,
                    TargetLanguage = "es",
                    IsBilingual = true,
                    ReviewStatus = QualityAnnotationStatuses.Gold,
                },
                new QualityTranslationReview
                {
                    ReviewerId = "reviewer-b",
                    ReviewedAtUtc = DateTimeOffset.UtcNow,
                    TargetLanguage = "es",
                    IsBilingual = true,
                    ReviewStatus = QualityAnnotationStatuses.Gold,
                },
            ],
        };

        QualityScoreReport vadExact = QualityStageScorer.Score(
            "vad", evalSet, evalSha, entry, rubric, rubricSha, annotation, FakeShaC,
            new QualityCandidateOutput
            {
                VadRegions = [new QualityTimeRegion(1000, 4000), new QualityTimeRegion(6000, 8000)],
            });

        // Without a baseline, relative-only gates report Provisional (never silently Pass).
        Assert.Equal(QualityGateStatuses.Provisional, vadExact.QualityStatus);
        Assert.Equal(1.0, vadExact.Metrics.VadF1);
        Assert.Equal(0.0, vadExact.Metrics.VadFalseAlarmSeconds);
        Assert.Equal(0.0, vadExact.Metrics.VadMissSeconds);

        var vadBaseline = new QualityBaselineManifest
        {
            BaselineId = "vad-base",
            Stage = "vad",
            ModelId = "silero-vad",
            ModelRevision = "r1",
            Variant = "default",
            Provider = "cpu",
            EvalSetSha256 = evalSha,
            RubricSha256 = rubricSha,
            NormalizerVersion = rubric.NormalizerVersion,
            Evaluator = vadExact.Evaluator,
            CreatedAtUtc = DateTimeOffset.UtcNow,
            Fixtures =
            [
                new QualityBaselineFixtureMetrics
                {
                    FixtureId = entry.FixtureId,
                    StageInputSha256 = entry.StageInputSha256,
                    AnnotationSha256 = FakeShaC,
                    Metrics = new QualityStageMetrics { VadF1 = 0.98 },
                },
            ],
        };
        QualityScoreReport vadWithBaseline = QualityStageScorer.Score(
            "vad", evalSet, evalSha, entry, rubric, rubricSha, annotation, FakeShaC,
            new QualityCandidateOutput
            {
                VadRegions = [new QualityTimeRegion(1000, 4000), new QualityTimeRegion(6000, 8000)],
            },
            vadBaseline);
        Assert.Equal(QualityGateStatuses.Pass, vadWithBaseline.QualityStatus);

        QualityScoreReport trExact = QualityStageScorer.Score(
            "translation", evalSet, evalSha, entry, rubric, rubricSha, annotation, FakeShaC,
            new QualityCandidateOutput { TargetLanguage = "es", Translation = "El tren sale al mediodía." });

        Assert.Equal(QualityGateStatuses.Provisional, trExact.QualityStatus);
        Assert.Equal(100.0, trExact.Metrics.ChrF);
        Assert.Null(trExact.Metrics.Comet);

        // Missing scorer implementation for an applicable stage remains Unscored (not NotApplicable)
        QualityEvalSetEntry lipEntry = entry with { ApplicableStages = ["asr", "lip-synthesis"] };
        QualityScoreReport unimplemented = QualityStageScorer.Score(
            "lip-synthesis", evalSet, evalSha, lipEntry, rubric, rubricSha, annotation, FakeShaC,
            new QualityCandidateOutput());

        Assert.Equal(QualityGateStatuses.Unscored, unimplemented.QualityStatus);
        Assert.Contains(unimplemented.MissingReasons, r => r.Contains("no validated local objective scorer", StringComparison.OrdinalIgnoreCase));

        // Genuinely inapplicable stage (not in entry.ApplicableStages) returns NotApplicable
        QualityScoreReport inapplicable = QualityStageScorer.Score(
            "lip-synthesis", evalSet, evalSha, entry, rubric, rubricSha, annotation, FakeShaC,
            new QualityCandidateOutput());

        Assert.Equal(QualityGateStatuses.NotApplicable, inapplicable.QualityStatus);
    }

    [Fact]
    public void Aggregate_DoesNotDoubleCountSameSourceGroup()
    {
        (QualityEvalSetManifest evalSet, string evalSha, QualityEvalSetEntry entry1, QualityRubric rubric, string rubricSha) =
            CreateFixtureHarness("cosmonaut-full", "grp-cosmonaut");
        var entry2 = entry1 with { FixtureId = "cosmonaut-excerpt" };
        var entry3 = entry1 with { FixtureId = "independent-clip", SourceGroupId = "grp-other" };

        QualityScoreReport MakeReport(QualityEvalSetEntry e, int errors, int words) => new()
        {
            EvalSetSha256 = evalSha,
            RubricSha256 = rubricSha,
            FixtureId = e.FixtureId,
            SourceGroupId = e.SourceGroupId,
            OriginalSha256 = e.OriginalSha256,
            StageInputSha256 = e.StageInputSha256,
            AnnotationRevision = "rev1",
            AnnotationSha256 = FakeShaC,
            AnnotationStatus = QualityAnnotationStatuses.Gold,
            Stage = "asr",
            ModelId = "whisper-medium",
            ModelRevision = "r1",
            RequestedProvider = "cpu",
            NormalizerVersion = QualityTextNormalizer.Version,
            Evaluator = new QualityEvaluatorIdentity { Id = "trackdub-quality-asr", Version = "1.0.0", ConfigSha256 = FakeShaA },
            Metrics = new QualityStageMetrics
            {
                WordErrorRate = errors / (double)words,
                WordSubstitutions = errors,
                WordDeletions = 0,
                WordInsertions = 0,
                ReferenceWordCount = words,
            },
            QualityStatus = QualityGateStatuses.Pass,
        };

        QualityAggregateSummary summary = QualityStageScorer.Aggregate(
            "asr",
            [
                MakeReport(entry1, 2, 10), // grp-cosmonaut: 0.20
                MakeReport(entry2, 2, 10), // grp-cosmonaut: 0.20 (group avg = 0.20)
                MakeReport(entry3, 0, 10), // grp-other:     0.00 (group avg = 0.00)
            ]);

        Assert.Equal(2, summary.IndependentSourceGroupCount);
        Assert.Equal(0.10, summary.MacroSourceGroupWordErrorRate); // (0.20 + 0.00) / 2, NOT (0.20+0.20+0.00)/3!
        Assert.NotNull(summary.StatisticalPowerNote);
    }

    [Fact]
    public void CatalogMatrixGenerator_KeepsQualityStatusSeparateAndBlocksNonGoldQualification()
    {
        Assert.True(BundledModelManifestRegistry.TryLoadDefault(out BundledModelManifestRegistry? registry, out _));
        Assert.NotNull(registry);
        BundledModelManifestEntry asrEntry = registry!.Entries.First(e => e.Task == "asr");

        PortableBenchmarkReport BuildFullCpuReport(string? annotationStatus, string? qualityStatus, double? wer, IReadOnlyList<string>? criticalErrors = null) => new()
        {
            ReportId = Guid.NewGuid(),
            TimestampUtc = DateTimeOffset.UtcNow,
            Mode = "full",
            Outcome = PortableBenchmarkOutcomes.Pass,
            ModelIdentity = new PortableModelIdentity
            {
                Stage = "asr",
                Family = asrEntry.EngineFamily,
                ModelId = asrEntry.ModelId,
                ModelAlias = asrEntry.Aliases.FirstOrDefault() ?? asrEntry.ModelId,
                Revision = asrEntry.Revision,
                Variant = "default",
                Format = "onnx",
                ProvenanceUrl = "https://example.invalid",
                License = asrEntry.License,
                CommercialAllowed = asrEntry.CommercialAllowed,
                RedistributionAllowed = asrEntry.RedistributionAllowed,
            },
            HardwareRuntime = new PortableHardwareRuntime
            {
                CpuModel = "Test CPU",
                HostId = "host-1",
                LogicalProcessors = 8,
                TotalSystemRamMb = 16384,
                OsDescription = "Windows",
                OsPlatform = "windows",
                Architecture = "X64",
                DotNetVersion = "11.0.0",
                RequestedProvider = "cpu",
                ActualProvider = "cpu",
                FallbackOccurred = false,
            },
            FixtureIdentity = new PortableFixtureIdentity
            {
                FixtureId = "fx-1",
                FileName = "fx-1.wav",
                Sha256 = FakeShaB,
            },
            Memory = new PortableMemoryEvidence
            {
                MeasurementScope = PortableMemoryMeasurementScopes.ProcessOnly,
                SamplingIntervalMs = 50,
            },
            Performance = new PortablePerformanceEvidence
            {
                CacheMode = "warm",
                Summary = new PortableLatencySummary
                {
                    WarmSampleCount = 10,
                    ColdMs = 200,
                    MedianMs = 100,
                    P50Ms = 100,
                    P95Ms = 120,
                    SuccessCount = 11,
                    ErrorCount = 0,
                },
            },
            Quality = new PortableQualityEvidence
            {
                EvalSetSha256 = FakeShaA,
                RubricSha256 = FakeShaD,
                AnnotationStatus = annotationStatus,
                QualityStatus = qualityStatus,
                WordErrorRate = wer,
                CharacterErrorRate = wer,
                CriticalErrors = criticalErrors,
            },
        };

        // Draft annotation cannot qualify
        CatalogCompatibilityMatrix draftMatrix = CatalogMatrixGenerator.Generate(
            registry, [BuildFullCpuReport(QualityAnnotationStatuses.Draft, QualityGateStatuses.Unscored, 0.05)]);
        CatalogMatrixRow draftRow = draftMatrix.Rows.Single(r => r.ModelId == asrEntry.ModelId);
        Assert.Equal(CatalogQualificationStatuses.Preliminary, draftRow.QualificationStatus);
        Assert.Equal(QualityGateStatuses.Unscored, draftRow.QualityStatus);

        // Critical error disqualifies even with low WER
        CatalogCompatibilityMatrix critMatrix = CatalogMatrixGenerator.Generate(
            registry, [BuildFullCpuReport(QualityAnnotationStatuses.Gold, QualityGateStatuses.Fail, 0.02, ["Silence hallucination"])]);
        CatalogMatrixRow critRow = critMatrix.Rows.Single(r => r.ModelId == asrEntry.ModelId);
        Assert.Equal(CatalogQualificationStatuses.Disqualified, critRow.QualificationStatus);
        Assert.Equal(QualityGateStatuses.Fail, critRow.QualityStatus);

        // Provisional pilot quality stays Preliminary
        CatalogCompatibilityMatrix provMatrix = CatalogMatrixGenerator.Generate(
            registry, [BuildFullCpuReport(QualityAnnotationStatuses.Gold, QualityGateStatuses.Provisional, 0.05)]);
        CatalogMatrixRow provRow = provMatrix.Rows.Single(r => r.ModelId == asrEntry.ModelId);
        Assert.Equal(CatalogQualificationStatuses.Preliminary, provRow.QualificationStatus);
        Assert.Equal(QualityGateStatuses.Provisional, provRow.QualityStatus);
    }

    [Fact]
    public async Task QualityCorpusCli_InitRubricValidateAndScoreRoundTrip()
    {
        string tempDir = Path.Join(Path.GetTempPath(), $"trackdub-qc-{Guid.NewGuid():N}");
        Directory.CreateDirectory(tempDir);
        try
        {
            string rubricPath = Path.Join(tempDir, "rubric.json");
            using var stdout = new StringWriter();
            using var stderr = new StringWriter();

            int initCode = await QualityCorpusCli.RunCliAsync(["init-rubric", "--output", rubricPath], stdout, stderr, CancellationToken.None);
            Assert.Equal(0, initCode);
            Assert.True(File.Exists(rubricPath));

            var annotation = new QualityAnnotationReference
            {
                FixtureId = "fx-cli",
                SourceGroupId = "grp-cli",
                OriginalSha256 = FakeShaA,
                StageInputSha256 = FakeShaB,
                AnnotationRevision = "rev1",
                AnnotationStatus = QualityAnnotationStatuses.Gold,
                DurationMs = 5_000,
                ReferenceTranscript = "hello trackdub",
            };
            string annotDir = Path.Join(tempDir, "annotations", "fx-cli", "rev1");
            Directory.CreateDirectory(annotDir);
            string annotPath = Path.Join(annotDir, "reference.json");
            await File.WriteAllTextAsync(annotPath, JsonSerializer.Serialize(annotation, QualityCorpusJson.Options));
            string annotSha = await QualityCorpusValidator.ComputeFileSha256Async(annotPath, CancellationToken.None);

            var evalSet = new QualityEvalSetManifest
            {
                EvalSetId = "cli-evalset",
                SourceManifestSha256 = FakeShaD,
                CreatedAtUtc = DateTimeOffset.UtcNow,
                IsProvisionalPilot = true,
                Entries =
                [
                    new QualityEvalSetEntry
                    {
                        FixtureId = "fx-cli",
                        SourceGroupId = "grp-cli",
                        OriginalSha256 = FakeShaA,
                        StageInputSha256 = FakeShaB,
                        Split = QualityCorpusSplits.Dev,
                        AnnotationRevision = "rev1",
                        AnnotationSha256 = annotSha,
                        AnnotationStatus = QualityAnnotationStatuses.Gold,
                    },
                ],
            };
            string evalSetPath = Path.Join(tempDir, "evalset.json");
            await File.WriteAllTextAsync(evalSetPath, JsonSerializer.Serialize(evalSet, QualityCorpusJson.Options));

            int valCode = await QualityCorpusCli.RunCliAsync(
                ["validate", "--evalset", evalSetPath, "--rubric", rubricPath, "--annotations-dir", Path.Join(tempDir, "annotations")],
                stdout, stderr, CancellationToken.None);
            Assert.Equal(0, valCode);

            string candPath = Path.Join(tempDir, "candidate.json");
            await File.WriteAllTextAsync(candPath, JsonSerializer.Serialize(new QualityCandidateOutput
            {
                Transcript = "hello trackdub",
                ModelId = "whisper-tiny",
                ModelRevision = "r1",
            }, QualityCorpusJson.Options));

            string outPath = Path.Join(tempDir, "quality.json");
            int scoreCode = await QualityCorpusCli.RunCliAsync(
                ["score", "--stage", "asr", "--evalset", evalSetPath, "--rubric", rubricPath, "--fixture-id", "fx-cli", "--annotation", annotPath, "--candidate", candPath, "--output", outPath],
                stdout, stderr, CancellationToken.None);
            Assert.Equal(0, scoreCode);
            Assert.True(File.Exists(outPath));
        }
        finally
        {
            if (Directory.Exists(tempDir))
            {
                Directory.Delete(tempDir, recursive: true);
            }
        }
    }
    [Fact]
    public void ScoreTranslation_UsesBestAlternative_AndRequiresBilingualSemanticReview()
    {
        var harness = CreateFixtureHarness();
        var entry = harness.Entry with
        {
            TargetLanguages = ["es"],
            TranslationInputMode = "gold-transcript",
        };
        var evalSet = harness.EvalSet with { Entries = [entry] };
        string source = "The train leaves at noon in 2026.";
        var annotation = new QualityAnnotationReference
        {
            FixtureId = entry.FixtureId,
            SourceGroupId = entry.SourceGroupId,
            OriginalSha256 = entry.OriginalSha256,
            StageInputSha256 = entry.StageInputSha256,
            AnnotationRevision = entry.AnnotationRevision,
            AnnotationStatus = QualityAnnotationStatuses.Gold,
            Language = "en",
            ReferenceTranscript = source,
            ReferenceTranslations = new Dictionary<string, string>
            {
                ["es"] = "El tren sale al mediodía en 2026.",
            },
            ReferenceTranslationAlternatives = new Dictionary<string, IReadOnlyList<string>>
            {
                ["es"] = ["El tren parte al mediodía en 2026."],
            },
            TranslationCriticalTerms = new Dictionary<string, IReadOnlyList<string>>
            {
                ["es"] = ["2026"],
            },
            TranslationReviews =
            [
                new QualityTranslationReview
                {
                    ReviewerId = "reviewer-a",
                    ReviewedAtUtc = DateTimeOffset.UtcNow,
                    TargetLanguage = "es",
                    IsBilingual = true,
                    ReviewStatus = QualityAnnotationStatuses.Gold,
                },
                new QualityTranslationReview
                {
                    ReviewerId = "reviewer-b",
                    ReviewedAtUtc = DateTimeOffset.UtcNow,
                    TargetLanguage = "es",
                    IsBilingual = true,
                    ReviewStatus = QualityAnnotationStatuses.Gold,
                },
            ],
        };
        var baseline = new QualityBaselineManifest
        {
            BaselineId = "translation-base",
            Stage = "translation",
            ModelId = "opus-mt-en-es",
            ModelRevision = "r1",
            Variant = "default",
            Provider = "cpu",
            EvalSetSha256 = harness.EvalSha,
            RubricSha256 = harness.RubricSha,
            NormalizerVersion = harness.Rubric.NormalizerVersion,
            Evaluator = new QualityEvaluatorIdentity { Id = "eval", Version = "1", ConfigSha256 = FakeShaA },
            CreatedAtUtc = DateTimeOffset.UtcNow,
            Fixtures =
            [
                new QualityBaselineFixtureMetrics
                {
                    FixtureId = entry.FixtureId,
                    StageInputSha256 = entry.StageInputSha256,
                    AnnotationSha256 = FakeShaC,
                    Metrics = new QualityStageMetrics { ChrF = 90.0 },
                },
            ],
        };
        var candidate = new QualityCandidateOutput
        {
            TargetLanguage = "es",
            TranslationInputMode = "gold-transcript",
            InputTranscript = source,
            Translation = "El tren parte al mediodía en 2026.",
            HumanReviews =
            [
                new QualityHumanReviewRecord
                {
                    ReviewerId = "bilingual-a",
                    ReviewedAtUtc = DateTimeOffset.UtcNow,
                    IsBilingual = true,
                    SemanticFidelity = 5,
                },
                new QualityHumanReviewRecord
                {
                    ReviewerId = "bilingual-b",
                    ReviewedAtUtc = DateTimeOffset.UtcNow,
                    IsBilingual = true,
                    SemanticFidelity = 4,
                },
            ],
        };

        QualityScoreReport report = QualityStageScorer.Score(
            "translation", evalSet, harness.EvalSha, entry, harness.Rubric, harness.RubricSha,
            annotation, FakeShaC, candidate, baseline);

        Assert.Equal(QualityGateStatuses.Pass, report.QualityStatus);
        Assert.Equal(100.0, report.Metrics.ChrF);
        Assert.Equal(2, report.Metrics.ReferenceTranslationCount);
        Assert.Equal(1, report.Metrics.SelectedReferenceIndex);
        Assert.Equal(90.0, report.Metrics.SemanticQuality);
        Assert.Equal(2, report.Metrics.SemanticReviewCount);
        Assert.Empty(report.CriticalErrors);

        var notBilingual = candidate with
        {
            HumanReviews =
            [
                new QualityHumanReviewRecord
                {
                    ReviewerId = "monolingual-a",
                    ReviewedAtUtc = DateTimeOffset.UtcNow,
                    IsBilingual = false,
                    SemanticFidelity = 5,
                },
            ],
        };
        QualityScoreReport unreviewed = QualityStageScorer.Score(
            "translation", evalSet, harness.EvalSha, entry, harness.Rubric, harness.RubricSha,
            annotation, FakeShaC, notBilingual, baseline);
        Assert.Equal(QualityGateStatuses.Provisional, unreviewed.QualityStatus);
        Assert.Contains(unreviewed.MissingReasons, r => r.Contains("Independent bilingual semantic review", StringComparison.Ordinal));
    }

    [Fact]
    public void ScoreTranslation_CriticalErrors_CoverNumbersNegationAndEntities()
    {
        var harness = CreateFixtureHarness();
        var entry = harness.Entry with
        {
            TargetLanguages = ["es"],
            TranslationInputMode = "gold-transcript",
        };
        var evalSet = harness.EvalSet with { Entries = [entry] };
        string source = "The train does not leave at noon in 2026.";
        var annotation = new QualityAnnotationReference
        {
            FixtureId = entry.FixtureId,
            SourceGroupId = entry.SourceGroupId,
            OriginalSha256 = entry.OriginalSha256,
            StageInputSha256 = entry.StageInputSha256,
            AnnotationRevision = entry.AnnotationRevision,
            AnnotationStatus = QualityAnnotationStatuses.Gold,
            Language = "en",
            ReferenceTranscript = source,
            ReferenceTranslations = new Dictionary<string, string>
            {
                ["es"] = "El tren no sale al mediodía en 2026.",
            },
            TranslationCriticalTerms = new Dictionary<string, IReadOnlyList<string>>
            {
                ["es"] = ["2026"],
            },
            TranslationReviews =
            [
                new QualityTranslationReview
                {
                    ReviewerId = "reviewer-a",
                    ReviewedAtUtc = DateTimeOffset.UtcNow,
                    TargetLanguage = "es",
                    IsBilingual = true,
                    ReviewStatus = QualityAnnotationStatuses.Gold,
                },
                new QualityTranslationReview
                {
                    ReviewerId = "reviewer-b",
                    ReviewedAtUtc = DateTimeOffset.UtcNow,
                    TargetLanguage = "es",
                    IsBilingual = true,
                    ReviewStatus = QualityAnnotationStatuses.Gold,
                },
            ],
        };
        var candidate = new QualityCandidateOutput
        {
            TargetLanguage = "es",
            TranslationInputMode = "gold-transcript",
            InputTranscript = source,
            Translation = "El tren sale a medianoche en 2025.",
        };

        QualityScoreReport report = QualityStageScorer.Score(
            "translation", evalSet, harness.EvalSha, entry, harness.Rubric, harness.RubricSha,
            annotation, FakeShaC, candidate);

        Assert.Equal(QualityGateStatuses.Fail, report.QualityStatus);
        Assert.Contains(report.CriticalErrors, e => e.Contains("Critical term/entity", StringComparison.Ordinal));
        Assert.Contains(report.CriticalErrors, e => e.Contains("Negation polarity", StringComparison.Ordinal));
        Assert.Contains(report.CriticalErrors, e => e.Contains("Numeric content", StringComparison.Ordinal));
    }

    [Fact]
    public void ValidateAnnotation_GoldTranslationRequiresTwoBilingualReviewers()
    {
        var harness = CreateFixtureHarness();
        var entry = harness.Entry with { TargetLanguages = ["es"] };
        var annotation = new QualityAnnotationReference
        {
            FixtureId = entry.FixtureId,
            SourceGroupId = entry.SourceGroupId,
            OriginalSha256 = entry.OriginalSha256,
            StageInputSha256 = entry.StageInputSha256,
            AnnotationRevision = entry.AnnotationRevision,
            AnnotationStatus = QualityAnnotationStatuses.Gold,
            ReferenceTranslations = new Dictionary<string, string> { ["es"] = "El tren sale al mediodía." },
        };

        QualityValidationResult missing = QualityCorpusValidator.ValidateAnnotationAgainstEntry(entry, annotation);
        Assert.False(missing.IsValid);
        Assert.Contains(missing.Errors, e => e.Contains("independent bilingual review", StringComparison.Ordinal));

        var duplicateReviewer = annotation with
        {
            TranslationReviews =
            [
                new QualityTranslationReview
                {
                    ReviewerId = "reviewer-a",
                    ReviewedAtUtc = DateTimeOffset.UtcNow,
                    TargetLanguage = "es",
                    IsBilingual = true,
                    ReviewStatus = QualityAnnotationStatuses.Gold,
                },
                new QualityTranslationReview
                {
                    ReviewerId = "REVIEWER-A",
                    ReviewedAtUtc = DateTimeOffset.UtcNow,
                    TargetLanguage = "es",
                    IsBilingual = true,
                    ReviewStatus = QualityAnnotationStatuses.Gold,
                },
            ],
        };
        Assert.False(QualityCorpusValidator.ValidateAnnotationAgainstEntry(entry, duplicateReviewer).IsValid);

        var reviewed = annotation with
        {
            TranslationReviews =
            [
                new QualityTranslationReview
                {
                    ReviewerId = "reviewer-a",
                    ReviewedAtUtc = DateTimeOffset.UtcNow,
                    TargetLanguage = "es",
                    IsBilingual = true,
                    ReviewStatus = QualityAnnotationStatuses.Gold,
                },
                new QualityTranslationReview
                {
                    ReviewerId = "reviewer-b",
                    ReviewedAtUtc = DateTimeOffset.UtcNow,
                    TargetLanguage = "es",
                    IsBilingual = true,
                    ReviewStatus = QualityAnnotationStatuses.Reviewed,
                },
            ],
        };
        Assert.True(QualityCorpusValidator.ValidateAnnotationAgainstEntry(entry, reviewed).IsValid);
    }

    [Fact]
    public void ScoreTranslation_RejectsWrongInputModeOrTranscript()
    {
        var harness = CreateFixtureHarness();
        var entry = harness.Entry with
        {
            TargetLanguages = ["es"],
            TranslationInputMode = "gold-transcript",
        };
        var evalSet = harness.EvalSet with { Entries = [entry] };
        var annotation = new QualityAnnotationReference
        {
            FixtureId = entry.FixtureId,
            SourceGroupId = entry.SourceGroupId,
            OriginalSha256 = entry.OriginalSha256,
            StageInputSha256 = entry.StageInputSha256,
            AnnotationRevision = entry.AnnotationRevision,
            AnnotationStatus = QualityAnnotationStatuses.Gold,
            Language = "en",
            ReferenceTranscript = "The train leaves at noon.",
            ReferenceTranslations = new Dictionary<string, string> { ["es"] = "El tren sale al mediodía." },
            TranslationReviews =
            [
                new QualityTranslationReview
                {
                    ReviewerId = "reviewer-a",
                    ReviewedAtUtc = DateTimeOffset.UtcNow,
                    TargetLanguage = "es",
                    IsBilingual = true,
                    ReviewStatus = QualityAnnotationStatuses.Gold,
                },
                new QualityTranslationReview
                {
                    ReviewerId = "reviewer-b",
                    ReviewedAtUtc = DateTimeOffset.UtcNow,
                    TargetLanguage = "es",
                    IsBilingual = true,
                    ReviewStatus = QualityAnnotationStatuses.Gold,
                },
            ],
        };
        var candidate = new QualityCandidateOutput
        {
            TargetLanguage = "es",
            TranslationInputMode = "gold-transcript",
            InputTranscript = "A different transcript.",
            Translation = "El tren sale al mediodía.",
        };

        QualityScoreReport report = QualityStageScorer.Score(
            "translation", evalSet, harness.EvalSha, entry, harness.Rubric, harness.RubricSha,
            annotation, FakeShaC, candidate);

        Assert.Equal(QualityGateStatuses.Unscored, report.QualityStatus);
        Assert.Contains(report.MissingReasons, r => r.Contains("pinned gold/reference source transcript", StringComparison.Ordinal));
    }

    [Fact]
    public void ScoreTranslation_ReportsMissingReferenceTranscriptSeparately()
    {
        var harness = CreateFixtureHarness();
        var entry = harness.Entry with
        {
            TargetLanguages = ["es"],
            TranslationInputMode = "gold-transcript",
        };
        var evalSet = harness.EvalSet with { Entries = [entry] };
        var annotation = new QualityAnnotationReference
        {
            FixtureId = entry.FixtureId,
            SourceGroupId = entry.SourceGroupId,
            OriginalSha256 = entry.OriginalSha256,
            StageInputSha256 = entry.StageInputSha256,
            AnnotationRevision = entry.AnnotationRevision,
            AnnotationStatus = QualityAnnotationStatuses.Gold,
            Language = "en",
            ReferenceTranscript = null,
            ReferenceTranslations = new Dictionary<string, string> { ["es"] = "El tren sale al mediodía." },
            TranslationReviews = TwoBilingualReviews("es"),
        };
        var candidate = new QualityCandidateOutput
        {
            TargetLanguage = "es",
            TranslationInputMode = "gold-transcript",
            InputTranscript = "The train leaves at noon.",
            Translation = "El tren sale al mediodía.",
        };

        QualityScoreReport report = QualityStageScorer.Score(
            "translation", evalSet, harness.EvalSha, entry, harness.Rubric, harness.RubricSha,
            annotation, FakeShaC, candidate);

        Assert.Equal(QualityGateStatuses.Unscored, report.QualityStatus);
        Assert.Contains(report.MissingReasons, r => r.Contains("missing ReferenceTranscript", StringComparison.Ordinal));
    }

    [Fact]
    public void ScoreTranslation_HumanCriticalErrorFails_AndInvalidRatingUnscores_AndPreservesAsrHash()
    {
        var harness = CreateFixtureHarness();
        var entry = harness.Entry with
        {
            TargetLanguages = ["es"],
            TranslationInputMode = "asr-output",
        };
        var evalSet = harness.EvalSet with { Entries = [entry] };
        var annotation = new QualityAnnotationReference
        {
            FixtureId = entry.FixtureId,
            SourceGroupId = entry.SourceGroupId,
            OriginalSha256 = entry.OriginalSha256,
            StageInputSha256 = entry.StageInputSha256,
            AnnotationRevision = entry.AnnotationRevision,
            AnnotationStatus = QualityAnnotationStatuses.Gold,
            Language = "en",
            ReferenceTranscript = "The train leaves at noon.",
            ReferenceTranslations = new Dictionary<string, string> { ["es"] = "El tren sale al mediodía." },
            TranslationReviews = TwoBilingualReviews("es"),
        };
        var candidateWithCritical = new QualityCandidateOutput
        {
            TargetLanguage = "es",
            TranslationInputMode = "asr-output",
            InputTranscript = "The train leaves at noon.",
            UpstreamAsrReportSha256 = FakeShaB,
            Translation = "El tren sale al mediodía.",
            HumanReviews =
            [
                new QualityHumanReviewRecord
                {
                    ReviewerId = "rev-1",
                    ReviewedAtUtc = DateTimeOffset.UtcNow,
                    IsBilingual = true,
                    SemanticFidelity = 5,
                    CriticalError = true,
                    MainDefect = "Entity corrupted",
                },
                new QualityHumanReviewRecord
                {
                    ReviewerId = "rev-2",
                    ReviewedAtUtc = DateTimeOffset.UtcNow,
                    IsBilingual = true,
                    SemanticFidelity = 5,
                },
            ],
        };

        QualityScoreReport criticalReport = QualityStageScorer.Score(
            "translation", evalSet, harness.EvalSha, entry, harness.Rubric, harness.RubricSha,
            annotation, FakeShaC, candidateWithCritical);

        Assert.Equal(QualityGateStatuses.Fail, criticalReport.QualityStatus);
        Assert.Equal(FakeShaB, criticalReport.Metrics.UpstreamAsrReportSha256);
        Assert.Contains(criticalReport.CriticalErrors, e => e.Contains("Entity corrupted", StringComparison.Ordinal));

        var candidateWithInvalidRating = candidateWithCritical with
        {
            HumanReviews =
            [
                new QualityHumanReviewRecord
                {
                    ReviewerId = "rev-1",
                    ReviewedAtUtc = DateTimeOffset.UtcNow,
                    IsBilingual = true,
                    SemanticFidelity = 6,
                },
            ],
        };

        QualityScoreReport invalidRatingReport = QualityStageScorer.Score(
            "translation", evalSet, harness.EvalSha, entry, harness.Rubric, harness.RubricSha,
            annotation, FakeShaC, candidateWithInvalidRating);

        Assert.Equal(QualityGateStatuses.Unscored, invalidRatingReport.QualityStatus);
        Assert.Contains(invalidRatingReport.MissingReasons, r => r.Contains("1-5 range", StringComparison.Ordinal));
    }

    [Fact]
    public void ScoreTranslation_CriticalTermBoundary_NumericEquivalence_AndTypographicApostrophe()
    {
        var harness = CreateFixtureHarness();
        var entry = harness.Entry with { TargetLanguages = ["es"] };
        var evalSet = harness.EvalSet with { Entries = [entry] };

        // Critical term "Ann" must not match "Anna".
        var termAnnotation = new QualityAnnotationReference
        {
            FixtureId = entry.FixtureId,
            SourceGroupId = entry.SourceGroupId,
            OriginalSha256 = entry.OriginalSha256,
            StageInputSha256 = entry.StageInputSha256,
            AnnotationRevision = entry.AnnotationRevision,
            AnnotationStatus = QualityAnnotationStatuses.Gold,
            Language = "en",
            ReferenceTranscript = "Ann arrived.",
            ReferenceTranslations = new Dictionary<string, string> { ["es"] = "Ann llegó." },
            TranslationCriticalTerms = new Dictionary<string, IReadOnlyList<string>> { ["es"] = ["Ann"] },
            TranslationReviews = TwoBilingualReviews("es"),
        };
        QualityScoreReport termReport = QualityStageScorer.Score(
            "translation", evalSet, harness.EvalSha, entry, harness.Rubric, harness.RubricSha,
            termAnnotation, FakeShaC, new QualityCandidateOutput { TargetLanguage = "es", Translation = "Anna llegó." });
        Assert.Contains(termReport.CriticalErrors, e => e.Contains("Ann", StringComparison.Ordinal));

        // Approved spelled-out numeric translation ("2" -> "dos") must not fail numeric check.
        var spelledNumberAnnotation = termAnnotation with
        {
            ReferenceTranscript = "There are 2 trains.",
            ReferenceTranslations = new Dictionary<string, string> { ["es"] = "Hay dos trenes." },
            TranslationCriticalTerms = new Dictionary<string, IReadOnlyList<string>>(),
        };
        QualityScoreReport spelledReport = QualityStageScorer.Score(
            "translation", evalSet, harness.EvalSha, entry, harness.Rubric, harness.RubricSha,
            spelledNumberAnnotation, FakeShaC, new QualityCandidateOutput { TargetLanguage = "es", Translation = "Hay dos trenes." });
        Assert.DoesNotContain(spelledReport.CriticalErrors, e => e.Contains("Numeric", StringComparison.Ordinal));

        // Reordered digits ("2 ... 3" vs "3 ... 2") must pass; corrupted digit ("5") must fail.
        var reorderedAnnotation = spelledNumberAnnotation with
        {
            ReferenceTranscript = "There are 2 trains and 3 buses.",
            ReferenceTranslations = new Dictionary<string, string> { ["es"] = "Hay 3 autobuses y 2 trenes." },
        };
        QualityScoreReport reorderedReport = QualityStageScorer.Score(
            "translation", evalSet, harness.EvalSha, entry, harness.Rubric, harness.RubricSha,
            reorderedAnnotation, FakeShaC, new QualityCandidateOutput { TargetLanguage = "es", Translation = "Hay 2 trenes y 3 autobuses." });
        Assert.DoesNotContain(reorderedReport.CriticalErrors, e => e.Contains("Numeric", StringComparison.Ordinal));

        QualityScoreReport corruptNumberReport = QualityStageScorer.Score(
            "translation", evalSet, harness.EvalSha, entry, harness.Rubric, harness.RubricSha,
            reorderedAnnotation, FakeShaC, new QualityCandidateOutput { TargetLanguage = "es", Translation = "Hay 5 trenes." });
        Assert.Contains(corruptNumberReport.CriticalErrors, e => e.Contains("Numeric", StringComparison.Ordinal));

        // Typographic apostrophe in English negation must match ASCII apostrophe.
        var enEntry = harness.Entry with { TargetLanguages = ["en"] };
        var enEvalSet = harness.EvalSet with { Entries = [enEntry] };
        var apostropheAnnotation = spelledNumberAnnotation with
        {
            Language = "es",
            ReferenceTranscript = "No está listo.",
            ReferenceTranslations = new Dictionary<string, string> { ["en"] = "It isn't ready." },
            TranslationReviews = TwoBilingualReviews("en"),
        };
        QualityScoreReport apostropheReport = QualityStageScorer.Score(
            "translation", enEvalSet, harness.EvalSha, enEntry, harness.Rubric, harness.RubricSha,
            apostropheAnnotation, FakeShaC, new QualityCandidateOutput { TargetLanguage = "en", Translation = "It isn\u2019t ready." });
        Assert.DoesNotContain(apostropheReport.CriticalErrors, e => e.Contains("Negation", StringComparison.Ordinal));
    }

    [Fact]
    public void ValidateAndScore_RejectsAlternativeOnlyLocaleWithoutPrimaryOrReviewers()
    {
        var harness = CreateFixtureHarness();
        var entry = harness.Entry with { TargetLanguages = [] };
        var evalSet = harness.EvalSet with { Entries = [entry] };
        var annotation = new QualityAnnotationReference
        {
            FixtureId = entry.FixtureId,
            SourceGroupId = entry.SourceGroupId,
            OriginalSha256 = entry.OriginalSha256,
            StageInputSha256 = entry.StageInputSha256,
            AnnotationRevision = entry.AnnotationRevision,
            AnnotationStatus = QualityAnnotationStatuses.Gold,
            Language = "en",
            ReferenceTranscript = "Hello.",
            ReferenceTranslationAlternatives = new Dictionary<string, IReadOnlyList<string>>
            {
                ["es"] = ["Hola."],
            },
        };

        QualityValidationResult validation = QualityCorpusValidator.ValidateAnnotationAgainstEntry(entry, annotation);
        Assert.False(validation.IsValid);
        Assert.Contains(validation.Errors, e => e.Contains("at least 2 reviewers", StringComparison.Ordinal));

        QualityScoreReport report = QualityStageScorer.Score(
            "translation", evalSet, harness.EvalSha, entry, harness.Rubric, harness.RubricSha,
            annotation, FakeShaC, new QualityCandidateOutput { TargetLanguage = "es", Translation = "Hola." });
        Assert.Equal(QualityGateStatuses.Unscored, report.QualityStatus);
    }

    private static QualityTranslationReview[] TwoBilingualReviews(string locale) =>
    [
        new QualityTranslationReview
        {
            ReviewerId = "reviewer-a",
            ReviewedAtUtc = DateTimeOffset.UtcNow,
            TargetLanguage = locale,
            IsBilingual = true,
            ReviewStatus = QualityAnnotationStatuses.Gold,
        },
        new QualityTranslationReview
        {
            ReviewerId = "reviewer-b",
            ReviewedAtUtc = DateTimeOffset.UtcNow,
            TargetLanguage = locale,
            IsBilingual = true,
            ReviewStatus = QualityAnnotationStatuses.Gold,
        },
    ];
}
