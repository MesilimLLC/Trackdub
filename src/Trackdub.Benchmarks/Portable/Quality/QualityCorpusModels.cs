using System.Text.Json;
using System.Text.Json.Serialization;
using Trackdub.Benchmarks.Metrics;

namespace Trackdub.Benchmarks.Portable.Quality;

/// <summary>Shared JSON defaults for Quality Evaluation Corpus v1 artifacts.</summary>
public static class QualityCorpusJson
{
    public const int SchemaVersion = 1;
    public const string CorpusVersion = "v1";

    public static JsonSerializerOptions Options { get; } = new()
    {
        PropertyNamingPolicy = JsonNamingPolicy.CamelCase,
        PropertyNameCaseInsensitive = true,
        WriteIndented = true,
        DefaultIgnoreCondition = JsonIgnoreCondition.Never,
        Converters = { new JsonStringEnumConverter(JsonNamingPolicy.CamelCase) },
    };
}

/// <summary>Canonical annotation lifecycle statuses.</summary>
public static class QualityAnnotationStatuses
{
    public const string Draft = "draft";
    public const string Reviewed = "reviewed";
    public const string Gold = "gold";
    public const string NotApplicable = "not_applicable";
    public const string Unscorable = "unscorable";

    public static readonly IReadOnlySet<string> All = new HashSet<string>(StringComparer.OrdinalIgnoreCase)
    {
        Draft,
        Reviewed,
        Gold,
        NotApplicable,
        Unscorable,
    };

    public static bool IsGold(string? status) =>
        string.Equals(status, Gold, StringComparison.OrdinalIgnoreCase);
}

/// <summary>Independent quality qualification statuses kept separate from runtime/performance matrix status.</summary>
public static class QualityGateStatuses
{
    public const string Unscored = "Unscored";
    public const string Provisional = "Provisional";
    public const string Pass = "Pass";
    public const string Fail = "Fail";
    public const string NotApplicable = "NotApplicable";
}

/// <summary>Canonical dataset split identifiers.</summary>
public static class QualityCorpusSplits
{
    public const string Dev = "dev";
    public const string Holdout = "holdout";
    public const string SmokeAnchor = "smoke_anchor";

    public static readonly IReadOnlySet<string> All = new HashSet<string>(StringComparer.OrdinalIgnoreCase)
    {
        Dev,
        Holdout,
        SmokeAnchor,
    };
}

/// <summary>Deterministic media transform receipt linking a derived stage input to its original source.</summary>
public sealed record QualityTransformReceipt
{
    public required string ParentSha256 { get; init; }
    public int AudioTrackIndex { get; init; }
    public long ExcerptStartMs { get; init; }
    public long? ExcerptEndMs { get; init; }
    public required string ToolName { get; init; }
    public required string ToolVersion { get; init; }
    public required string TransformCommand { get; init; }
    public required int SampleRateHz { get; init; }
    public required int Channels { get; init; }
    public required string ChannelLayout { get; init; }
    public required string OutputSha256 { get; init; }
}

/// <summary>One fixture entry inside a pinned immutable evalset manifest.</summary>
public sealed record QualityEvalSetEntry
{
    public required string FixtureId { get; init; }
    public required string SourceGroupId { get; init; }
    public required string OriginalSha256 { get; init; }
    public required string StageInputSha256 { get; init; }
    public string? StageInputRelativePath { get; init; }
    public long ExcerptStartMs { get; init; }
    public long? ExcerptEndMs { get; init; }
    public long? DurationMs { get; init; }
    public string? Language { get; init; }
    public string? Difficulty { get; init; }
    public required string Split { get; init; }
    public IReadOnlyList<string> ApplicableStages { get; init; } = [];

    /// <summary>Target locales for translation entries (for example <c>["en"]</c>).</summary>
    public IReadOnlyList<string> TargetLanguages { get; init; } = [];

    /// <summary>
    /// Translation input contract: <c>gold-transcript</c> for translation-only scoring or
    /// <c>asr-output</c> for the ASR-to-translation pipeline. Null for non-translation entries.
    /// </summary>
    public string? TranslationInputMode { get; init; }

    public required string AnnotationRevision { get; init; }
    public string? AnnotationSha256 { get; init; }
    public required string AnnotationStatus { get; init; }
    public bool VoiceConsentGranted { get; init; }
    public QualityTransformReceipt? TransformReceipt { get; init; }
    public string? Notes { get; init; }
}

/// <summary>Pinned immutable evalset manifest (<c>evalsets/v1/&lt;sha256&gt;.json</c>).</summary>
public sealed record QualityEvalSetManifest
{
    public int SchemaVersion { get; init; } = QualityCorpusJson.SchemaVersion;
    public string QualityCorpusVersion { get; init; } = QualityCorpusJson.CorpusVersion;
    public required string EvalSetId { get; init; }
    public required string SourceManifestSha256 { get; init; }
    public required DateTimeOffset CreatedAtUtc { get; init; }
    public bool IsProvisionalPilot { get; init; }
    public IReadOnlyList<string> CoverageGaps { get; init; } = [];
    public required IReadOnlyList<QualityEvalSetEntry> Entries { get; init; }
}

/// <summary>Versioned scoring rubric (<c>rubrics/v1/&lt;sha256&gt;.json</c>).</summary>
public sealed record QualityRubric
{
    public int SchemaVersion { get; init; } = QualityCorpusJson.SchemaVersion;
    public string QualityCorpusVersion { get; init; } = QualityCorpusJson.CorpusVersion;
    public required string RubricId { get; init; }
    public required string NormalizerVersion { get; init; }
    public bool CalibratedOnDev { get; init; }
    public double AsrMaxWordErrorRate { get; init; } = 0.20;
    public double AsrMaxDeltaVsBaseline { get; init; } = 0.02;
    public double DiarizationCollarSeconds { get; init; } = 0.250;
    public bool DiarizationIncludeOverlap { get; init; } = true;
    public double DiarizationMaxDeltaVsBaseline { get; init; } = 0.03;
    public double AlignmentMaxMedianDeltaMs { get; init; } = 40.0;
    public double AlignmentBoundaryToleranceMs { get; init; } = 50.0;
    public double AlignmentMinCoverage { get; init; } = 0.90;
    public double TranslationMinChrFDeltaVsBaseline { get; init; } = -2.0;

    /// <summary>When true, Pass requires independent bilingual semantic reviews.</summary>
    public bool TranslationRequireSemanticReview { get; init; } = true;

    public double VadMaxF1DropVsBaseline { get; init; } = 0.02;
    public int MinHumanReviewersForProduction { get; init; } = 2;
    public double MinHumanMedianRating { get; init; } = 4.0;
    public string? Notes { get; init; }

    public static QualityRubric CreateDefaultPilot() => new()
    {
        RubricId = "quality-v1-pilot-rubric",
        NormalizerVersion = QualityTextNormalizer.Version,
        CalibratedOnDev = false,
        Notes = "Initial proposed pilot engineering thresholds; calibrate on dev before opening holdout.",
    };
}

/// <summary>
/// Independent bilingual review of a draft/gold reference translation.
/// A translation reference is not gold-eligible until at least two distinct
/// bilingual reviewers have reviewed that target locale.
/// </summary>
public sealed record QualityTranslationReview
{
    public required string ReviewerId { get; init; }
    public required DateTimeOffset ReviewedAtUtc { get; init; }
    public required string TargetLanguage { get; init; }
    public bool IsBilingual { get; init; }
    public string ReviewStatus { get; init; } = QualityAnnotationStatuses.Reviewed;
    public int? SemanticFidelity { get; init; }
    public int? Naturalness { get; init; }
    public bool CriticalError { get; init; }
    public string? Notes { get; init; }
}

/// <summary>Half-open time interval [StartMs, EndMs) in source-relative integer milliseconds.</summary>
public sealed record QualityTimeRegion(
    long StartMs,
    long EndMs,
    string? Label = null);

/// <summary>Excluded/unscorable region with explicit reason retained for auditability.</summary>
public sealed record QualityExcludedRegion(
    long StartMs,
    long EndMs,
    string Reason);

/// <summary>Gold or candidate word timestamp entry.</summary>
public sealed record QualityWordTiming(
    string Text,
    long StartMs,
    long EndMs,
    double? BoundaryUncertaintyMs = null);

/// <summary>Human review record for subjective dimensions (1-5 anchors).</summary>
public sealed record QualityHumanReviewRecord
{
    public required string ReviewerId { get; init; }
    public required DateTimeOffset ReviewedAtUtc { get; init; }

    /// <summary>Whether this reviewer is bilingual for the source/target pair.</summary>
    public bool IsBilingual { get; init; }
    public int? SemanticFidelity { get; init; }
    public int? Intelligibility { get; init; }
    public int? Naturalness { get; init; }
    public int? SpeakerConsistency { get; init; }
    public int? TimingFit { get; init; }
    public int? BackgroundPreservation { get; init; }
    public int? VisualContinuity { get; init; }
    public int? LipSynchronization { get; init; }
    public bool CriticalError { get; init; }
    public string? MainDefect { get; init; }
}

/// <summary>Immutable per-fixture reference annotation (<c>annotations/v1/&lt;fixture-id&gt;/&lt;revision&gt;/reference.json</c>).</summary>
public sealed record QualityAnnotationReference
{
    public int SchemaVersion { get; init; } = QualityCorpusJson.SchemaVersion;
    public required string FixtureId { get; init; }
    public required string SourceGroupId { get; init; }
    public required string OriginalSha256 { get; init; }
    public required string StageInputSha256 { get; init; }
    public required string AnnotationRevision { get; init; }
    public required string AnnotationStatus { get; init; }
    public string? Language { get; init; }
    public int SampleRateHz { get; init; } = 16000;
    public long? DurationMs { get; init; }
    public string? ReferenceTranscript { get; init; }

    /// <summary>Primary reference translation per target locale (BCP-47 key).</summary>
    public IReadOnlyDictionary<string, string> ReferenceTranslations { get; init; } = new Dictionary<string, string>();

    /// <summary>
    /// Additional equally valid reference translations per target locale.
    /// chrF is computed against every reference and the maximum is retained.
    /// </summary>
    public IReadOnlyDictionary<string, IReadOnlyList<string>> ReferenceTranslationAlternatives { get; init; } =
        new Dictionary<string, IReadOnlyList<string>>();

    /// <summary>
    /// Locale-specific terms that must survive translation (names, numbers, licence names,
    /// uncertainty markers). Presence is checked case-insensitively.
    /// </summary>
    public IReadOnlyDictionary<string, IReadOnlyList<string>> TranslationCriticalTerms { get; init; } =
        new Dictionary<string, IReadOnlyList<string>>();

    /// <summary>Independent bilingual review records for the reference translations.</summary>
    public IReadOnlyList<QualityTranslationReview> TranslationReviews { get; init; } = [];

    public IReadOnlyList<QualityWordTiming> Words { get; init; } = [];
    public IReadOnlyList<QualityTimeRegion> VadRegions { get; init; } = [];
    public IReadOnlyList<QualityTimeRegion> ScoredRegions { get; init; } = [];
    public IReadOnlyList<QualityExcludedRegion> ExcludedRegions { get; init; } = [];
    public IReadOnlyList<DiarizationTurn> SpeakerTurns { get; init; } = [];
    public bool VoiceConsentGranted { get; init; }
    public int ReviewerCount { get; init; }
    public bool NotNaturalHumanGold { get; init; }
    public string? Changelog { get; init; }
    public string? Notes { get; init; }
}

/// <summary>Identity of the deterministic local scorer that produced a quality report.</summary>
public sealed record QualityEvaluatorIdentity
{
    public required string Id { get; init; }
    public required string Version { get; init; }
    public required string ConfigSha256 { get; init; }
    public string? UnitsAndDirection { get; init; }
}

/// <summary>Stage-specific quality metrics. Unavailable or unapplicable fields remain <c>null</c>.</summary>
public sealed record QualityStageMetrics
{
    // ASR
    public double? WordErrorRate { get; init; }
    public double? CharacterErrorRate { get; init; }
    public int? WordSubstitutions { get; init; }
    public int? WordDeletions { get; init; }
    public int? WordInsertions { get; init; }
    public int? ReferenceWordCount { get; init; }
    public int? SilenceHallucinationWordCount { get; init; }

    // Forced alignment / timestamps
    public double? TimestampMedianErrorMs { get; init; }
    public double? TimestampMeanErrorMs { get; init; }
    public double? TimestampP95ErrorMs { get; init; }
    public double? TimestampCoverage { get; init; }
    public double? BoundaryTolerancePassRate { get; init; }
    public int? ReferenceWordTimingCount { get; init; }
    public int? MatchedWordTimingCount { get; init; }

    // VAD
    public double? VadPrecision { get; init; }
    public double? VadRecall { get; init; }
    public double? VadF1 { get; init; }
    public double? VadFalseAlarmSeconds { get; init; }
    public double? VadMissSeconds { get; init; }
    public double? VadOnsetMedianErrorMs { get; init; }
    public double? VadOffsetMedianErrorMs { get; init; }
    public double? VadReferenceSpeechSeconds { get; init; }

    // Diarization
    public double? DiarizationErrorRate { get; init; }
    public double? DiarizationErrorRateZeroCollar { get; init; }
    public double? DiarizationErrorRateOverlapOnly { get; init; }
    public double? DiarizationMissedSpeechRate { get; init; }
    public double? DiarizationFalseAlarmRate { get; init; }
    public double? DiarizationSpeakerConfusionRate { get; init; }
    public double? DiarizationScoredDurationSeconds { get; init; }
    public int? ReferenceSpeakerCount { get; init; }
    public int? HypothesisSpeakerCount { get; init; }

    // Translation (chrF/COMET 0-100; SemanticQuality is median human semantic fidelity x20)
    public double? ChrF { get; init; }
    public double? Comet { get; init; }
    public double? SemanticQuality { get; init; }
    public int? SemanticReviewCount { get; init; }
    public int? ReferenceCharacterCount { get; init; }
    public int? ReferenceTranslationCount { get; init; }
    public int? SelectedReferenceIndex { get; init; }
    public string? TranslationInputMode { get; init; }
    public string? InputTranscriptSha256 { get; init; }
    public string? UpstreamAsrReportSha256 { get; init; }

    // Excluded span accounting
    public long ExcludedDurationMs { get; init; }
}

/// <summary>Per-fixture quality evidence record matching Quality Evaluation Corpus v1 data contract.</summary>
public sealed record QualityScoreReport
{
    public int SchemaVersion { get; init; } = QualityCorpusJson.SchemaVersion;
    public string QualityCorpusVersion { get; init; } = QualityCorpusJson.CorpusVersion;
    public required string EvalSetSha256 { get; init; }
    public required string RubricSha256 { get; init; }
    public required string FixtureId { get; init; }
    public required string SourceGroupId { get; init; }
    public required string OriginalSha256 { get; init; }
    public required string StageInputSha256 { get; init; }
    public required string AnnotationRevision { get; init; }
    public string? AnnotationSha256 { get; init; }
    public required string AnnotationStatus { get; init; }
    public required string Stage { get; init; }
    public required string ModelId { get; init; }
    public required string ModelRevision { get; init; }
    public string? ModelArtifactSha256 { get; init; }
    public required string RequestedProvider { get; init; }
    public string? PlannedAcceleration { get; init; }
    public string? ActualProvider { get; init; }
    public string? ExecutionVerificationLevel { get; init; }
    public string? OutputSha256 { get; init; }
    public required string NormalizerVersion { get; init; }
    public required QualityEvaluatorIdentity Evaluator { get; init; }
    public string? BaselineId { get; init; }
    public required QualityStageMetrics Metrics { get; init; }
    public required string QualityStatus { get; init; }
    public IReadOnlyList<string> CriticalErrors { get; init; } = [];
    public IReadOnlyList<string> MissingReasons { get; init; } = [];
}

/// <summary>Frozen baseline metrics for one fixture.</summary>
public sealed record QualityBaselineFixtureMetrics
{
    public required string FixtureId { get; init; }
    public required string StageInputSha256 { get; init; }
    public required string AnnotationSha256 { get; init; }
    public string? OutputSha256 { get; init; }
    public required QualityStageMetrics Metrics { get; init; }
}

/// <summary>Frozen baseline manifest (<c>baselines/quality-v1/&lt;baseline-id&gt;/baseline-manifest.json</c>).</summary>
public sealed record QualityBaselineManifest
{
    public int SchemaVersion { get; init; } = QualityCorpusJson.SchemaVersion;
    public string QualityCorpusVersion { get; init; } = QualityCorpusJson.CorpusVersion;
    public required string BaselineId { get; init; }
    public required string Stage { get; init; }
    public required string ModelId { get; init; }
    public required string ModelRevision { get; init; }
    public string? ModelArtifactSha256 { get; init; }
    public required string Variant { get; init; }
    public required string Provider { get; init; }
    public string? GitRevision { get; init; }
    public string KitVersion { get; init; } = PortableBenchmarkJson.KitVersion;
    public required string EvalSetSha256 { get; init; }
    public required string RubricSha256 { get; init; }
    public required string NormalizerVersion { get; init; }
    public required QualityEvaluatorIdentity Evaluator { get; init; }
    public required DateTimeOffset CreatedAtUtc { get; init; }
    public required IReadOnlyList<QualityBaselineFixtureMetrics> Fixtures { get; init; }
}

/// <summary>Aggregate summary across scored quality reports (micro + independent-group macro).</summary>
public sealed record QualityAggregateSummary
{
    public required string Stage { get; init; }
    public required int TotalFixtures { get; init; }
    public required int ScoredFixtures { get; init; }
    public required int FailedOrMissingFixtures { get; init; }
    public required int IndependentSourceGroupCount { get; init; }
    public double? MicroWordErrorRate { get; init; }
    public double? MacroSourceGroupWordErrorRate { get; init; }
    public double? TimeWeightedDiarizationErrorRate { get; init; }
    public double? MacroSourceGroupChrF { get; init; }
    public double? MacroSourceGroupVadF1 { get; init; }
    public double? MedianAlignmentErrorMs { get; init; }
    public int TotalSilenceHallucinationWords { get; init; }
    public int CriticalErrorCount { get; init; }
    public string? StatisticalPowerNote { get; init; }
    public IReadOnlyDictionary<string, double?> WorstSliceBySourceGroup { get; init; } = new Dictionary<string, double?>();
}

/// <summary>Schema for the private Azure source video manifest (<c>manifests/&lt;sha256&gt;.json</c>).</summary>
public sealed record PrivateVideoManifest
{
    public int SchemaVersion { get; init; }
    public string? Purpose { get; init; }
    public string? StorageBaseUrl { get; init; }
    public IReadOnlyList<PrivateVideoManifestFixture> Fixtures { get; init; } = [];
}

/// <summary>One clip entry in the private Azure source video manifest.</summary>
public sealed record PrivateVideoManifestFixture
{
    public required string Id { get; init; }
    public required string SourceName { get; init; }
    public required string BlobPath { get; init; }
    public required string Sha256 { get; init; }
    public long SizeBytes { get; init; }
    public double DurationSeconds { get; init; }
    public string? Format { get; init; }
    public string? Usage { get; init; }
    public string? ReferenceTranscript { get; init; }
    public int? SpeakerCount { get; init; }
    public string? SourceLanguage { get; init; }
    public string? Role { get; init; }
}
