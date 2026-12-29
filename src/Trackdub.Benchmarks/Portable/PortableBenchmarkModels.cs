using System.Text.Json;
using System.Text.Json.Serialization;
using Trackdub.Domain;

namespace Trackdub.Benchmarks.Portable;

/// <summary>Shared JSON serialization defaults for portable benchmark evidence and catalog reports.</summary>
public static class PortableBenchmarkJson
{
    public const int EvidenceSchemaVersion = 2;
    public const int CatalogSchemaVersion = 2;
    public const int MinSamplesForPercentiles = 10;
    public const string KitVersion = "1.0.0";

    /// <summary>
    /// Serializes nullable metrics explicitly as <c>null</c> (never omitted as zero) so
    /// unavailable telemetry and unscored quality fields remain honest in raw reports.
    /// </summary>
    public static JsonSerializerOptions Options { get; } = new()
    {
        PropertyNamingPolicy = JsonNamingPolicy.CamelCase,
        PropertyNameCaseInsensitive = true,
        WriteIndented = true,
        DefaultIgnoreCondition = JsonIgnoreCondition.Never,
        Converters = { new JsonStringEnumConverter(JsonNamingPolicy.CamelCase) },
    };
}

/// <summary>Terminal outcome of one portable benchmark run.</summary>
public static class PortableBenchmarkOutcomes
{
    public const string Pass = "Pass";
    public const string Unsupported = "Unsupported";
    public const string Failed = "Failed";
    public const string Oom = "Oom";
    public const string UnintendedFallback = "UnintendedFallback";
}

/// <summary>Qualification status for one row in the generated compatibility matrix.</summary>
public static class CatalogQualificationStatuses
{
    public const string Untested = "Untested";
    public const string SmokeOnly = "SmokeOnly";
    public const string Preliminary = "Preliminary";
    public const string Qualified = "Qualified";
    public const string Disqualified = "Disqualified";
}

/// <summary>How actual execution-provider or native acceleration usage was verified during a portable run.</summary>
public static class ExecutionVerificationLevels
{
    public const string SelectedProviderOnly = RuntimeExecutionVerificationLevels.SelectedProviderOnly;
    public const string PerOperatorPartitionVerified = RuntimeExecutionVerificationLevels.PerOperatorPartitionVerified;
    public const string AssetMetadataOnly = RuntimeExecutionVerificationLevels.AssetMetadataOnly;
    public const string CompilePlanOnly = RuntimeExecutionVerificationLevels.CompilePlanOnly;
    public const string RuntimeAttested = RuntimeExecutionVerificationLevels.RuntimeAttested;
    public const string Unverified = RuntimeExecutionVerificationLevels.Unverified;
}

/// <summary>Distinguishes hosted packaging runs from eligible-hardware qualification runs.</summary>
public static class PortableEvidenceClasses
{
    public const string HostedPackaging = "HostedPackaging";
    public const string HardwareQualification = "HardwareQualification";
}

/// <summary>Host eligibility state recorded alongside portable benchmark evidence.</summary>
public static class PortableHostEligibilities
{
    public const string Eligible = "Eligible";
    public const string DeviceNotEligible = "DeviceNotEligible";
    public const string Unverified = "Unverified";
}

/// <summary>Canonical typed scopes for <see cref="PortableMemoryEvidence.MeasurementScope"/>.</summary>
public static class PortableMemoryMeasurementScopes
{
    public const string ProcessOnly = "ProcessOnly";
    public const string ProcessAndWorker = "ProcessAndWorker";
    public const string AuxiliaryProcess = "AuxiliaryProcess";
    public const string SystemUma = "SystemUma";
    public const string ProcessAndSystemUma = "ProcessAndSystemUma";
}

/// <summary>Canonical portable benchmark evidence report (path-free, one JSON file per run).</summary>
public sealed record PortableBenchmarkReport
{
    public int SchemaVersion { get; init; } = PortableBenchmarkJson.EvidenceSchemaVersion;
    public required Guid ReportId { get; init; }
    public required DateTimeOffset TimestampUtc { get; init; }
    public string? GitRevision { get; init; }
    public string KitVersion { get; init; } = PortableBenchmarkJson.KitVersion;
    public required string Mode { get; init; }
    public required string Outcome { get; init; }
    public string? FailureReason { get; init; }
    public IReadOnlyList<string> Caveats { get; init; } = [];
    public required PortableModelIdentity ModelIdentity { get; init; }
    public required PortableHardwareRuntime HardwareRuntime { get; init; }
    public required PortableFixtureIdentity FixtureIdentity { get; init; }
    public required PortableMemoryEvidence Memory { get; init; }
    public required PortablePerformanceEvidence Performance { get; init; }
    public required PortableQualityEvidence Quality { get; init; }
}

/// <summary>Authoritative model identity resolved from <c>bundled-models.manifest.json</c>.</summary>
public sealed record PortableModelIdentity
{
    public required string Stage { get; init; }
    public required string Family { get; init; }
    public required string ModelId { get; init; }
    public required string ModelAlias { get; init; }
    public required string Revision { get; init; }
    public string? ArtifactSha256 { get; init; }
    /// <summary>The variant that ran; the requested one when the run failed before measuring.</summary>
    public required string Variant { get; init; }
    public string? RequestedVariant { get; init; }
    public string? Precision { get; init; }
    public required string Format { get; init; }
    public long? ParameterCount { get; init; }
    public long? ArtifactTotalBytes { get; init; }
    public int? ArtifactFileCount { get; init; }
    public required string ProvenanceUrl { get; init; }
    public required string License { get; init; }
    public required bool CommercialAllowed { get; init; }
    public required bool RedistributionAllowed { get; init; }
}

/// <summary>Hardware device entry captured during probe or benchmark execution.</summary>
public sealed record PortableDeviceRecord
{
    public required string Kind { get; init; }
    public required int DeviceIndex { get; init; }
    public required string Name { get; init; }
    public required string Vendor { get; init; }
    public int? DedicatedVramMb { get; init; }
    public int? SharedMemoryMb { get; init; }
    public string? DriverVersion { get; init; }
    public IReadOnlyList<string> SupportedProviders { get; init; } = [];
}

/// <summary>Host hardware, runtime versions, and provider verification details.</summary>
public sealed record PortableHardwareRuntime
{
    public required string CpuModel { get; init; }
    public string? HostId { get; init; }
    public string? RunId { get; init; }
    public required int LogicalProcessors { get; init; }
    public int? ConfiguredThreads { get; init; }
    public required long TotalSystemRamMb { get; init; }
    public required string OsDescription { get; init; }
    public required string OsPlatform { get; init; }
    public required string Architecture { get; init; }
    public required string DotNetVersion { get; init; }
    public string? OnnxRuntimeVersion { get; init; }
    public string? OnnxRuntimeGenAiVersion { get; init; }
    public string? GpuDriverVersion { get; init; }
    /// <summary>Software backend executing the run (defaults to <c>onnx</c> for legacy reports).</summary>
    public string BackendId { get; init; } = RuntimeBackendIds.Onnx;
    /// <summary>Backend/worker/OS-asset version stamp; <see langword="null"/> when unavailable.</summary>
    public string? BackendVersion { get; init; }
    public IReadOnlyList<PortableDeviceRecord> Devices { get; init; } = [];
    public required string RequestedProvider { get; init; }
    public string? ActualProvider { get; init; }
    public string? RequestedAcceleration { get; init; }
    public string? PlannedAcceleration { get; init; }
    public string? VerifiedAcceleration { get; init; }
    public string? ExecutionDeviceName { get; init; }
    public string? ExecutionDeviceKind { get; init; }
    public int? ExecutionDeviceIndex { get; init; }
    public string? ExecutionVerificationLevel { get; init; }
    public string? EvidenceClass { get; init; }
    public string? HostEligibility { get; init; }
    public string? BootstrapDetail { get; init; }
    public string? UnsupportedOps { get; init; }
    public string? PartitionCoverage { get; init; }
    public required bool FallbackOccurred { get; init; }
}

/// <summary>Path-free fixture provenance and media metadata.</summary>
public sealed record PortableFixtureIdentity
{
    public required string FixtureId { get; init; }
    public required string FileName { get; init; }
    public required string Sha256 { get; init; }
    /// <summary>Identifies every input of the run; <see cref="Sha256"/> covers the fixture alone.</summary>
    public string? WorkloadSha256 { get; init; }
    public double? DurationSeconds { get; init; }
    public int? SampleRateHz { get; init; }
    public int? Channels { get; init; }
    public string? SourceLanguage { get; init; }
    public string? License { get; init; }
}

/// <summary>Typed memory telemetry envelope. Unavailable readings remain <c>null</c>.</summary>
public sealed record PortableMemoryEvidence
{
    public long? PreRunWorkingSetBytes { get; init; }
    public long? PeakWorkingSetBytes { get; init; }
    public long? IncrementalWorkingSetBytes { get; init; }
    public long? ManagedAllocatedBytes { get; init; }
    public long? Gen0Collections { get; init; }
    public long? Gen1Collections { get; init; }
    public long? Gen2Collections { get; init; }
    public long? PreRunGpuDedicatedBytes { get; init; }
    public long? PeakGpuDedicatedBytes { get; init; }
    public long? IncrementalGpuDedicatedBytes { get; init; }
    public long? SharedUmaMemoryBytes { get; init; }
    public long? NpuMemoryBytes { get; init; }
    /// <summary>Auxiliary/XPC process footprint when separately observable; <see langword="null"/> when unavailable.</summary>
    public long? AuxiliaryProcessMemoryBytes { get; init; }
    /// <summary>Total host unified memory observed for system-UMA scopes; never relabeled as dedicated VRAM.</summary>
    public long? SystemUmaTotalBytes { get; init; }
    /// <summary>Available host unified memory observed for system-UMA scopes; <see langword="null"/> when unavailable.</summary>
    public long? SystemUmaAvailableBytes { get; init; }
    /// <summary>System-wide unified memory delta across the measured run; <see langword="null"/> when unavailable.</summary>
    public long? SystemUmaDeltaBytes { get; init; }
    public required string MeasurementScope { get; init; }
    public required int SamplingIntervalMs { get; init; }
    public string? SamplingWarning { get; init; }
    public IReadOnlyList<string> UnavailableTelemetry { get; init; } = [];
}

/// <summary>Per-run phase breakdown when captured by instrumentation.</summary>
public sealed record PortablePhaseTimings
{
    public double? ModelLoadMs { get; init; }
    public double? SessionInitMs { get; init; }
    public double? InferenceMs { get; init; }
}

/// <summary>Single cold or warm inference timing sample.</summary>
public sealed record PortableRunSample
{
    public required int RunIndex { get; init; }
    public required bool IsCold { get; init; }
    public required double WallMilliseconds { get; init; }
    public double? AudioDurationSeconds { get; init; }
    public double? Rtf { get; init; }
    public long? WorkingSetBeforeBytes { get; init; }
    public long? PeakWorkingSetBytes { get; init; }
    public PortablePhaseTimings? PhaseMilliseconds { get; init; }
}

/// <summary>Aggregate timing statistics. <see cref="P95Ms"/> is null when fewer than 10 warm samples exist.</summary>
public sealed record PortableLatencySummary
{
    public required int WarmSampleCount { get; init; }
    public double? ColdMs { get; init; }
    public double? MedianMs { get; init; }
    public double? MinMs { get; init; }
    public double? MaxMs { get; init; }
    public double? MeanMs { get; init; }
    public double? P50Ms { get; init; }
    public double? P95Ms { get; init; }
    public double? Rtf { get; init; }
    public double? ThroughputAudioSecondsPerWallSecond { get; init; }
    public required int SuccessCount { get; init; }
    public required int ErrorCount { get; init; }
}

/// <summary>Download, engine cache, and cold/warm performance measurements.</summary>
public sealed record PortablePerformanceEvidence
{
    public double? DownloadMilliseconds { get; init; }
    public required string CacheMode { get; init; }
    public long? EngineCacheSizeBytes { get; init; }
    public PortableRunSample? ColdRun { get; init; }
    public IReadOnlyList<PortableRunSample> WarmRuns { get; init; } = [];
    public required PortableLatencySummary Summary { get; init; }
}

/// <summary>Stage quality metrics. Reference-derived values remain <c>null</c> without a gold reference.</summary>
public sealed record PortableQualityEvidence
{
    public string? QualityCorpusVersion { get; init; }
    public string? EvalSetId { get; init; }
    public string? EvalSetSha256 { get; init; }
    public string? RubricSha256 { get; init; }
    public string? ReferenceSha256 { get; init; }
    public string? AnnotationRevision { get; init; }
    public string? AnnotationSha256 { get; init; }
    public string? AnnotationStatus { get; init; }
    public string? NormalizerVersion { get; init; }
    public string? BaselineId { get; init; }
    public string? QualityStatus { get; init; }
    public double? WordErrorRate { get; init; }
    public double? CharacterErrorRate { get; init; }
    public int? WordSubstitutions { get; init; }
    public int? WordDeletions { get; init; }
    public int? WordInsertions { get; init; }
    public int? ReferenceWordCount { get; init; }
    public int? SilenceHallucinationWordCount { get; init; }
    public double? TimestampMedianErrorMs { get; init; }
    public double? TimestampCoverage { get; init; }
    public double? ChrF { get; init; }

    /// <summary>Generated text for translation runs; enables downstream corpus scoring.</summary>
    public string? OutputText { get; init; }

    public int? SegmentCount { get; init; }
    public bool? HasTimestamps { get; init; }
    public int? TranscriptLengthChars { get; init; }
    public double? DiarizationErrorRate { get; init; }
    public int? SpeakerCount { get; init; }
    public string? QualityEvidenceScope { get; init; }
    public IReadOnlyList<string>? CriticalErrors { get; init; }
}

/// <summary>Output of the <c>probe</c> discovery command.</summary>
public sealed record PortableProbeReport
{
    public int SchemaVersion { get; init; } = PortableBenchmarkJson.EvidenceSchemaVersion;
    public required DateTimeOffset TimestampUtc { get; init; }
    public string? GitRevision { get; init; }
    public string KitVersion { get; init; } = PortableBenchmarkJson.KitVersion;
    public required string CpuModel { get; init; }
    public string? HostId { get; init; }
    public string? RunId { get; init; }
    public required int LogicalProcessors { get; init; }
    public required long TotalSystemRamMb { get; init; }
    public required string OsDescription { get; init; }
    public required string OsPlatform { get; init; }
    public required string Architecture { get; init; }
    public required string DotNetVersion { get; init; }
    public string? OnnxRuntimeVersion { get; init; }
    public string? OnnxRuntimeGenAiVersion { get; init; }
    public string? GpuDriverVersion { get; init; }
    public IReadOnlyList<PortableDeviceRecord> Devices { get; init; } = [];
    public IReadOnlyList<string> AvailableProviders { get; init; } = [];
    public int? CatalogModelCount { get; init; }
    public int? CatalogStageCount { get; init; }
    public IReadOnlyDictionary<string, int>? CatalogModelsByStage { get; init; }
}

/// <summary>One joined entry in the generated canonical compatibility matrix.</summary>
public sealed record CatalogMatrixRow
{
    public required string Stage { get; init; }
    public required string Family { get; init; }
    public required string ModelId { get; init; }
    public required string ModelAlias { get; init; }
    public required string Revision { get; init; }
    public required string Variant { get; init; }
    public string? Precision { get; init; }
    public string? License { get; init; }
    public required bool CommercialAllowed { get; init; }
    public required bool RedistributionAllowed { get; init; }
    public string? HardwareKey { get; init; }
    public string? HostId { get; init; }
    public string? CpuModel { get; init; }
    public string? GpuModel { get; init; }
    public string? GpuDriverVersion { get; init; }
    public string? ExecutionDeviceKind { get; init; }
    public int? ExecutionDeviceIndex { get; init; }
    public string? OsPlatform { get; init; }
    public string BackendId { get; init; } = RuntimeBackendIds.Onnx;
    public string? BackendVersion { get; init; }
    public string? RequestedProvider { get; init; }
    public string? ActualProvider { get; init; }
    public string? RequestedAcceleration { get; init; }
    public string? PlannedAcceleration { get; init; }
    public string? VerifiedAcceleration { get; init; }
    public string? ExecutionVerificationLevel { get; init; }
    public string? EvidenceClass { get; init; }
    public string? HostEligibility { get; init; }
    public string? FixtureSha256 { get; init; }
    public string? WorkloadSha256 { get; init; }
    public required string QualificationStatus { get; init; }
    public string? QualityStatus { get; init; }
    public string? EvalSetSha256 { get; init; }
    public string? RubricSha256 { get; init; }
    public string? BaselineId { get; init; }
    public string? Outcome { get; init; }
    public string? Mode { get; init; }
    public int WarmSampleCount { get; init; }
    public double? ColdMs { get; init; }
    public double? MedianMs { get; init; }
    public double? P95Ms { get; init; }
    public double? Rtf { get; init; }
    public double? SpeedupVsCpuBaseline { get; init; }
    public long? PeakWorkingSetBytes { get; init; }
    public long? PeakGpuDedicatedBytes { get; init; }
    public long? SharedUmaMemoryBytes { get; init; }
    public double? WordErrorRate { get; init; }
    public double? CharacterErrorRate { get; init; }
    public string? ReportId { get; init; }
    public string? Notes { get; init; }

    /// <summary>
    /// True when the model has no bundled-manifest entry, so license and commercial/redistribution
    /// flags are not manifest-verified (they are reported as unknown/false) and come only from a report.
    /// </summary>
    [System.Text.Json.Serialization.JsonIgnore(Condition = System.Text.Json.Serialization.JsonIgnoreCondition.WhenWritingDefault)]
    public bool ReportOnly { get; init; }
}

/// <summary>Canonical generated compatibility & recommendation inventory.</summary>
public sealed record CatalogCompatibilityMatrix
{
    public int SchemaVersion { get; init; } = PortableBenchmarkJson.CatalogSchemaVersion;
    public required DateTimeOffset GeneratedAtUtc { get; init; }
    public required int TotalCatalogModels { get; init; }
    public required int TotalCatalogStages { get; init; }
    public required int RawReportsLoaded { get; init; }
    public required int SkippedMalformedFiles { get; init; }
    public required IReadOnlyDictionary<string, int> ModelsByStage { get; init; }
    public required IReadOnlyList<CatalogMatrixRow> Rows { get; init; }
}
