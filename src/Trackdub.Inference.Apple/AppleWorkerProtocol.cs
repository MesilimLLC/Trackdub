using System.Text.Json.Serialization;

namespace Trackdub.Inference.Apple;

public static class AppleWorkerConstants
{
    public const string ProtocolVersion = "1.0";
    public const string DefaultWorkerVersion = "0.2.0";
    public const string SpeechAnalyzerEngineFamily = "speech-analyzer";
    public const string SpeechAnalyzerModelId = "apple/speech-analyzer";
    public const string FluidAudioEngineFamily = "fluid-audio";
    public const string FluidAudioModelId = "fluid-inference/speaker-diarization-coreml";
    public const string FluidAudioModelRepo = "FluidInference/speaker-diarization-coreml";
    public const string FluidAudioPackageRevision = "7e73ea3099706a21cf06e478c4440d1e9cdd0830";
    public const string FluidAudioModelRevision = "df2625ac79a7ac6b65ad868fee6d80f320da4232";
    public const string XpcServiceName = "localspeechrecognition.xpc";
    public const int MaxReservedSpeechLocales = 5;
    public const int DefaultAcquireTimeoutSeconds = 600;
    public const int DefaultTranscribeTimeoutSeconds = 300;
    public const int DefaultDiarizeTimeoutSeconds = 300;
    public const int DefaultProbeTimeoutSeconds = 30;
    public const double DefaultMaxCacheGb = 2.0;
}

public sealed record AppleWorkerRequest(
    string? Id,
    string Command,
    string? EngineFamily = AppleWorkerConstants.SpeechAnalyzerEngineFamily,
    string? Locale = null,
    string? AudioPath = null,
    string? ModelDirectory = null,
    int? TimeoutSeconds = null,
    double? MaxCacheGb = null,
    string? RequestedAcceleration = null,
    bool? IncludeVolatileResults = null,
    bool? FailOnEmptyFinal = null);

public sealed record AppleWorkerError(
    string Code,
    string Message,
    bool Retryable = false,
    string? Detail = null);

public sealed record AppleWorkerMemorySnapshot(
    ulong? ClientRssBytes,
    ulong? ClientPhysicalFootprintBytes,
    ulong? SystemUmaTotalBytes,
    ulong? SystemUmaAvailableBytes,
    ulong? SystemUmaWiredBytes,
    ulong? SystemUmaActiveBytes,
    string MeasurementScope,
    int? SamplingIntervalMs,
    IReadOnlyList<string> UnavailableTelemetry);

public sealed record AppleWorkerAccelerationEvidence(
    string Requested,
    string? Planned,
    string? Verified,
    string VerificationLevel,
    string? Detail);

public sealed record AppleSpeechAssetMetadata(
    string? BundleId,
    string? AssetVersion,
    ulong? AssetSizeBytes,
    string InstallStatus,
    double? DownloadDurationMs,
    int? ReservedLocaleCount,
    int MaxReservedLocales,
    IReadOnlyList<string>? SupportedLocales,
    IReadOnlyList<string>? InstalledLocales,
    IReadOnlyList<string>? CompatibleAudioFormats);

public sealed record AppleFluidAudioBundleFilePayload(
    string Path,
    ulong SizeBytes,
    string? Sha256);

public sealed record AppleFluidAudioModelBundlePayload(
    string BundleName,
    string BundlePath,
    ulong TotalBytes,
    int FileCount,
    IReadOnlyList<AppleFluidAudioBundleFilePayload> Files);

public sealed record AppleFluidAudioModelMetadata(
    string ModelRepo,
    string ModelRevision,
    string PackageRevision,
    string? ModelsDirectory,
    string InstallStatus,
    double? DownloadDurationMs,
    double? CompilationDurationMs,
    bool CacheHit,
    IReadOnlyList<string> ExcludedModels,
    IReadOnlyList<AppleFluidAudioModelBundlePayload> Bundles);

public sealed record AppleTranscriptSegmentPayload(
    double StartSeconds,
    double EndSeconds,
    string Text,
    bool IsFinal,
    int AlternativeCount);

public sealed record AppleTranscribePayload(
    string Locale,
    double AudioDurationSeconds,
    int AudioSampleRateHz,
    int AudioChannels,
    double PrepareToAnalyzeMs,
    double AnalyzeSequenceMs,
    double FinalizeMs,
    double TotalInferenceMs,
    IReadOnlyList<AppleTranscriptSegmentPayload> FinalSegments,
    IReadOnlyList<AppleTranscriptSegmentPayload> VolatileSegments,
    string FullText,
    bool Cancelled);

public sealed record AppleDiarizedTurnPayload(
    string SpeakerId,
    double StartSeconds,
    double EndSeconds,
    double DurationSeconds,
    double QualityScore);

public sealed record AppleDiarizePayload(
    double AudioDurationSeconds,
    int AudioSampleRateHz,
    int AudioChannels,
    double AudioLoadMs,
    double ModelLoadMs,
    double ModelCompilationMs,
    double SegmentationMs,
    double EmbeddingExtractionMs,
    double SpeakerClusteringMs,
    double PostProcessingMs,
    double TotalInferenceMs,
    double TotalProcessingMs,
    IReadOnlyList<AppleDiarizedTurnPayload> Turns,
    bool Cancelled);

public sealed record AppleProbePayload(
    bool Available,
    string EngineFamily,
    string OsVersion,
    string OsBuild,
    string ChipModel,
    string? Reason,
    AppleSpeechAssetMetadata? Asset = null,
    AppleFluidAudioModelMetadata? FluidAudioModels = null);

public sealed record AppleAcquirePayload(
    bool Acquired,
    string Locale,
    string EngineFamily,
    AppleSpeechAssetMetadata? Asset = null,
    AppleFluidAudioModelMetadata? FluidAudioModels = null);

public sealed record AppleWorkerResponse(
    string? Id,
    string ProtocolVersion,
    string WorkerVersion,
    string BackendId,
    bool Ok,
    AppleWorkerError? Error = null,
    AppleProbePayload? Probe = null,
    AppleAcquirePayload? Acquire = null,
    AppleTranscribePayload? Transcribe = null,
    AppleDiarizePayload? Diarize = null,
    AppleWorkerMemorySnapshot? Memory = null,
    AppleWorkerAccelerationEvidence? Acceleration = null)
{
    [JsonIgnore]
    public bool HasXpcMemoryGap =>
        Memory?.UnavailableTelemetry?.Any(static t =>
            string.Equals(t, AppleWorkerConstants.XpcServiceName, StringComparison.OrdinalIgnoreCase)) ?? true;
}

public sealed class AppleWorkerException : InvalidOperationException
{
    public AppleWorkerException(
        string errorCode,
        string message,
        bool retryable = false,
        string? detail = null,
        Exception? innerException = null)
        : base(message, innerException)
    {
        ErrorCode = string.IsNullOrWhiteSpace(errorCode) ? "worker_error" : errorCode;
        Retryable = retryable;
        Detail = detail;
    }

    public string ErrorCode { get; }

    public bool Retryable { get; }

    public string? Detail { get; }
}
