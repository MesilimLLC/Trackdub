using System.Text.Json.Serialization;

namespace Trackdub.Inference.Apple;

public static class AppleWorkerConstants
{
    public const string ProtocolVersion = "1.0";
    public const string DefaultWorkerVersion = "0.3.0";

    public const string SpeechAnalyzerEngineFamily = "speech-analyzer";
    public const string SpeechAnalyzerModelId = "apple/speech-analyzer";

    public const string FluidAudioEngineFamily = "fluid-audio";
    public const string FluidAudioModelId = "fluid-inference/speaker-diarization-coreml";
    public const string FluidAudioModelRepo = "FluidInference/speaker-diarization-coreml";
    public const string FluidAudioPackageRevision = "7e73ea3099706a21cf06e478c4440d1e9cdd0830";
    public const string FluidAudioModelRevision = "df2625ac79a7ac6b65ad868fee6d80f320da4232";

    public const string FluidAudioParakeetEngineFamily = "fluid-audio-parakeet";
    public const string FluidAudioParakeetModelId = "fluid-inference/parakeet-tdt-0.6b-v3-coreml";
    public const string FluidAudioParakeetModelRepo = "FluidInference/parakeet-tdt-0.6b-v3-coreml";
    public const string FluidAudioParakeetModelRevision = "v3";

    public const string FluidAudioKokoroEngineFamily = "fluid-audio-kokoro";
    public const string FluidAudioKokoroModelId = "fluid-inference/kokoro-82m-coreml-v3";
    public const string FluidAudioKokoroModelRepo = "FluidInference/kokoro-82m-coreml-v3";
    public const string FluidAudioKokoroModelRevision = "v3";
    public const string FluidAudioKokoroDefaultVoiceId = "af_heart";

    public const string WhisperKitEngineFamily = "whisperkit";
    public const string WhisperKitModelId = "argmaxinc/whisperkit-coreml";
    public const string WhisperKitModelRepo = "argmaxinc/whisperkit-coreml";
    public const string WhisperKitPackageRevision = "65e902c3126d23ee1c0bfe1bbecea5216b108a68";
    public const string WhisperKitDefaultQuantizedTurboVariant = "openai_whisper-large-v3-v20240930_turbo_632MB";
    public const string WhisperKitTurbo954MbVariant = "openai_whisper-large-v3_turbo_954MB";
    public const string WhisperKitSmallVariant = "openai_whisper-small";
    public const string WhisperKitBaseVariant = "openai_whisper-base";

    public const string MlxQwen3TranslationEngineFamily = "mlx-qwen3-translation";
    public const string MlxQwen3TranslationModelId = "mlx-community/Qwen3-4B-Instruct-2507-4bit";
    public const string MlxQwen3TranslationModelRepo = "mlx-community/Qwen3-4B-Instruct-2507-4bit";
    public const string MlxQwen3TranslationModelRevision = "50d427756c6b1b2fe0c0a10f67fbda1fc8e82c1b";
    public const string MlxQwen3TranslationWeightsSha256 = "2a73c6c248601ab904e035548abd8e6abb65ea27dcb5f342fb0a8910eb44173f";

    public const string MlxQwen3TtsEngineFamily = "mlx-qwen3-tts";
    public const string MlxQwen3TtsModelId = "mlx-community/Qwen3-TTS-12Hz-0.6B-CustomVoice-8bit";
    public const string MlxQwen3TtsModelRepo = "mlx-community/Qwen3-TTS-12Hz-0.6B-CustomVoice-8bit";
    public const string MlxQwen3TtsModelRevision = "049ef77fe8816b536193c0c25f9a214d17921282";
    public const string MlxQwen3TtsWeightsSha256 = "3bcb2c4a127e6243e81a30b7126c7865f686d3559de4f938e5d3b150c6a9560d";
    public const string MlxQwen3TtsDefaultVoiceId = "aiden";

    public const string MlxSwiftVersion = "0.33.0";
    public const string MlxAudioSwiftRevision = "ea001a1087a813abd1d73d7267fb9f807bddb319";

    public const string XpcServiceName = "localspeechrecognition.xpc";
    public const string AnedServiceName = "aned";
    public const int MaxReservedSpeechLocales = 5;
    public const int DefaultAcquireTimeoutSeconds = 600;
    public const int DefaultTranscribeTimeoutSeconds = 300;
    public const int DefaultDiarizeTimeoutSeconds = 300;
    public const int DefaultTranslateTimeoutSeconds = 300;
    public const int DefaultSynthesizeTimeoutSeconds = 300;
    public const int DefaultProbeTimeoutSeconds = 30;
    public const double DefaultMaxCacheGb = 6.0;
}

public sealed record AppleTranslationSegmentInputPayload(
    int Index,
    double StartSeconds,
    double EndSeconds,
    string Text);

public sealed record AppleTranslatedSegmentOutputPayload(
    int Index,
    double StartSeconds,
    double EndSeconds,
    string Text);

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
    bool? FailOnEmptyFinal = null,
    string? ModelVariant = null,
    string? SourceLanguage = null,
    string? TargetLanguage = null,
    string? Text = null,
    IReadOnlyList<AppleTranslationSegmentInputPayload>? Segments = null,
    string? VoiceId = null,
    float? Speed = null,
    string? OutputAudioPath = null,
    string? ReferenceAudioPath = null,
    string? ReferenceText = null,
    bool? AllowUnquantizedTurbo = null);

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
    IReadOnlyList<string> UnavailableTelemetry,
    ulong? ModelFolderBytes = null,
    ulong? MlxPeakMemoryBytes = null,
    ulong? MetalAllocatedBytes = null);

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

public sealed record AppleTranslatePayload(
    string ModelId,
    string SourceLanguage,
    string TargetLanguage,
    double ModelLoadMs,
    double TotalInferenceMs,
    IReadOnlyList<AppleTranslatedSegmentOutputPayload> Segments,
    bool MetalCacheCleared,
    bool Cancelled);

public sealed record AppleSynthesizePayload(
    string ModelId,
    string VoiceId,
    string OutputAudioPath,
    int OutputWavBytes,
    int SampleRateHz,
    int DurationSamples,
    double AudioDurationSeconds,
    double ModelLoadMs,
    double TotalInferenceMs,
    bool MetalCacheCleared,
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
    AppleWorkerAccelerationEvidence? Acceleration = null,
    AppleTranslatePayload? Translate = null,
    AppleSynthesizePayload? Synthesize = null)
{
    [JsonIgnore]
    public bool HasXpcMemoryGap =>
        Memory?.UnavailableTelemetry?.Any(static t =>
            string.Equals(t, AppleWorkerConstants.XpcServiceName, StringComparison.OrdinalIgnoreCase)) ?? true;

    [JsonIgnore]
    public bool HasAnedMemoryGap =>
        Memory?.UnavailableTelemetry?.Any(static t =>
            string.Equals(t, AppleWorkerConstants.AnedServiceName, StringComparison.OrdinalIgnoreCase)) ?? false;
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
