using Trackdub.Domain;
using Trackdub.Inference.Runtime.Planning;

namespace Trackdub.Inference.Apple;

public sealed record AppleNativeModelGovernanceSpec(
    string EngineFamily,
    string ModelId,
    string ModelRepo,
    string PinnedRevision,
    string? WeightsSha256,
    RuntimeStage Stage,
    string License,
    bool CommercialAllowed,
    bool RedistributionAllowed,
    string ProvenanceUrl,
    string Notes);

/// <summary>
/// Centralizes pinned repository revisions, SHA-256 weight anchors, commercial-license governance,
/// and WhisperKit ANE quantization normalization for the next-wave Apple Silicon backends.
/// </summary>
public static class AppleNativeNextWaveModelSpecs
{
    public static readonly AppleNativeModelGovernanceSpec FluidAudioParakeet = new(
        EngineFamily: AppleWorkerConstants.FluidAudioParakeetEngineFamily,
        ModelId: AppleWorkerConstants.FluidAudioParakeetModelId,
        ModelRepo: AppleWorkerConstants.FluidAudioParakeetModelRepo,
        PinnedRevision: AppleWorkerConstants.FluidAudioParakeetModelRevision,
        WeightsSha256: null,
        Stage: RuntimeStage.Asr,
        License: "CC-BY-4.0",
        CommercialAllowed: true,
        RedistributionAllowed: true,
        ProvenanceUrl: "https://huggingface.co/FluidInference/parakeet-tdt-0.6b-v3-coreml",
        Notes: "NVIDIA Parakeet TDT 0.6B v3 Core ML conversion (CC-BY-4.0; attribution required). Measured 83.2 ms P50 (0.0131 RTF, 0.0000 WER) on M1.");

    public static readonly AppleNativeModelGovernanceSpec FluidAudioKokoro = new(
        EngineFamily: AppleWorkerConstants.FluidAudioKokoroEngineFamily,
        ModelId: AppleWorkerConstants.FluidAudioKokoroModelId,
        ModelRepo: AppleWorkerConstants.FluidAudioKokoroModelRepo,
        PinnedRevision: AppleWorkerConstants.FluidAudioKokoroModelRevision,
        WeightsSha256: null,
        Stage: RuntimeStage.Tts,
        License: "Apache-2.0",
        CommercialAllowed: true,
        RedistributionAllowed: true,
        ProvenanceUrl: "https://huggingface.co/FluidInference/kokoro-82m-coreml-v3",
        Notes: "Kokoro-82M Core ML v3 static-bucket pipeline (Apache-2.0). Measured 326.2 ms P50 (0.0630 RTF, 0.0000 Parakeet readback WER) on M1.");

    public static readonly AppleNativeModelGovernanceSpec WhisperKit = new(
        EngineFamily: AppleWorkerConstants.WhisperKitEngineFamily,
        ModelId: AppleWorkerConstants.WhisperKitModelId,
        ModelRepo: AppleWorkerConstants.WhisperKitModelRepo,
        PinnedRevision: AppleWorkerConstants.WhisperKitDefaultQuantizedTurboVariant,
        WeightsSha256: null,
        Stage: RuntimeStage.Asr,
        License: "MIT",
        CommercialAllowed: true,
        RedistributionAllowed: true,
        ProvenanceUrl: "https://huggingface.co/argmaxinc/whisperkit-coreml",
        Notes: "Defaults to palettized 632 MB large-v3-turbo (925.7 ms P50, 0.0000 WER on M1) instead of 3.05 GB unquantized FP16 which spills off 1st-gen M1 ANE.");

    public static readonly AppleNativeModelGovernanceSpec MlxQwen3Translation = new(
        EngineFamily: AppleWorkerConstants.MlxQwen3TranslationEngineFamily,
        ModelId: AppleWorkerConstants.MlxQwen3TranslationModelId,
        ModelRepo: AppleWorkerConstants.MlxQwen3TranslationModelRepo,
        PinnedRevision: AppleWorkerConstants.MlxQwen3TranslationModelRevision,
        WeightsSha256: AppleWorkerConstants.MlxQwen3TranslationWeightsSha256,
        Stage: RuntimeStage.Translation,
        License: "Apache-2.0",
        CommercialAllowed: true,
        RedistributionAllowed: true,
        ProvenanceUrl: "https://huggingface.co/mlx-community/Qwen3-4B-Instruct-2507-4bit",
        Notes: "Pinned 4-bit MLX Qwen3-4B-Instruct-2507 on Metal GPU (1.61s warm P50 on M1; replaces headless-incompatible Apple TranslationSession over SSH/CLI).");

    public static readonly AppleNativeModelGovernanceSpec MlxQwen3Tts = new(
        EngineFamily: AppleWorkerConstants.MlxQwen3TtsEngineFamily,
        ModelId: AppleWorkerConstants.MlxQwen3TtsModelId,
        ModelRepo: AppleWorkerConstants.MlxQwen3TtsModelRepo,
        PinnedRevision: AppleWorkerConstants.MlxQwen3TtsModelRevision,
        WeightsSha256: AppleWorkerConstants.MlxQwen3TtsWeightsSha256,
        Stage: RuntimeStage.Tts,
        License: "Apache-2.0",
        CommercialAllowed: true,
        RedistributionAllowed: true,
        ProvenanceUrl: "https://huggingface.co/mlx-community/Qwen3-TTS-12Hz-0.6B-CustomVoice-8bit",
        Notes: "Pinned 8-bit MLX Qwen3-TTS 0.6B on Metal GPU (0.73 RTF batch, 401 ms TTFA streaming on 16 GiB M1; clears MLX Metal buffer cache post-request).");

    public static IReadOnlyList<AppleNativeModelGovernanceSpec> All { get; } =
    [
        FluidAudioParakeet,
        FluidAudioKokoro,
        WhisperKit,
        MlxQwen3Translation,
        MlxQwen3Tts,
    ];

    /// <summary>
    /// Normalizes WhisperKit variant aliases so bare <c>large-v3-turbo</c> / <c>default</c>
    /// maps to the ANE-qualified 632 MB palettized bundle unless <paramref name="allowUnquantizedTurbo"/> is true.
    /// </summary>
    public static string ResolveWhisperKitVariant(string? requestedVariant, bool allowUnquantizedTurbo = false)
    {
        if (string.IsNullOrWhiteSpace(requestedVariant))
        {
            return AppleWorkerConstants.WhisperKitDefaultQuantizedTurboVariant;
        }

        string trimmed = requestedVariant.Trim();
        return trimmed.ToLowerInvariant() switch
        {
            "default" or "turbo" or "large-v3-turbo" or "large-v3_turbo" or "whisper-large-v3-turbo"
                or "whisperkit-large-v3-turbo" or "openai_whisper-large-v3_turbo"
                or "openai_whisper-large-v3-v20240930_turbo" =>
                allowUnquantizedTurbo
                    ? "openai_whisper-large-v3_turbo"
                    : AppleWorkerConstants.WhisperKitDefaultQuantizedTurboVariant,
            "turbo-632mb" or "large-v3-turbo-632mb" or "whisperkit-large-v3-turbo-632mb"
                or "openai_whisper-large-v3-v20240930_turbo_632mb" =>
                AppleWorkerConstants.WhisperKitDefaultQuantizedTurboVariant,
            "turbo-954mb" or "large-v3-turbo-954mb" or "whisperkit-large-v3-turbo-954mb"
                or "openai_whisper-large-v3_turbo_954mb" =>
                AppleWorkerConstants.WhisperKitTurbo954MbVariant,
            "small" or "whisper-small" or "whisperkit-small" or "openai_whisper-small" =>
                AppleWorkerConstants.WhisperKitSmallVariant,
            "base" or "whisper-base" or "whisperkit-base" or "openai_whisper-base" =>
                AppleWorkerConstants.WhisperKitBaseVariant,
            _ => trimmed,
        };
    }

    internal static RuntimeAccelerationKind? ParsePlannedAcceleration(string? planned)
    {
        if (string.IsNullOrWhiteSpace(planned))
        {
            return null;
        }

        if (planned.Contains("ane", StringComparison.OrdinalIgnoreCase))
        {
            return RuntimeAccelerationKind.Ane;
        }

        if (planned.Contains("gpu", StringComparison.OrdinalIgnoreCase))
        {
            return RuntimeAccelerationKind.Gpu;
        }

        if (planned.Contains("cpu", StringComparison.OrdinalIgnoreCase))
        {
            return RuntimeAccelerationKind.Cpu;
        }

        return RuntimeAccelerationKind.Automatic;
    }

    internal static string MapRequestedAcceleration(RuntimeAccelerationKind? acceleration, string defaultValue = "automatic") =>
        acceleration switch
        {
            RuntimeAccelerationKind.Cpu => "cpu",
            RuntimeAccelerationKind.Gpu => "gpu",
            RuntimeAccelerationKind.Ane => "ane",
            RuntimeAccelerationKind.Npu => "ane",
            _ => defaultValue,
        };
}
