using Trackdub.Domain;
using Trackdub.Inference.Runtime.ModelManifest;
using Trackdub.Inference.Runtime.Planning;

namespace Trackdub.Inference.Onnx.Runtime.Planning;

public sealed class OnnxRuntimeEngineFamilyPolicyContributor : IRuntimeEngineFamilyPolicyContributor
{
    public const string OnnxBackendId = "onnx";
    private const string WindowsRtxVariantAlias = "windows-rtx";
    private const string BundledSileroModelId = "onnx-community/silero-vad";

    public static OnnxRuntimeEngineFamilyPolicyContributor Instance { get; } = new();

    public string BackendId => OnnxBackendId;

    public int Priority => 100;

    public IReadOnlyDictionary<RuntimeStage, StageRuntimeRequirements> GetStageRequirements(
        IReadOnlyList<ExecutionProviderKind> defaultProviderOrder)
    {
        IReadOnlyList<ExecutionProviderKind> defaultOnnxStageAllowedProviders = defaultProviderOrder;
        return new Dictionary<RuntimeStage, StageRuntimeRequirements>
        {
            [RuntimeStage.Vad] = new(
                RuntimeStage.Vad,
                ModelTask.Vad,
                ["silero-vad", "silero"],
                CpuFirst(WithoutTensorRtFamilies(defaultOnnxStageAllowedProviders)),
                ["fp16", "q4f16"],
                ["int8", "quantized", "uint8", "q4"]),
            [RuntimeStage.Asr] = new(
                RuntimeStage.Asr,
                ModelTask.Asr,
                [
                    "parakeet-tdt-0.6b-v3",
                    "qwen3-asr-0.6b",
                    "qwen3-asr-balanced",
                    "qwen3-asr-1.7b",
                    "qwen3-asr-quality",
                    "whisper-tiny-onnx",
                    "whisper-tiny",
                    "whisper-tiny-local",
                    "whisper-tiny-genai",
                    "whisper-large-v3-turbo-fp16-din-onnx",
                ],
                defaultOnnxStageAllowedProviders,
                ["default", "fp16"],
                ["default", "int8", "quantized", "uint8", "q4"],
                new Dictionary<string, IReadOnlyList<ExecutionProviderKind>>(StringComparer.OrdinalIgnoreCase)
                {
                    ["qwen3-asr"] = PreferDirectMl(WithoutClassicTensorRt(defaultOnnxStageAllowedProviders)),
                    ["whisper-onnx"] = defaultOnnxStageAllowedProviders,
                    ["whisper-genai"] = GenAiProviders(defaultOnnxStageAllowedProviders),
                    ["whisper-din-onnx"] = [ExecutionProviderKind.TensorRTRtx],
                },
                AllowedEngineFamilies: ["parakeet-tdt", "qwen3-asr", "whisper-onnx", "whisper-genai", "whisper-din-onnx"]),
            [RuntimeStage.Translation] = new(
                RuntimeStage.Translation,
                ModelTask.Translation,
                ["opus-en-es", "helsinki-opus-en-es", "opus-en-fr", "opus-en-de", "opus-en-it", "opus-en-pt", "opus-es-en", "helsinki-opus-es-en", "madlad400-mt", "madlad400"],
                defaultOnnxStageAllowedProviders,
                ["trt-fp16", "int4-kv", "merged-decoder", "fp16", "gpu-int4"],
                ["int4-kv", "merged-decoder", "quantized", "int8", "fp16"],
                new Dictionary<string, IReadOnlyList<ExecutionProviderKind>>(StringComparer.OrdinalIgnoreCase)
                {
                    ["opus-mt"] = WithoutTensorRtRtx(defaultOnnxStageAllowedProviders),
                    ["madlad"] = [ExecutionProviderKind.TensorRTRtx, ExecutionProviderKind.TensorRt, .. CpuFirst(WithoutTensorRtFamilies(defaultOnnxStageAllowedProviders))],
                    ["phi-genai"] = GenAiProviders(defaultOnnxStageAllowedProviders),
                    ["qwen-genai"] = GenAiProviders(defaultOnnxStageAllowedProviders),
                    ["gemma-genai"] = GenAiProviders(defaultOnnxStageAllowedProviders),
                }),
            [RuntimeStage.Diarization] = new(
                RuntimeStage.Diarization,
                ModelTask.Diarization,
                [
                    "diar-streaming-sortformer-4spk-v2.1",
                    "sortformer-diarizer-4spk-v2.1",
                    "sortformer-4spk",
                    "nvidia-streaming-sortformer-4spk-v2.1",
                    "nemotron-3-diarization",
                    "nemotron-diarization",
                    "nemotron-diar-8spk",
                    "nvidia-nemotron-3-diarization",
                ],
                defaultOnnxStageAllowedProviders,
                ["default"],
                ["default"],
                AllowedEngineFamilies: ["sortformer", "nemotron-diarization"]),
            [RuntimeStage.Separation] = new(
                RuntimeStage.Separation,
                ModelTask.Separation,
                ["sam-audio", "spleeter"],
                defaultOnnxStageAllowedProviders,
                ["default"],
                ["default"],
                AllowedProvidersByEngineFamily: new Dictionary<string, IReadOnlyList<ExecutionProviderKind>>(StringComparer.OrdinalIgnoreCase)
                {
                    ["sam-audio"] = [ExecutionProviderKind.Cuda, ExecutionProviderKind.Cpu],
                },
                AllowedEngineFamilies: ["sam-audio", "spleeter"],
                PreferTopRankedModelUntilReady: true,
                NvidiaOnlyAutomaticEngineFamilies: ["sam-audio"]),
            [RuntimeStage.OverlapRescue] = new(
                RuntimeStage.OverlapRescue,
                ModelTask.OverlapRescue,
                ["sepformer"],
                defaultOnnxStageAllowedProviders,
                ["default"],
                ["default"],
                new Dictionary<string, IReadOnlyList<ExecutionProviderKind>>(StringComparer.OrdinalIgnoreCase)
                {
                    ["sepformer"] = TensorRtAfterDirectMlOrFallback(defaultOnnxStageAllowedProviders),
                },
                AllowedEngineFamilies: ["sepformer"]),
            [RuntimeStage.SpeechEnhancement] = new(
                RuntimeStage.SpeechEnhancement,
                ModelTask.SpeechEnhancement,
                ["deepfilternet3", "deepfilter"],
                defaultOnnxStageAllowedProviders,
                ["default"],
                ["default"],
                AllowedEngineFamilies: ["deepfilternet3"]),
            [RuntimeStage.Tts] = new(
                RuntimeStage.Tts,
                ModelTask.Tts,
                ["kokoro-onnx", "kokoro", "chatterbox-turbo-onnx", "chatterbox-turbo", "chatterbox-onnx", "chatterbox",
                    "cosyvoice-300m", "cosyvoice",
                    "qwen3-tts-0.6b-customvoice", "qwen3-tts-0.6b", "qwen3-tts", "qwen-tts",
                    "qwen3-tts-1.7b-customvoice", "qwen3-tts-1.7b",
                    "qwen3-tts-0.6b-base", "qwen3-tts-1.7b-base"],
                defaultOnnxStageAllowedProviders,
                ["int8", "q4f16", "fp16", "q4", "default", "int4"],
                ["int8", "q4", "quantized", "default"],
                new Dictionary<string, IReadOnlyList<ExecutionProviderKind>>(StringComparer.OrdinalIgnoreCase)
                {
                    ["kokoro"] = [ExecutionProviderKind.Cuda, ExecutionProviderKind.Cpu],
                    ["chatterbox"] = WithoutTensorRtFamilies(defaultOnnxStageAllowedProviders),
                    ["qwen3-tts"] = WithoutTensorRtFamilies(defaultOnnxStageAllowedProviders),
                    ["cosyvoice"] = TensorRtAfterDirectMlOrFallback(defaultOnnxStageAllowedProviders),
                },
                AllowedEngineFamilies: ["kokoro", "chatterbox", "cosyvoice", "qwen3-tts"]),
            [RuntimeStage.LipSync] = new(
                RuntimeStage.LipSync,
                ModelTask.ForcedAlignment,
                ["wav2vec2-lv60-espeak", "wav2vec2-lv60-espeak-cv-ft-onnx"],
                defaultOnnxStageAllowedProviders,
                ["default"],
                ["performance", "default"],
                AllowedEngineFamilies: ["onnx-ctc-phoneme-aligner"],
                PreferTopRankedModelUntilReady: true,
                AllowExplicitEngineFamilyOverride: false),
            [RuntimeStage.TextRefinement] = new(
                RuntimeStage.TextRefinement,
                ModelTask.TextRefinement,
                ["qwen2.5-1.5b-instruct", "qwen-polisher", "text-refiner"],
                defaultOnnxStageAllowedProviders,
                ["default", "fp16"],
                ["default", "int8", "quantized"],
                new Dictionary<string, IReadOnlyList<ExecutionProviderKind>>(StringComparer.OrdinalIgnoreCase)
                {
                    ["qwen-instruct"] = GenAiProviders(defaultOnnxStageAllowedProviders),
                    ["phi-genai"] = GenAiProviders(defaultOnnxStageAllowedProviders),
                }),
            [RuntimeStage.LipSynthesis] = new(
                RuntimeStage.LipSynthesis,
                ModelTask.LipSynthesis,
                ["latentsync-1.6", "latentsync"],
                defaultOnnxStageAllowedProviders,
                ["fp16", "default"],
                ["int8", "default"],
                AllowedProvidersByEngineFamily: new Dictionary<string, IReadOnlyList<ExecutionProviderKind>>(StringComparer.OrdinalIgnoreCase)
                {
                    ["latentsync-diffusion"] = WithoutTensorRtFamilies(defaultOnnxStageAllowedProviders),
                },
                AllowedEngineFamilies: ["latentsync-diffusion"]),
        };
    }

    public IReadOnlyList<ExecutionProviderKind>? TryAugmentAllowedProviders(
        BundledModelManifestEntry entry,
        HardwareProfile? hardwareProfile,
        ExecutionProviderKind? preferredExecutionProvider,
        IReadOnlyList<ExecutionProviderKind> currentAllowed) =>
        preferredExecutionProvider == ExecutionProviderKind.TensorRTRtx &&
        hardwareProfile?.OperatingSystem.Equals("windows", StringComparison.OrdinalIgnoreCase) == true &&
        entry.ModelId.Equals(BundledSileroModelId, StringComparison.OrdinalIgnoreCase) &&
        entry.Variants.Any(variant => variant.Alias.Equals(WindowsRtxVariantAlias, StringComparison.OrdinalIgnoreCase))
            ? [.. currentAllowed, ExecutionProviderKind.TensorRTRtx]
            : null;

    public bool ExcludeProviderForAutomaticSelection(
        BundledModelManifestEntry entry,
        ExecutionProviderKind provider,
        HardwareProfile hardwareProfile,
        ExecutionProviderKind? preferredExecutionProvider) =>
        provider == ExecutionProviderKind.TensorRTRtx &&
        preferredExecutionProvider != ExecutionProviderKind.TensorRTRtx &&
        hardwareProfile.OperatingSystem.Equals("windows", StringComparison.OrdinalIgnoreCase) &&
        ((entry.ModelId.Equals("cgus/diar_streaming_sortformer_4spk-v2.1-onnx", StringComparison.OrdinalIgnoreCase) &&
          string.Equals(entry.Sha256, "82b9c735e1cfc6b36b4ff8a994d9a0573e922d0e80a58a8553b2c58f7aff0c00", StringComparison.OrdinalIgnoreCase)) ||
         // FP32 Nemotron 3.5 ASR hits a TRT-RTX 1.8.1 Pad -> depthwise Conv bug at conv.5/Conv,
         // causing empty Spanish transcripts; route automatic Windows planning away from TensorRTRtx
         // (Cuda/DirectML/CPU fallback order).
         (entry.ModelId.Equals("tonythethompson/nemotron-3.5-asr-streaming-0.6b-onnx", StringComparison.OrdinalIgnoreCase) &&
          string.Equals(entry.Sha256, "d569fbe78b48fbb04e169d324f5d25463838ceed7b5fc3bfe209872441979bd9", StringComparison.OrdinalIgnoreCase)));

    public int GetProviderPriorityAdjustment(
        BundledModelManifestEntry entry,
        ExecutionProviderKind provider,
        HardwareProfile hardwareProfile) =>
        provider is ExecutionProviderKind.TensorRTRtx &&
        hardwareProfile.OperatingSystem.Equals("windows", StringComparison.OrdinalIgnoreCase) &&
        entry.EngineFamily.Equals("sepformer", StringComparison.OrdinalIgnoreCase)
            ? -1
            : 0;

    private static IReadOnlyList<ExecutionProviderKind> WithoutTensorRtFamilies(
        IReadOnlyList<ExecutionProviderKind> providers) =>
        [.. providers.Where(static p => p is not ExecutionProviderKind.TensorRTRtx and not ExecutionProviderKind.TensorRt)];

    private static IReadOnlyList<ExecutionProviderKind> GenAiProviders(
        IReadOnlyList<ExecutionProviderKind> providers) =>
        [.. WithoutTensorRtFamilies(providers)
            .Where(static p => p is not ExecutionProviderKind.DirectMl
                and not ExecutionProviderKind.Migraphx
                and not ExecutionProviderKind.AmdGpu
                and not ExecutionProviderKind.CoreMl)];

    private static IReadOnlyList<ExecutionProviderKind> CpuFirst(
        IReadOnlyList<ExecutionProviderKind> providers) =>
        [ExecutionProviderKind.Cpu, .. providers.Where(static p => p is not ExecutionProviderKind.Cpu)];

    private static IReadOnlyList<ExecutionProviderKind> WithoutTensorRtRtx(
        IReadOnlyList<ExecutionProviderKind> providers) =>
        [.. providers.Where(static p => p is not ExecutionProviderKind.TensorRTRtx)];

    private static IReadOnlyList<ExecutionProviderKind> WithoutClassicTensorRt(
        IReadOnlyList<ExecutionProviderKind> providers) =>
        [.. providers.Where(static p => p is not ExecutionProviderKind.TensorRt)];

    private static IReadOnlyList<ExecutionProviderKind> PreferDirectMl(
        IReadOnlyList<ExecutionProviderKind> providers) =>
        [ExecutionProviderKind.DirectMl, .. providers.Where(static p => p != ExecutionProviderKind.DirectMl)];

    private static IReadOnlyList<ExecutionProviderKind> TensorRtAfterDirectMlOrFallback(
        IReadOnlyList<ExecutionProviderKind> providers) =>
        providers.Contains(ExecutionProviderKind.DirectMl)
            ? StageRuntimeRequirementsCatalog.TensorRtAfterDirectMl(providers)
            : WithoutTensorRtFamilies(providers);
}
