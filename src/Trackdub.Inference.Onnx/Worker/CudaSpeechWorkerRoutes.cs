using Trackdub.Domain;
using Trackdub.Inference.Onnx.CosyVoice;
using Trackdub.Inference.Onnx.NemotronDiarization;
using Trackdub.Inference.Onnx.OpusMt;
using Trackdub.Inference.Onnx.OverlapRescue;
using Trackdub.Inference.Onnx.Qwen3Tts;
using Trackdub.Inference.Onnx.Runtime.Planning;
using Trackdub.Inference.Onnx.SileroVad;
using Trackdub.Inference.Onnx.SortFormer;
using Trackdub.Inference.Runtime.Planning;

namespace Trackdub.Inference.Onnx.Worker;

internal static class CudaSpeechWorkerRoutes
{
    private static readonly (RuntimeStage Stage, string EngineFamily)[] Routes =
    [
        (RuntimeStage.Vad, SileroVadSpeechRegionDetector.EngineFamilyName),
        (RuntimeStage.Diarization, SortFormerDiarizationEngine.EngineFamilyName),
        (RuntimeStage.Diarization, NemotronDiarizationEngine.EngineFamilyName),
        (RuntimeStage.Translation, OpusMtTranslationEngine.EngineFamilyName),
        (RuntimeStage.Tts, Qwen3TtsEngine.EngineFamilyName),
        (RuntimeStage.Tts, CosyVoiceTtsEngine.EngineFamilyName),
        (RuntimeStage.OverlapRescue, Libri3MixOverlapRescueEngine.EngineFamilyName),
        (RuntimeStage.OverlapRescue, AvMossFormerOverlapRescueEngine.EngineFamilyName),
        (RuntimeStage.OverlapRescue, FalconOverlapRescueEngine.EngineFamilyName),
    ];

    public static IEnumerable<string> EngineFamilies => Routes.Select(static route => route.EngineFamily);

    public static bool Supports(RuntimeStage stage, string? engineFamily) =>
        Routes.Any(route => route.Stage == stage &&
            string.Equals(engineFamily, route.EngineFamily, StringComparison.OrdinalIgnoreCase));

    public static bool UseWorker(StageRuntimePlan plan, IInferenceWorkerClient? client) =>
        plan.ExecutionProvider == ExecutionProviderKind.Cuda
        && Supports(plan.Stage, plan.EngineFamily)
        && client is not null
        && OperatingSystem.IsWindows()
        && !CudaOrtProbe.IsCudaProviderListed();
}
