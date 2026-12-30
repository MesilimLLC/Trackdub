using Trackdub.Contracts.Pipeline;
using Trackdub.Inference.Runtime.Planning;

namespace Trackdub.Inference.Onnx.SamAudio;

/// <summary>
/// One mono 48 kHz sample stream to separate (the official processor's mean of all input channels),
/// with the model directory and runtime plan to run it on. The Channels array has exactly one item.
/// </summary>
internal sealed record SamAudioSeparatorRequest(
    string ModelRootPath,
    StageRuntimePlan Plan,
    float[][] Channels,
    StemSeparationPrompt? Prompt = null);

/// <summary>Mono speech target and native residual-bed samples at the model's 48 kHz, one array each.</summary>
internal sealed record SamAudioSeparation(
    float[][] Speech,
    float[][] Bed,
    int WindowCount,
    IReadOnlyDictionary<string, string>? Metadata = null);

internal interface ISamAudioSeparator
{
    Task<SamAudioSeparation> SeparateAsync(
        SamAudioSeparatorRequest request,
        IProgress<StemSeparationProgress>? progress,
        CancellationToken cancellationToken);
}
