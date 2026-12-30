using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;

namespace Trackdub.Inference.Onnx.SamAudio;

/// <summary>Valid inputs for a warmup smoke run of the flow graph, which the generic one-input separation smoke cannot build.</summary>
internal static class SamAudioSmokeInputs
{
    private const int Frames = 4;
    private const int PromptTokens = 2;
    private const int PromptChannels = 768;

    private static readonly string[] FlowInputNames = ["noisy", "features", "text", "time"];
    private static readonly string[] TvFlowInputNames = [.. FlowInputNames, "attention_mask", "video"];

    /// <summary>True for the SAM-Audio flow graph, recognised by its four named inputs.</summary>
    public static bool Matches(InferenceSession session) =>
        new HashSet<string>(FlowInputNames, StringComparer.Ordinal).SetEquals(session.InputMetadata.Keys) ||
                new HashSet<string>(TvFlowInputNames, StringComparer.Ordinal).SetEquals(session.InputMetadata.Keys) ||
        new HashSet<string>([.. FlowInputNames, "anchor_ids", "anchor_alignment"], StringComparer.Ordinal).SetEquals(session.InputMetadata.Keys) ||
        new HashSet<string>([.. TvFlowInputNames, "anchor_ids", "anchor_alignment"], StringComparer.Ordinal).SetEquals(session.InputMetadata.Keys);

    public static NamedOnnxValue[] Create(InferenceSession? session = null)
    {
        NamedOnnxValue[] inputs =
        [
            Zeros("noisy", 1, Frames, SamAudioModelConstants.LatentChannels),
            Zeros("features", 1, Frames, SamAudioModelConstants.FeatureChannels),
            Zeros("text", 1, PromptTokens, PromptChannels),
            Zeros("time", 1),
        ];
        inputs = session?.InputMetadata.ContainsKey("video") == true
            ? [.. inputs,
                NamedOnnxValue.CreateFromTensor("attention_mask", new DenseTensor<long>(new long[] { 1, 1 }, [1, PromptTokens])),
                Zeros("video", 1, SamAudioTvConditioning.VideoChannels, Frames)]
            : inputs;
        return session?.InputMetadata.ContainsKey("anchor_ids") == true
            ? [.. inputs,
                NamedOnnxValue.CreateFromTensor("anchor_ids", new DenseTensor<long>(new long[] { 0, 3 }, [1, 2])),
                NamedOnnxValue.CreateFromTensor("anchor_alignment", new DenseTensor<long>(new long[Frames], [1, Frames]))]
            : inputs;
    }

    private static NamedOnnxValue Zeros(string name, params int[] dimensions) =>
        NamedOnnxValue.CreateFromTensor(name, new DenseTensor<float>(new float[dimensions.Aggregate(1, (a, b) => a * b)], dimensions));
}
