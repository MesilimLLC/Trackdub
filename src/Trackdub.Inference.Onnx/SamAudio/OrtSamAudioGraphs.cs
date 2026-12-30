using Trackdub.Contracts.Pipeline;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using Trackdub.Inference.Onnx.Pool;

namespace Trackdub.Inference.Onnx.SamAudio;

/// <summary>The exported SAM-Audio graphs run through ONNX Runtime sessions the caller opens on demand, one graph at a time.</summary>
internal sealed class OrtSamAudioGraphs(
    Func<SamAudioGraph, InferenceSession> open,
    SamAudioPrompt prompt,
    SamAudioTvConditioning? conditioning = null, StemSeparationTemporalPrompt? temporal = null) : ISamAudioGraphs
{
    private float[]? windowVideo;
    private SamAudioAnchorTensors? windowAnchors;
    private int windowFrames;

    public void PrepareWindow(int startSample, int frames, int windowLength)
    {
        windowVideo = conditioning?.AlignVideo(startSample, frames);
        windowAnchors = SamAudioTemporalAnchors.Align(temporal, startSample, windowLength, frames);
        windowFrames = frames;
    }

    public float[] Encode(float[] paddedWave, CancellationToken cancellationToken) =>
        RunSingle(open(SamAudioGraph.Encoder), cancellationToken, Input("wav", paddedWave, 1, 1, paddedWave.Length));

    public float[] Velocity(float time, float[] noisy, float[] features, CancellationToken cancellationToken)
    {
        int frames = noisy.Length / SamAudioModelConstants.LatentChannels;
        List<NamedOnnxValue> inputs =
        [
            Input("noisy", noisy, 1, frames, SamAudioModelConstants.LatentChannels),
            Input("features", features, 1, frames, SamAudioModelConstants.FeatureChannels),
            Input("text", prompt.Embedding, 1, prompt.Tokens, prompt.Channels),
            Input("time", [time], 1),
        ];
        if (conditioning is not null)
        {
            inputs.Add(NamedOnnxValue.CreateFromTensor("attention_mask",
                new DenseTensor<long>(conditioning.AttentionMask, [1, prompt.Tokens])));
            inputs.Add(Input("video", windowVideo ?? conditioning.AlignVideo(0, frames), 1,
                SamAudioTvConditioning.VideoChannels, frames));
        }

        InferenceSession flow = open(SamAudioGraph.Flow);
        bool hasIds = flow.InputMetadata.ContainsKey("anchor_ids");
        bool hasAlignment = flow.InputMetadata.ContainsKey("anchor_alignment");
        if (hasIds != hasAlignment || (!hasIds && temporal is not null))
        {
            throw new InvalidOperationException("Selected SAM-Audio flow graph does not support temporal anchors.");
        }
        if (hasIds)
        {
            // The anchors must describe the window being evaluated. A missing or mismatched
            // window is never silently reused from an earlier one.
            if (windowAnchors is null || windowFrames != frames)
            {
                throw new InvalidOperationException("Temporal anchors were not aligned to the current window.");
            }

            inputs.Add(NamedOnnxValue.CreateFromTensor("anchor_ids", new DenseTensor<long>(windowAnchors.Ids, [1, windowAnchors.Ids.Length])));
            inputs.Add(NamedOnnxValue.CreateFromTensor("anchor_alignment", new DenseTensor<long>(windowAnchors.Alignment, [1, frames])));
        }

        return RunSingle(flow, cancellationToken, [.. inputs]);
    }

    public (float[] Target, float[] Residual) Decode(float[] latent, int frames, float[] message, CancellationToken cancellationToken)
    {
        float[] both = RunSingle(
            open(SamAudioGraph.Decoder),
            cancellationToken,
            Input("latent", latent, 1, frames, SamAudioModelConstants.LatentChannels),
            Input("message", message, 2, SamAudioModelConstants.WatermarkBits));

        // Output is [1, 2, samples]: row 0 is the target (speech), row 1 the residual (bed).
        int samples = both.Length / 2;
        return (both.AsSpan(0, samples).ToArray(), both.AsSpan(samples, samples).ToArray());
    }

    private static NamedOnnxValue Input(string name, float[] data, params int[] dimensions) =>
        NamedOnnxValue.CreateFromTensor(name, new DenseTensor<float>(data, dimensions));

    private static float[] RunSingle(InferenceSession session, CancellationToken cancellationToken, params NamedOnnxValue[] inputs)
    {
        using IDisposableReadOnlyCollection<DisposableNamedOnnxValue> outputs = session.RunWithRetry(inputs, cancellationToken: cancellationToken);
        return outputs.First().AsTensor<float>().ToArray();
    }
}
