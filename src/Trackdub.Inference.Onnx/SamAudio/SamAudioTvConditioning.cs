using System.Runtime.InteropServices;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using Microsoft.ML.Tokenizers;
using Trackdub.Contracts.Pipeline;
using Trackdub.Inference.Onnx.Pool;

namespace Trackdub.Inference.Onnx.SamAudio;

internal sealed record SamAudioTvConditioning(SamAudioPrompt Text, long[] AttentionMask, double[] Timestamps, float[][] Embeddings)
{
    public const int VideoChannels = 1024;
    private const int ImageSize = 336;
    private const int TextChannels = 768;
    private const int MaxTokens = 512;

    public static SamAudioTvConditioning Load(
        string modelRoot, StemSeparationPrompt? prompt, Func<SamAudioGraph, InferenceSession> open,
        CancellationToken cancellationToken)
    {
        using FileStream stream = File.OpenRead(Path.Join(modelRoot, "tokenizer", "tokenizer.json"));
        SentencePieceTokenizer tokenizer = SentencePieceTokenizer.CreateFromTokenizerJson(stream, addBeginningOfSentence: false, addEndOfSentence: false);
        string text = prompt?.Text ?? (prompt?.Video is null ? "speech" : string.Empty);
        long[] tokens = [.. tokenizer.EncodeToIds(text).Take(MaxTokens - 1).Select(static token => (long)token), 1L];
        long[] attention = [.. Enumerable.Repeat(1L, tokens.Length)];
        float[] hidden = Run(open(SamAudioGraph.Text), cancellationToken,
            NamedOnnxValue.CreateFromTensor("input_ids", new DenseTensor<long>(tokens, [1, tokens.Length])),
            NamedOnnxValue.CreateFromTensor("attention_mask", new DenseTensor<long>(attention, [1, tokens.Length])));
        if (hidden.Length != tokens.Length * TextChannels)
        {
            throw new InvalidOperationException("Small TV returned an unexpected text embedding shape.");
        }

        StemSeparationVideoFrame[] frames = prompt?.Video?.Frames.OrderBy(static frame => frame.TimestampSeconds).ToArray() ?? [];
        if (prompt?.Video is not null && (frames.Length == 0 || frames.Any(static frame =>
            !double.IsFinite(frame.TimestampSeconds) || frame.TimestampSeconds < 0)))
        {
            throw new InvalidOperationException("Small TV requires timestamped video frames.");
        }

        float[][] embeddings = new float[frames.Length][];
        for (int index = 0; index < frames.Length; index++)
        {
            cancellationToken.ThrowIfCancellationRequested();
            byte[] bytes = File.ReadAllBytes(frames[index].PixelsPath);
            if (bytes.Length != 3 * ImageSize * ImageSize * sizeof(float))
            {
                throw new InvalidOperationException("Small TV received a masked frame with the wrong dimensions.");
            }

            float[] pixels = MemoryMarshal.Cast<byte, float>(bytes).ToArray();
            embeddings[index] = Run(open(SamAudioGraph.Vision), cancellationToken,
                NamedOnnxValue.CreateFromTensor("pixels", new DenseTensor<float>(pixels, [1, 3, ImageSize, ImageSize])));
            if (embeddings[index].Length != VideoChannels)
            {
                throw new InvalidOperationException("Small TV returned an unexpected vision embedding shape.");
            }
        }

        return new(new SamAudioPrompt(hidden, tokens.Length, TextChannels), attention,
            [.. frames.Select(static frame => frame.TimestampSeconds)], embeddings);
    }

    public float[] AlignVideo(int startSample, int frames)
    {
        float[] video = new float[VideoChannels * frames];
        if (Timestamps.Length == 0)
        {
            return video;
        }

        int nearest = 0;
        int next = NextDistinctTimestamp(nearest);
        for (int frame = 0; frame < frames; frame++)
        {
            double seconds = (startSample + ((long)frame * SamAudioModelConstants.HopLength)) / (double)SamAudioModelConstants.SampleRate;
            while (next < Timestamps.Length &&
                   Math.Abs(Timestamps[next] - seconds) < Math.Abs(Timestamps[nearest] - seconds))
            {
                nearest = next;
                next = NextDistinctTimestamp(nearest);
            }

            for (int channel = 0; channel < VideoChannels; channel++)
            {
                video[(channel * frames) + frame] = Embeddings[nearest][channel];
            }
        }

        return video;
    }

    // Keep the first embedding at a timestamp and compare it with the next distinct time.
    private int NextDistinctTimestamp(int index)
    {
        int next = index + 1;
        while (next < Timestamps.Length && Timestamps[next] == Timestamps[index])
        {
            next++;
        }

        return next;
    }

    private static float[] Run(InferenceSession session, CancellationToken cancellationToken, params NamedOnnxValue[] inputs)
    {
        using IDisposableReadOnlyCollection<DisposableNamedOnnxValue> outputs = session.RunWithRetry(inputs, cancellationToken: cancellationToken);
        return outputs.First().AsTensor<float>().ToArray();
    }
}
