using System.Buffers.Binary;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using Microsoft.ML.Tokenizers;
using Trackdub.Contracts.Pipeline;
using Trackdub.Inference.Onnx.Pool;

namespace Trackdub.Inference.Onnx.SamAudio;

internal sealed record SamAudioTvConditioning(SamAudioPrompt Text, long[] AttentionMask, double[] Timestamps, float[][] Embeddings)
{
    public const int VideoChannels = 1024;
    internal const string TextOnlyDescription = "speech";
    private const string VisualDescription = "A person speaking";
    private const int ImageSize = 336;
    private const int TextChannels = 768;
    private const int MaxTokens = 512;
    // Desktop and staged masks are sampled at 4 fps. Faster timestamped prompts are also allowed.
    private const double MaxFrameIntervalSeconds = 0.25d;
    private const double TimestampToleranceSeconds = 1e-6d;

    public static SamAudioTvConditioning Load(
        string modelRoot, StemSeparationPrompt? prompt, int audioSampleCount, Func<SamAudioGraph, InferenceSession> open,
        CancellationToken cancellationToken)
    {
        StemSeparationVideoFrame[] frames = prompt?.Video?.Frames.OrderBy(static frame => frame.TimestampSeconds).ToArray() ?? [];
        if (prompt?.Video is not null)
        {
            ValidateCoverage([.. frames.Select(static frame => frame.TimestampSeconds)], audioSampleCount);
        }

        using FileStream stream = File.OpenRead(Path.Join(modelRoot, "tokenizer", "tokenizer.json"));
        SentencePieceTokenizer tokenizer = SentencePieceTokenizer.CreateFromTokenizerJson(stream, addBeginningOfSentence: false, addEndOfSentence: false);
        string text = ResolveText(prompt);
        long[] tokens = [.. tokenizer.EncodeToIds(text).Take(MaxTokens - 1).Select(static token => (long)token), 1L];
        long[] attention = [.. Enumerable.Repeat(1L, tokens.Length)];
        float[] hidden = Run(open(SamAudioGraph.Text), cancellationToken,
            NamedOnnxValue.CreateFromTensor("input_ids", new DenseTensor<long>(tokens, [1, tokens.Length])),
            NamedOnnxValue.CreateFromTensor("attention_mask", new DenseTensor<long>(attention, [1, tokens.Length])));
        if (hidden.Length != tokens.Length * TextChannels)
        {
            throw new InvalidOperationException("Small TV returned an unexpected text embedding shape.");
        }

        float[][] embeddings = new float[frames.Length][];
        for (int index = 0; index < frames.Length; index++)
        {
            cancellationToken.ThrowIfCancellationRequested();
            float[] pixels = ReadMaskedPixels(frames[index].PixelsPath);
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

    // A video prompt still benefits from a generic sound description. Callers can pass
    // an explicit empty string for a deliberate visual-only prompt, but null means the
    // caller did not choose one and must not silently become Meta's empty-description mode.
    internal static string ResolveText(StemSeparationPrompt? prompt)
    {
        if (prompt?.Text is { } text && (text.Length == 0 || !string.IsNullOrWhiteSpace(text)))
        {
            return text;
        }

        return prompt?.Video is null ? TextOnlyDescription : VisualDescription;
    }

    internal static float[] ReadMaskedPixels(string path)
    {
        byte[] bytes = File.ReadAllBytes(path);
        if (bytes.Length != 3 * ImageSize * ImageSize * sizeof(float))
        {
            throw new InvalidOperationException("Small TV received a masked frame with the wrong dimensions.");
        }

        float[] pixels = new float[bytes.Length / sizeof(float)];
        for (int i = 0; i < pixels.Length; i++)
        {
            pixels[i] = BinaryPrimitives.ReadSingleLittleEndian(bytes.AsSpan(i * sizeof(float)));
        }

        if (pixels.Any(static pixel => !float.IsFinite(pixel) || pixel is < -1f or > 1f))
        {
            throw new InvalidOperationException("Small TV requires finite normalized masked RGB pixels.");
        }

        return pixels;
    }

    internal static void ValidateCoverage(double[] timestamps, int audioSampleCount)
    {
        if (audioSampleCount <= 0 || timestamps.Length == 0 ||
            timestamps.Any(static time => !double.IsFinite(time) || time < 0) ||
            timestamps[0] > TimestampToleranceSeconds)
        {
            throw new InvalidOperationException("Small TV requires visual conditioning from the audio time origin.");
        }

        double duration = audioSampleCount / (double)SamAudioModelConstants.SampleRate;
        for (int i = 1; i < timestamps.Length; i++)
        {
            if (timestamps[i] < timestamps[i - 1] ||
                timestamps[i] - timestamps[i - 1] > MaxFrameIntervalSeconds + TimestampToleranceSeconds)
            {
                throw new InvalidOperationException("Small TV visual conditioning has a gap; restore missing target frames before separation.");
            }
        }

        // The final 4 fps frame covers the final partial interval, not an unlimited hold.
        if (timestamps[^1] + MaxFrameIntervalSeconds + TimestampToleranceSeconds < duration ||
            timestamps[^1] >= duration)
        {
            throw new InvalidOperationException("Small TV visual conditioning does not cover the audio duration.");
        }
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
            double seconds = (startSample + ((double)frame * SamAudioModelConstants.HopLength)) / SamAudioModelConstants.SampleRate;
            while (next < Timestamps.Length &&
                   Math.Abs(Timestamps[next] - seconds) < Math.Abs(Timestamps[nearest] - seconds))
            {
                nearest = next;
                next = NextDistinctTimestamp(nearest);
            }

            if (Math.Abs(Timestamps[nearest] - seconds) > MaxFrameIntervalSeconds + TimestampToleranceSeconds)
            {
                throw new InvalidOperationException("Small TV cannot substitute a stale or future target frame.");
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
