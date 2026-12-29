namespace Trackdub.Inference.Onnx.LipSynthesis;

/// <summary>LatentSync tiny Whisper features are (time,5,384), not only the final hidden state.
/// Ten adjacent 50 Hz timestamps produce 50 tokens per 25 fps video frame.</summary>
internal static class LatentSyncWhisperConditioning
{
    internal const int EncoderStates = 5;
    internal const int HiddenSize = 384;
    internal const int ContextTimestamps = 10;
    internal const int ContextTokens = ContextTimestamps * EncoderStates;

    internal static float[] SliceFrame(
        ReadOnlySpan<float> features, int timestamps, int frameIndex, double fps,
        int hiddenSize = HiddenSize)
    {
        int stride = checked(EncoderStates * hiddenSize);
        if (timestamps <= 0 || frameIndex < 0 || hiddenSize <= 0 || fps <= 0 ||
            !double.IsFinite(fps) || features.Length != checked(timestamps * stride))
            throw new ArgumentException("Invalid layered Whisper feature dimensions or video timing.");
        var result = new float[checked(ContextTimestamps * stride)];
        int center = checked((int)(frameIndex * 50d / fps));
        for (int i = 0; i < ContextTimestamps; i++)
        {
            int source = Math.Clamp(center - 4 + i, 0, timestamps - 1);
            features.Slice(source * stride, stride).CopyTo(result.AsSpan(i * stride, stride));
        }
        return result;
    }

    /// <summary>Draw installed VAE posterior moments using explicit noise for parity,
    /// applying the upstream 0.18215 latent scale. Decoder export reverses that scale.</summary>
    internal static float[] SampleVaeLatents(ReadOnlySpan<float> mean, ReadOnlySpan<float> logVariance, ReadOnlySpan<float> noise)
    {
        if (mean.IsEmpty || mean.Length != logVariance.Length || mean.Length != noise.Length)
            throw new ArgumentException("VAE posterior moments and noise must share the same shape.");
        var sample = new float[mean.Length];
        for (int i = 0; i < mean.Length; i++)
        {
            if (!float.IsFinite(mean[i]) || !float.IsFinite(logVariance[i]) || !float.IsFinite(noise[i]))
                throw new InvalidDataException("VAE posterior contains non-finite values.");
            sample[i] = (mean[i] + (MathF.Exp(Math.Clamp(logVariance[i], -30f, 20f) * 0.5f) * noise[i])) * 0.18215f;
            if (!float.IsFinite(sample[i]))
                throw new InvalidDataException("VAE posterior produced non-finite latents.");
        }
        return sample;
    }
}
