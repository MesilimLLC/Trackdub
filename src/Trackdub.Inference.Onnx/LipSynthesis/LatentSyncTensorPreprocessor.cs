using Trackdub.Inference.Onnx.Whisper;

namespace Trackdub.Inference.Onnx.LipSynthesis;

/// <summary>
/// Converts raw video frame bytes and audio PCM to/from ONNX tensor format for LatentSync.
/// All operations are pure math — no image library dependency.
/// </summary>
internal static class LatentSyncTensorPreprocessor
{
    public const int TargetHeight = 512;
    public const int TargetWidth = 512;
    public const int LatentChannels = 4;
    public const int LatentHeight = 64; // 512 / 8
    public const int LatentWidth = 64;

    // Whisper mel parameters (must match whisper/audio.py exactly)
    private const int MelBins = 80;
    private const int MelFrames = 3000; // 30 s at 100 fps hop
    internal const int WhisperSampleRateHz = 16_000;
    internal const int WhisperWindowSamples = WhisperSampleRateHz * 30;
    internal const int WhisperFeatureHopSamples = 320;


    /// <summary>
    /// Converts raw RGBA bytes (any size) to a normalized float CHW tensor [1, 3, 512, 512] in [-1, 1].
    /// Performs nearest-neighbour resize on the way in.
    /// </summary>
    public static float[] RgbaToNormalizedTensor(ReadOnlySpan<byte> rgba, int srcWidth, int srcHeight)
    {
        float[] tensor = new float[3 * TargetHeight * TargetWidth];

        float scaleX = (float)srcWidth / TargetWidth;
        float scaleY = (float)srcHeight / TargetHeight;

        for (int y = 0; y < TargetHeight; y++)
        {
            int sy = Math.Min((int)(y * scaleY), srcHeight - 1);
            for (int x = 0; x < TargetWidth; x++)
            {
                int sx = Math.Min((int)(x * scaleX), srcWidth - 1);
                int srcIdx = ((sy * srcWidth) + sx) * 4; // RGBA

                float r = (rgba[srcIdx] / 127.5f) - 1f;
                float g = (rgba[srcIdx + 1] / 127.5f) - 1f;
                float b = (rgba[srcIdx + 2] / 127.5f) - 1f;

                int dstBase = (y * TargetWidth) + x;
                tensor[(0 * TargetHeight * TargetWidth) + dstBase] = r;
                tensor[(1 * TargetHeight * TargetWidth) + dstBase] = g;
                tensor[(2 * TargetHeight * TargetWidth) + dstBase] = b;
            }
        }

        return tensor;
    }

    /// <summary>
    /// Pastes a synthesized 512×512 RGB tensor (from VAE decode) back into a full-size RGBA frame
    /// at the given face bounding box. Allocates a new RGBA buffer of size (fullWidth × fullHeight × 4).
    /// </summary>
    public static void PasteFloatTensorIntoRgba(
        ReadOnlySpan<float> synTensor,
        Span<byte> fullFrameRgba,
        int fullWidth, int fullHeight,
        int faceX, int faceY, int faceW, int faceH)
    {
        float scaleX = (float)TargetWidth / faceW;
        float scaleY = (float)TargetHeight / faceH;

        for (int dy = 0; dy < faceH; dy++)
        {
            int sy = Math.Min((int)(dy * scaleY), TargetHeight - 1);
            for (int dx = 0; dx < faceW; dx++)
            {
                int sx = Math.Min((int)(dx * scaleX), TargetWidth - 1);

                float r = Math.Clamp((synTensor[(0 * TargetHeight * TargetWidth) + (sy * TargetWidth) + sx] + 1f) * 127.5f, 0f, 255f);
                float g = Math.Clamp((synTensor[(1 * TargetHeight * TargetWidth) + (sy * TargetWidth) + sx] + 1f) * 127.5f, 0f, 255f);
                float b = Math.Clamp((synTensor[(2 * TargetHeight * TargetWidth) + (sy * TargetWidth) + sx] + 1f) * 127.5f, 0f, 255f);

                int px = faceX + dx;
                int py = faceY + dy;
                if (px < 0 || px >= fullWidth || py < 0 || py >= fullHeight)
                {
                    continue;
                }

                int dstIdx = ((py * fullWidth) + px) * 4;
                fullFrameRgba[dstIdx] = (byte)r;
                fullFrameRgba[dstIdx + 1] = (byte)g;
                fullFrameRgba[dstIdx + 2] = (byte)b;
                fullFrameRgba[dstIdx + 3] = 255;
            }
        }
    }

    /// <summary>
    /// Computes a Whisper-compatible log-mel spectrogram from 16 kHz mono PCM.
    /// Returns float[<see cref="MelBins"/> * <see cref="MelFrames"/>] in row-major order (mel-bin outer).
    /// </summary>
    public static float[] ComputeWhisperMelSpectrogram(float[] pcm16000Hz)
    {
        ArgumentNullException.ThrowIfNull(pcm16000Hz);
        if (pcm16000Hz.Length > WhisperWindowSamples)
        {
            throw new ArgumentException(
                "Whisper mel input must be split into windows of at most 30 seconds.",
                nameof(pcm16000Hz));
        }

        // Reuse the ASR extractor's centered reflect-padding, periodic Hann and
        // Slaney-normalized filter bank. The legacy HTK/non-centered implementation
        // did not match the pretrained Whisper frontend.
        return new WhisperFeatureExtractor(MelBins).Extract(pcm16000Hz).ToArray();
    }

    internal static int GetWhisperFeatureFrameCount(int sampleCount)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(sampleCount);
        return checked((int)(((long)sampleCount + WhisperFeatureHopSamples - 1) / WhisperFeatureHopSamples));
    }

    public static (int MelBins, int MelFrames) MelShape => (MelBins, MelFrames);

}
