using System.Security.Cryptography;
using Trackdub.Contracts.Pipeline;

namespace Trackdub.Inference.Onnx.OverlapRescue;

internal static class OverlapMouthFrames
{
    private const int SourceSize = 96;
    internal const int ModelSize = 112;
    private const int FramesPerSecond = 25;
    internal const int FrameValues = ModelSize * ModelSize;

    public static bool TryRead(OverlapRescueTarget target, int sampleCount, int sampleRate,
        out float[]? frames, out string reason)
    {
        frames = null;
        if (target.VisualTrackId is null || target.MouthFrames is not { } provided)
        {
            reason = "Target has no verified visual track or mouth crops.";
            return false;
        }

        int expected = (int)Math.Ceiling(sampleCount * (double)FramesPerSecond / sampleRate);
        if (provided.Count != expected)
        {
            reason = "Target has missing or extra mouth frames.";
            return false;
        }

        var result = new float[checked(expected * FrameValues)];
        for (int i = 0; i < expected; i++)
        {
            OverlapRescueMouthFrame frame = provided[i];
            if (!double.IsFinite(frame.TimestampSeconds) ||
                Math.Abs(frame.TimestampSeconds - (i / (double)FramesPerSecond)) > 0.01d)
            {
                reason = "Mouth frame timestamps do not cover the region at 25 fps.";
                return false;
            }

            if (string.IsNullOrWhiteSpace(frame.PixelsPath))
            {
                reason = "Mouth crop path is missing.";
                return false;
            }

            try
            {
                var info = new FileInfo(frame.PixelsPath);
                if (!info.Exists || info.Length != SourceSize * SourceSize)
                {
                    reason = "Mouth crop is absent or not 96 x 96 grayscale.";
                    return false;
                }

                byte[] bytes = File.ReadAllBytes(info.FullName);
                if (bytes.Length != SourceSize * SourceSize ||
                    !string.Equals(Convert.ToHexString(SHA256.HashData(bytes)), frame.Sha256, StringComparison.OrdinalIgnoreCase))
                {
                    reason = "Mouth crop did not match the pinned hash.";
                    return false;
                }

                ResizeAndNormalize(bytes, result.AsSpan(i * FrameValues, FrameValues));
            }
            catch (Exception ex) when (ex is ArgumentException or NotSupportedException)
            {
                reason = "Mouth crop path is invalid.";
                return false;
            }
            catch (IOException)
            {
                reason = "Mouth crop could not be read.";
                return false;
            }
            catch (UnauthorizedAccessException)
            {
                reason = "Mouth crop is inaccessible.";
                return false;
            }
        }

        frames = result;
        reason = string.Empty;
        return true;
    }

    public static float[] Window(float[] frames, int startSample, int windowSamples, int sampleRate)
    {
        int startFrame = startSample * FramesPerSecond / sampleRate;
        int frameCount = windowSamples * FramesPerSecond / sampleRate;
        int available = frames.Length / FrameValues;
        if (available == 0)
        {
            throw new ArgumentException("The frames array must contain at least one frame.", nameof(frames));
        }

        var window = new float[checked(frameCount * FrameValues)];
        for (int i = 0; i < frameCount; i++)
        {
            // Only pad beyond the measured region, where the audio input is also zero-padded.
            int source = Math.Min(startFrame + i, available - 1);
            frames.AsSpan(source * FrameValues, FrameValues).CopyTo(window.AsSpan(i * FrameValues, FrameValues));
        }

        return window;
    }

    private static void ResizeAndNormalize(byte[] source, Span<float> output)
    {
        for (int y = 0; y < ModelSize; y++)
        {
            float sy = Math.Clamp(((y + 0.5f) * SourceSize / ModelSize) - 0.5f, 0, SourceSize - 1);
            int y0 = (int)sy;
            int y1 = Math.Min(y0 + 1, SourceSize - 1);
            float dy = sy - y0;
            for (int x = 0; x < ModelSize; x++)
            {
                float sx = Math.Clamp(((x + 0.5f) * SourceSize / ModelSize) - 0.5f, 0, SourceSize - 1);
                int x0 = (int)sx;
                int x1 = Math.Min(x0 + 1, SourceSize - 1);
                float dx = sx - x0;
                float top = (source[(y0 * SourceSize) + x0] * (1f - dx)) + (source[(y0 * SourceSize) + x1] * dx);
                float bottom = (source[(y1 * SourceSize) + x0] * (1f - dx)) + (source[(y1 * SourceSize) + x1] * dx);
                output[(y * ModelSize) + x] = ((((top * (1f - dy)) + (bottom * dy)) / 255f) - 0.4161f) / 0.1688f;
            }
        }
    }
}
