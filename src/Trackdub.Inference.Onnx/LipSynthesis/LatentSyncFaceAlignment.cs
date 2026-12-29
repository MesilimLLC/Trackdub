using System.Numerics;

namespace Trackdub.Inference.Onnx.LipSynthesis;

/// <summary>Prepare a tracked face from three corresponding anchors, preserving the affine
/// mapping for inverse compositing. The caller must supply validated face/speaker tracks.
/// The canonical rectangular template follows LatentSync's eyebrow/nose layout; MediaPipe
/// landmark correspondence still requires real-video qualification.</summary>
internal static class LatentSyncFaceAlignment
{
    internal static Matrix3x2 CreateSourceToAligned(
        Vector2 imageLeftBrow, Vector2 imageRightBrow, Vector2 nose, int resolution)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(resolution);
        Vector2[] source = [imageLeftBrow, imageRightBrow, nose];
        Vector2[] target = [new(17, 20), new(58, 20), new(37.5f, 40)];
        if (source.Any(p => !float.IsFinite(p.X) || !float.IsFinite(p.Y)) ||
            imageRightBrow.X <= imageLeftBrow.X)
            throw new ArgumentException("Face anchors must be finite and ordered in image coordinates.");
        Vector2 sourceCenter = (source[0] + source[1] + source[2]) / 3;
        Vector2 targetCenter = (target[0] + target[1] + target[2]) / 3;
        float dot = 0, cross = 0, squared = 0;
        for (int i = 0; i < 3; i++)
        {
            Vector2 a = source[i] - sourceCenter;
            Vector2 b = target[i] - targetCenter;
            dot += Vector2.Dot(a, b);
            cross += (a.X * b.Y) - (a.Y * b.X);
            squared += a.LengthSquared();
        }
        if (squared < 1e-6f || !float.IsFinite(squared))
            throw new ArgumentException("Face anchors are degenerate.");
        float c = dot / squared;
        float s = cross / squared;
        var similarity = new Matrix3x2(c, s, -s, c, 0, 0);
        Vector2 translation = targetCenter - Vector2.Transform(sourceCenter, similarity);
        similarity.Translation = translation;
        Matrix3x2 affine = similarity * Matrix3x2.CreateScale(resolution / 75f, resolution / 100f);
        if (!Matrix3x2.Invert(affine, out _))
            throw new ArgumentException("Face alignment is singular.");
        return affine;
    }

    internal static (float[] Reference, float[] Masked, float[] LatentKeepMask) Prepare(
        ReadOnlySpan<byte> rgba, int sourceWidth, int sourceHeight, int resolution, int latentResolution,
        Matrix3x2 sourceToAligned, ReadOnlySpan<float> keepMask)
    {
        if (sourceWidth <= 0 || sourceHeight <= 0 || resolution <= 0 || latentResolution <= 0 ||
            rgba.Length != checked(sourceWidth * sourceHeight * 4) ||
            keepMask.Length != checked(resolution * resolution) ||
            !Matrix3x2.Invert(sourceToAligned, out Matrix3x2 alignedToSource))
            throw new ArgumentException("Invalid aligned-face image, mask or transform.");
        foreach (float value in keepMask)
        {
            if (!float.IsFinite(value) || value is < 0f or > 1f)
                throw new InvalidDataException("LatentSync keep mask contains invalid values.");
        }
        int pixels = checked(resolution * resolution);
        var reference = new float[checked(3 * pixels)];
        var masked = new float[reference.Length];
        for (int y = 0; y < resolution; y++)
            for (int x = 0; x < resolution; x++)
            {
                Vector2 source = Vector2.Transform(new Vector2(x, y), alignedToSource);
                if (!float.IsFinite(source.X) || !float.IsFinite(source.Y))
                    throw new InvalidDataException("Face crop transform produced non-finite coordinates.");
                int pixel = (y * resolution) + x;
                for (int channel = 0; channel < 3; channel++)
                {
                    float value = (SampleColor(rgba, sourceWidth, sourceHeight, source, channel) / 127.5f) - 1f;
                    int offset = (channel * pixels) + pixel;
                    reference[offset] = value;
                    masked[offset] = value * keepMask[pixel];
                }
            }

        var latentMask = new float[checked(latentResolution * latentResolution)];
        for (int y = 0; y < latentResolution; y++)
            for (int x = 0; x < latentResolution; x++)
                latentMask[(y * latentResolution) + x] = keepMask[((y * resolution / latentResolution) * resolution)
                    + (x * resolution / latentResolution)];
        return (reference, masked, latentMask);
    }

    private static float SampleColor(ReadOnlySpan<byte> rgba, int width, int height, Vector2 source, int channel)
    {
        if (source.X < -1 || source.Y < -1 || source.X >= width || source.Y >= height)
            return 127f;
        int x0 = (int)MathF.Floor(source.X);
        int y0 = (int)MathF.Floor(source.Y);
        float fx = source.X - x0;
        float fy = source.Y - y0;
        float top = (Read(rgba, width, height, x0, y0, channel) * (1f - fx))
                  + (Read(rgba, width, height, x0 + 1, y0, channel) * fx);
        float bottom = (Read(rgba, width, height, x0, y0 + 1, channel) * (1f - fx))
                     + (Read(rgba, width, height, x0 + 1, y0 + 1, channel) * fx);
        return (top * (1f - fy)) + (bottom * fy);
    }

    private static float Read(ReadOnlySpan<byte> rgba, int width, int height, int x, int y, int channel) =>
        x < 0 || y < 0 || x >= width || y >= height ? 127f : rgba[(((y * width) + x) * 4) + channel];
}
