using System.Numerics;

namespace Trackdub.Inference.Onnx.LipSynthesis;

/// <summary>
/// Apply a decoded normalized RGB face crop using its original source-to-aligned transform.
/// The model's keep mask is white outside the synthesis region. Pixels with zero repair alpha,
/// including source alpha, remain byte-identical before codec encoding.
/// </summary>
internal static class LatentSyncFaceComposite
{
    internal static void Paste(
        Span<byte> sourceRgba, int sourceWidth, int sourceHeight,
        ReadOnlySpan<float> decodedFace, ReadOnlySpan<float> keepMask, int resolution,
        Matrix3x2 sourceToAligned)
    {
        if (sourceWidth <= 0 || sourceHeight <= 0 || resolution <= 0 ||
            sourceRgba.Length != checked(sourceWidth * sourceHeight * 4))
            throw new ArgumentException("Invalid source frame dimensions.");
        int pixels = checked(resolution * resolution);
        if (decodedFace.Length != checked(3 * pixels) || keepMask.Length != pixels)
            throw new ArgumentException("Decoded face and mask must match the aligned crop.");
        if (!float.IsFinite(sourceToAligned.M11) || !float.IsFinite(sourceToAligned.M12) ||
            !float.IsFinite(sourceToAligned.M21) || !float.IsFinite(sourceToAligned.M22) ||
            !float.IsFinite(sourceToAligned.M31) || !float.IsFinite(sourceToAligned.M32) ||
            !Matrix3x2.Invert(sourceToAligned, out Matrix3x2 alignedToSource))
            throw new ArgumentException("Face transform must be finite and invertible.", nameof(sourceToAligned));
        foreach (float value in decodedFace)
        {
            if (!float.IsFinite(value))
                throw new InvalidDataException("LatentSync decoded face contains non-finite pixels.");
        }
        foreach (float value in keepMask)
        {
            if (!float.IsFinite(value) || value is < 0f or > 1f)
                throw new InvalidDataException("LatentSync keep mask contains invalid values.");
        }

        // Bound the traversal to the inverse-transformed crop; each candidate pixel is
        // mapped back to aligned coordinates so rotations never paint the bounding rectangle.
        Vector2 corner0 = Vector2.Transform(Vector2.Zero, alignedToSource);
        Vector2 corner1 = Vector2.Transform(new Vector2(resolution - 1, 0), alignedToSource);
        Vector2 corner2 = Vector2.Transform(new Vector2(0, resolution - 1), alignedToSource);
        Vector2 corner3 = Vector2.Transform(new Vector2(resolution - 1, resolution - 1), alignedToSource);
        Vector2 min = Vector2.Min(Vector2.Min(corner0, corner1), Vector2.Min(corner2, corner3));
        Vector2 max = Vector2.Max(Vector2.Max(corner0, corner1), Vector2.Max(corner2, corner3));
        if (!float.IsFinite(min.X) || !float.IsFinite(min.Y) || !float.IsFinite(max.X) || !float.IsFinite(max.Y))
            throw new ArgumentException("Inverse face transform overflowed.", nameof(sourceToAligned));
        int left = (int)Math.Clamp(MathF.Floor(min.X), 0, sourceWidth - 1);
        int right = (int)Math.Clamp(MathF.Ceiling(max.X), 0, sourceWidth - 1);
        int top = (int)Math.Clamp(MathF.Floor(min.Y), 0, sourceHeight - 1);
        int bottom = (int)Math.Clamp(MathF.Ceiling(max.Y), 0, sourceHeight - 1);
        for (int y = top; y <= bottom; y++)
            for (int x = left; x <= right; x++)
            {
                Vector2 aligned = Vector2.Transform(new Vector2(x, y), sourceToAligned);
                if (!float.IsFinite(aligned.X) || !float.IsFinite(aligned.Y) ||
                    aligned.X < 0 || aligned.Y < 0 || aligned.X > resolution - 1 || aligned.Y > resolution - 1)
                    continue;
                float alpha = 1f - Sample(keepMask, resolution, aligned.X, aligned.Y);
                if (alpha <= 0f)
                    continue;
                int offset = ((y * sourceWidth) + x) * 4;
                for (int channel = 0; channel < 3; channel++)
                {
                    float value = Sample(decodedFace.Slice(channel * pixels, pixels), resolution, aligned.X, aligned.Y);
                    float rgb = Math.Clamp((value + 1f) * 127.5f, 0f, 255f);
                    sourceRgba[offset + channel] = (byte)MathF.Round((sourceRgba[offset + channel] * (1f - alpha)) + (rgb * alpha));
                }
            }
    }

    private static float Sample(ReadOnlySpan<float> plane, int resolution, float x, float y)
    {
        int x0 = (int)x;
        int y0 = (int)y;
        int x1 = Math.Min(x0 + 1, resolution - 1);
        int y1 = Math.Min(y0 + 1, resolution - 1);
        float dx = x - x0;
        float dy = y - y0;
        float row0 = (plane[(y0 * resolution) + x0] * (1f - dx)) + (plane[(y0 * resolution) + x1] * dx);
        float row1 = (plane[(y1 * resolution) + x0] * (1f - dx)) + (plane[(y1 * resolution) + x1] * dx);
        return (row0 * (1f - dy)) + (row1 * dy);
    }
}
