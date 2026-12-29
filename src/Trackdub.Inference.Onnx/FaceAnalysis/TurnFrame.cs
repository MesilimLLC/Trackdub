using Trackdub.Contracts.Pipeline;

namespace Trackdub.Inference.Onnx.FaceAnalysis;

/// <summary>One decoded RGBA source frame.</summary>
internal sealed record TurnFrame(byte[] Rgba, int Width, int Height)
{
    internal bool HasValidPixels => Width > 0 && Height > 0 && (long)Width * Height <= int.MaxValue / 4 && Rgba.Length == Width * Height * 4;

    private static readonly TimeSpan SampleWindow = TimeSpan.FromSeconds(0.5);

    /// <summary>Extracts the midpoint frame, or returns null when the turn yields no usable frame.</summary>
    public static async Task<TurnFrame?> ExtractMidpointAsync(
        IVideoFrameExtractor frameExtractor,
        FaceAnalysisRequest request,
        CancellationToken cancellationToken)
    {
        TimeSpan mid = request.Start + ((request.End - request.Start) / 2);
        TimeSpan sampleEnd = (request.End - mid) < SampleWindow ? request.End : mid + SampleWindow;
        string tempDir = Path.Join(Path.GetTempPath(), Path.GetRandomFileName());
        Directory.CreateDirectory(tempDir);

        try
        {
            FrameExtractionResult extracted = await frameExtractor.ExtractTurnFramesAsync(
                request.VideoPath, mid.TotalSeconds, sampleEnd.TotalSeconds, tempDir, cancellationToken).ConfigureAwait(false);
            string framePath = Path.Join(extracted.FramesDirectory, "frame_000001.rgba");
            if (extracted.FrameCount == 0 || !File.Exists(framePath))
            {
                return null;
            }

            byte[] rgba = await File.ReadAllBytesAsync(framePath, cancellationToken).ConfigureAwait(false);
            return new TurnFrame(rgba, extracted.FrameWidth, extracted.FrameHeight);
        }
        finally
        {
            try { Directory.Delete(tempDir, recursive: true); } catch (Exception ex) when (ex is IOException or UnauthorizedAccessException) { }
        }
    }

    /// <summary>
    /// Bilinear RGB sample at a pixel-edge coordinate (0.5 is the center of the first pixel).
    /// Everything outside the frame is black, as in MediaPipe's zero-border image-to-tensor step.
    /// </summary>
    public void SampleRgb(float x, float y, Span<float> rgb)
    {
        x -= 0.5f;
        y -= 0.5f;
        int x0 = (int)MathF.Floor(x);
        int y0 = (int)MathF.Floor(y);
        float fx = x - x0;
        float fy = y - y0;
        rgb.Clear();
        Accumulate(x0, y0, (1f - fx) * (1f - fy), rgb);
        Accumulate(x0 + 1, y0, fx * (1f - fy), rgb);
        Accumulate(x0, y0 + 1, (1f - fx) * fy, rgb);
        Accumulate(x0 + 1, y0 + 1, fx * fy, rgb);
    }

    private void Accumulate(int x, int y, float weight, Span<float> rgb)
    {
        if (x < 0 || y < 0 || x >= Width || y >= Height)
        {
            return;
        }

        int index = ((y * Width) + x) * 4;
        rgb[0] += Rgba[index] * weight;
        rgb[1] += Rgba[index + 1] * weight;
        rgb[2] += Rgba[index + 2] * weight;
    }
}
