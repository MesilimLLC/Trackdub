using Trackdub.Contracts.Pipeline;
using Trackdub.Domain.LipSynthesis;
using Trackdub.Domain.VisualTracking;
using Trackdub.Inference.Runtime.ModelManifest;

namespace Trackdub.Inference.Onnx.FaceAnalysis;

public sealed record ObservedMouthFrame(Guid TrackId, long Pts, byte[] Gray96, double Aperture);

/// <summary>One pinned landmark session source per analysis. Call only with the decoded display
/// frame at the observation PTS. Null is a conditioning gap, never a repeated frame.</summary>
public sealed class TrackedMouthConditioner
{
    private readonly MediaPipeFaceLandmarkProvider landmarks;

    public TrackedMouthConditioner(IFaceDetector detector, IVideoFrameExtractor extractor,
        BenchmarkModelPathResolver resolver, BundledModelManifestRegistry registry)
    {
        string path = FaceAnalysisModelPaths.RequirePinnedCompanion(registry, FaceAnalysisModelPaths.LandmarkModelId,
            FaceAnalysisModelPaths.LandmarkFileName, FaceAnalysisModelPaths.ResolveLandmarks(resolver));
        landmarks = new MediaPipeFaceLandmarkProvider(detector, extractor, () => path, null);
    }

    public async Task<ObservedMouthFrame?> MeasureAsync(VisualTrack track, int observationIndex,
        long decodedPts, byte[] rgba, int width, int height, CancellationToken cancellationToken)
    {
        cancellationToken.ThrowIfCancellationRequested();
        ArgumentNullException.ThrowIfNull(track);
        ArgumentNullException.ThrowIfNull(rgba);
        var frame = new TurnFrame(rgba, width, height);
        var point = track.Observations[observationIndex];
        if (!frame.HasValidPixels || track.Id == Guid.Empty || decodedPts != point.Pts ||
            !(point.X >= 0 && point.Y >= 0 && point.Width > 0 && point.Height > 0 &&
              point.X + point.Width <= 1 && point.Y + point.Height <= 1 && point.Confidence is >= 0 and <= 1))
        {
            throw new ArgumentException("Expected valid pixels and a matching tracked face observation.");
        }

        var box = new FaceRegion(point.X * width, point.Y * height, point.Width * width, point.Height * height);
        var face = new FaceDetectionResult(true, point.Confidence, box);
        var result = await landmarks.DetectFrameAsync(frame, face, cancellationToken).ConfigureAwait(false);
        return Crop(track.Id, decodedPts, frame, result);
    }

    internal static ObservedMouthFrame? Crop(Guid track, long pts, TurnFrame frame, FaceLandmarkResult mesh)
    {
        if (!mesh.LandmarksFound || !mesh.IsStable || mesh.MouthOccluded ||
            mesh.LandmarkPoints is not { Count: >= 468 } points)
        {
            return null;
        }

        var left = points[FaceMeshTopology.MouthCornerLeft];
        var right = points[FaceMeshTopology.MouthCornerRight];
        float cx = (left.X + right.X) / 2;
        float cy = (left.Y + right.Y) / 2;
        float width = MathF.Abs(right.X - left.X);
        float size = MathF.Round(2.2f * width);
        if (!(size >= 16 && cx > size / 2 && cy > size / 2 &&
              cx + (size / 2) < frame.Width && cy + (size / 2) < frame.Height))
        {
            return null;
        }

        float dx = points[13].X - points[14].X;
        float dy = points[13].Y - points[14].Y;
        float aperture = MathF.Sqrt((dx * dx) + (dy * dy)) / width;
        if (!float.IsFinite(aperture))
        {
            return null;
        }

        byte[] gray = new byte[96 * 96];
        Span<float> rgb = stackalloc float[3];
        for (int y = 0; y < 96; y++)
        {
            for (int x = 0; x < 96; x++)
            {
                frame.SampleRgb(cx + ((((x + .5f) / 96) - .5f) * size),
                    cy + ((((y + .5f) / 96) - .5f) * size), rgb);
                gray[(y * 96) + x] = (byte)MathF.Round((.299f * rgb[0]) + (.587f * rgb[1]) + (.114f * rgb[2]));
            }
        }

        return new(track, pts, gray, aperture);
    }
}
