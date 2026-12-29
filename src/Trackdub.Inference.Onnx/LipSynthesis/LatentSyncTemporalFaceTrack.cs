using System.Numerics;
using Trackdub.Contracts.Pipeline;
using Trackdub.Domain.LipSynthesis;
using Trackdub.Inference.Onnx.FaceAnalysis;

namespace Trackdub.Inference.Onnx.LipSynthesis;

/// <summary>
/// Conservative single-face continuity and alignment for a temporal repair group.
/// The detector must reject multiple confident faces before this guard. The face mesh can
/// infer hidden landmarks, so neither this guard nor box continuity proves occlusion
/// safety, speaker identity, or permission to modify a face in a general video.
/// </summary>
internal sealed class LatentSyncTemporalFaceTrack
{
    private FaceRegion? prior;

    internal readonly record struct Observation(Matrix3x2 Transform, double IntersectionOverUnion,
        double Yaw, double Pitch, double Roll, Vector2 AlignedMouth, FaceRegion Region);

    internal bool TryAccept(FaceDetectionResult face, FaceLandmarkResult mesh, int resolution,
        ReadOnlySpan<float> keepMask, out Observation observation, out string reason, LipSynthesisOptions? options = null)
    {
        observation = default;
        reason = "Face detection or landmarks unavailable.";
        options ??= new LipSynthesisOptions();
        if (!double.IsFinite(options.MinFaceConfidence) || options.MinFaceConfidence is < 0 or > 1 ||
            !double.IsFinite(options.MaxYawDegrees) || options.MaxYawDegrees < 0 ||
            !double.IsFinite(options.MaxPitchDegrees) || options.MaxPitchDegrees < 0)
        {
            reason = "Invalid face quality limits.";
            return false;
        }
        if (!face.FaceFound || face.PrimaryFace is not { } region ||
            !double.IsFinite(face.Confidence) || face.Confidence < Math.Max(0.7, options.MinFaceConfidence) ||
            !double.IsFinite(face.EyeLineRollDegrees) || !ValidRegion(region) ||
            !mesh.LandmarksFound || !mesh.IsStable || mesh.MouthOccluded ||
            mesh.LandmarkPoints is not { Count: MediaPipeFaceLandmarkProvider.LandmarkCount } points ||
            mesh.LandmarkDepths is not { Count: MediaPipeFaceLandmarkProvider.LandmarkCount } depths ||
            points.Any(p => !float.IsFinite(p.X) || !float.IsFinite(p.Y)) ||
            depths.Any(z => !float.IsFinite(z)) || resolution is not (256 or 512) ||
            keepMask.Length != checked(resolution * resolution))
            return false;

        double overlap = prior is null ? 1 : IntersectionOverUnion(prior, region);
        if (!double.IsFinite(overlap) || overlap < 0.7)
        {
            reason = "Face track discontinuity.";
            return false;
        }

        double yaw = Slope(points, depths, FaceMeshTopology.FaceSideLeft, FaceMeshTopology.FaceSideRight);
        double pitch = Slope(points, depths, FaceMeshTopology.Chin, FaceMeshTopology.ForeheadTop);
        if (Math.Abs(yaw) > Math.Min(20, options.MaxYawDegrees) ||
            Math.Abs(pitch) > Math.Min(25, options.MaxPitchDegrees) || Math.Abs(face.EyeLineRollDegrees) > 20)
        {
            reason = "Face pose outside the provisional repair envelope.";
            return false;
        }

        // MediaPipe points are pixel-edge coordinates; alignment samples pixel centers.
        // These approximate the upstream eyebrow centers and nose center. The mapping
        // requires qualification against diverse motion and facial geometry.
        Vector2 left = Anchor(points, [70, 63, 105, 66, 107]);
        Vector2 right = Anchor(points, [336, 296, 334, 293, 300]);
        Vector2 nose = Anchor(points, [1, 2, 98, 327]);
        Matrix3x2 transform;
        try
        {
            transform = LatentSyncFaceAlignment.CreateSourceToAligned(left, right, nose, resolution);
        }
        catch (ArgumentException)
        {
            reason = "Invalid face anchors.";
            return false;
        }
        Vector2 mouth = Vector2.Transform(Anchor(points, [13, 14, 61, 291]), transform);
        if (!float.IsFinite(mouth.X) || !float.IsFinite(mouth.Y) ||
            mouth.X < 0 || mouth.X > resolution - 1 || mouth.Y < 0 || mouth.Y > resolution - 1 ||
            keepMask[((int)mouth.Y * resolution) + (int)mouth.X] is not (>= 0f and < 0.1f))
        {
            reason = "Mouth outside the model synthesis mask.";
            return false;
        }

        prior = region;
        observation = new Observation(transform, overlap, yaw, pitch, face.EyeLineRollDegrees, mouth, region);
        reason = string.Empty;
        return true;
    }

    internal static bool ValidRegion(FaceRegion r) =>
        double.IsFinite(r.X) && double.IsFinite(r.Y) && double.IsFinite(r.Width) && double.IsFinite(r.Height)
        && r.Width > 0 && r.Height > 0;

    private static Vector2 Anchor(IReadOnlyList<(float X, float Y)> points, int[] indices) =>
        new(indices.Average(i => points[i].X) - 0.5f, indices.Average(i => points[i].Y) - 0.5f);

    private static double Slope(IReadOnlyList<(float X, float Y)> points, IReadOnlyList<float> depths, int a, int b) =>
        Math.Atan2(depths[b] - depths[a], Math.Sqrt(Math.Pow(points[b].X - points[a].X, 2) +
            Math.Pow(points[b].Y - points[a].Y, 2))) * 180 / Math.PI;

    internal static double IntersectionOverUnion(FaceRegion a, FaceRegion b)
    {
        double intersection = Math.Max(0, Math.Min(a.X + a.Width, b.X + b.Width) - Math.Max(a.X, b.X)) *
            Math.Max(0, Math.Min(a.Y + a.Height, b.Y + b.Height) - Math.Max(a.Y, b.Y));
        return intersection / ((a.Width * a.Height) + (b.Width * b.Height) - intersection);
    }
}
