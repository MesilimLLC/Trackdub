using System.Numerics;
using System.Security.Cryptography;
using Trackdub.Contracts.Pipeline;
using Trackdub.Domain.LipSynthesis;
using Trackdub.Inference.Onnx.FaceAnalysis;

namespace Trackdub.Inference.Onnx.LipSynthesis;

/// <summary>
/// Manually selected target only. Does not infer speaker identity. Rejects stale
/// approval, ambiguous tracks and obvious cuts; these geometric and image
/// continuity checks cannot prove identity or detect every occlusion or cut.
/// </summary>
internal sealed class LatentSyncApprovedFaceTrack
{
    private FaceRegion? previous;
    private float[]? previousImage;

    internal static bool TryResolveAnchor(LipSynthesisFaceAnchor anchor, TurnFrame frame, out FaceRegion region)
    {
        region = new FaceRegion(0, 0, 0, 0);
        if (!frame.HasValidPixels || !double.IsFinite(anchor.X) || !double.IsFinite(anchor.Y) ||
            !double.IsFinite(anchor.Width) || !double.IsFinite(anchor.Height) ||
            anchor.X < 0 || anchor.Y < 0 || anchor.Width <= 0 || anchor.Height <= 0 ||
            anchor.X + anchor.Width > 1 || anchor.Y + anchor.Height > 1 ||
            !string.Equals(anchor.FirstFrameSha256, Convert.ToHexString(SHA256.HashData(frame.Rgba)),
                StringComparison.OrdinalIgnoreCase))
            return false;
        region = new FaceRegion(anchor.X * frame.Width, anchor.Y * frame.Height,
            anchor.Width * frame.Width, anchor.Height * frame.Height);
        return true;
    }

    internal bool TrySelect(TurnFrame frame, IReadOnlyList<FaceDetectionResult> candidates,
        LipSynthesisFaceAnchor anchor, out FaceDetectionResult selected, out string reason)
    {
        selected = new FaceDetectionResult(false, 0, null);
        FaceRegion reference;
        if (previous is null)
        {
            if (!TryResolveAnchor(anchor, frame, out reference))
            {
                reason = "Approved face anchor does not match first decoded frame.";
                return false;
            }
        }
        else
        {
            reference = previous;
        }

        if (!TryMatch(reference, candidates, previous is null ? 0.55 : 0.7, out selected, out reason))
            return false;
        FaceRegion target = selected.PrimaryFace!;
        if (target.X < 0 || target.Y < 0 || target.X + target.Width > frame.Width ||
            target.Y + target.Height > frame.Height)
        {
            reason = "Approved face target is partly outside the decoded frame.";
            return false;
        }

        // A coarse scene-change guard, in addition to box and landmark checks.
        // A visually similar jump can evade it; release qualification stays closed.
        float[] sample = SampleImage(frame);
        if (previousImage is not null && MeanDifference(previousImage, sample) > 45)
        {
            reason = "Abrupt image discontinuity in approved face track.";
            return false;
        }
        previousImage = sample;
        previous = selected.PrimaryFace;
        reason = string.Empty;
        return true;
    }

    internal static bool TryMatch(FaceRegion reference, IReadOnlyList<FaceDetectionResult> candidates,
        double minimumOverlap, out FaceDetectionResult selected) =>
        TryMatch(reference, candidates, minimumOverlap, out selected, out _);

    private static bool TryMatch(FaceRegion reference, IReadOnlyList<FaceDetectionResult> candidates,
        double minimumOverlap, out FaceDetectionResult selected, out string reason)
    {
        selected = new FaceDetectionResult(false, 0, null);
        reason = "Approved face target missing or invalid.";
        if (!LatentSyncTemporalFaceTrack.ValidRegion(reference) ||
            candidates.Any(d => !d.FaceFound || d.PrimaryFace is not { } box ||
                !LatentSyncTemporalFaceTrack.ValidRegion(box) || !double.IsFinite(d.Confidence)))
            return false;

        // Every plausible rival must be considered, not just the highest-confidence box.
        var matches = candidates.Where(d => d.FaceFound && d.PrimaryFace is { } box &&
                LatentSyncTemporalFaceTrack.ValidRegion(box) && double.IsFinite(d.Confidence))
            .Select(d => (Face: d, Overlap: LatentSyncTemporalFaceTrack.IntersectionOverUnion(reference, d.PrimaryFace!)))
            .OrderByDescending(d => d.Overlap).ToArray();
        if (matches.Length == 0)
            return false;
        if (!double.IsFinite(matches[0].Overlap) || matches[0].Overlap < minimumOverlap)
        {
            reason = FormattableString.Invariant($"Approved face overlap {matches[0].Overlap:F3} below {minimumOverlap:F2}.");
            return false;
        }
        if (matches[0].Face.Confidence < 0.7)
        {
            reason = FormattableString.Invariant($"Approved face confidence {matches[0].Face.Confidence:F3} below 0.70.");
            return false;
        }
        if (matches.Length > 1 && (matches[1].Overlap >= 0.3 || matches[0].Overlap - matches[1].Overlap < 0.25))
        {
            reason = "Multiple plausible detections in approved face track.";
            return false;
        }
        selected = matches[0].Face;
        reason = string.Empty;
        return true;
    }

    /// <summary>Reject if any other detected face, expanded by 10%, can intersect
    /// a potentially editable mask pixel (including bilinear-neighbor margin).</summary>
    internal static bool OtherFacesProtected(IReadOnlyList<FaceDetectionResult> candidates,
        FaceDetectionResult selected, Matrix3x2 sourceToAligned, int resolution, ReadOnlySpan<float> mask)
    {
        foreach (var candidate in candidates)
        {
            if (ReferenceEquals(candidate, selected))
                continue;
            if (candidate.PrimaryFace is not { } box || !LatentSyncTemporalFaceTrack.ValidRegion(box))
                return false;
            float l = (float)(box.X - box.Width * 0.1), r = (float)(box.X + box.Width * 1.1);
            float t = (float)(box.Y - box.Height * 0.1), b = (float)(box.Y + box.Height * 1.1);
            Vector2[] corners = [Vector2.Transform(new(l, t), sourceToAligned),
                Vector2.Transform(new(r, t), sourceToAligned), Vector2.Transform(new(l, b), sourceToAligned),
                Vector2.Transform(new(r, b), sourceToAligned)];
            if (corners.Any(v => !float.IsFinite(v.X) || !float.IsFinite(v.Y)))
                return false;
            float minX = corners.Min(v => v.X) - 1, minY = corners.Min(v => v.Y) - 1;
            float maxX = corners.Max(v => v.X) + 1, maxY = corners.Max(v => v.Y) + 1;
            if (maxX < 0 || maxY < 0 || minX >= resolution || minY >= resolution)
                continue;
            int x0 = (int)MathF.Max(0, MathF.Floor(minX)), y0 = (int)MathF.Max(0, MathF.Floor(minY));
            int x1 = (int)MathF.Min(resolution - 1, MathF.Ceiling(maxX)), y1 = (int)MathF.Min(resolution - 1, MathF.Ceiling(maxY));
            for (int y = y0; y <= y1; y++)
                for (int x = x0; x <= x1; x++)
                    if (mask[y * resolution + x] < 1f)
                        return false;
        }
        return true;
    }

    private static float[] SampleImage(TurnFrame frame)
    {
        const int size = 16;
        float[] sample = new float[size * size * 3];
        for (int y = 0; y < size; y++)
            for (int x = 0; x < size; x++)
                frame.SampleRgb((x + 0.5f) * frame.Width / size, (y + 0.5f) * frame.Height / size,
                    sample.AsSpan((y * size + x) * 3, 3));
        return sample;
    }

    private static double MeanDifference(float[] first, float[] second) =>
        first.Zip(second, (a, b) => Math.Abs(a - b)).Average();
}
