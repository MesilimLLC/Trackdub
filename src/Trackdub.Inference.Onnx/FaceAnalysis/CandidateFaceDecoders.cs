using Trackdub.Contracts.Pipeline;
using Trackdub.Domain.LipSynthesis;

namespace Trackdub.Inference.Onnx.FaceAnalysis;

/// <summary>Decode the pinned SCRFD and YuNet graph families into source-frame boxes. No identity or landmark inference.</summary>
internal static class CandidateFaceDecoders
{
    internal sealed record YuNetDecodeProfile(
        float ScoreThreshold, float NmsThreshold, int TopK, bool UseKeypoints)
    {
        internal static YuNetDecodeProfile OpenCvYuNet { get; } = new(.9f, .3f, 5000, true);
        internal static YuNetDecodeProfile MetrikaSmall { get; } = new(.5f, .45f, 5000, false);
    }

    internal static IReadOnlyList<FaceDetectionResult> DecodeScrfd(int width, int height, int stride,
        float[] scores, float[] distances, double scaleX, double scaleY)
    {
        int columns = width / stride;
        int count = checked(columns * (height / stride) * 2);
        if (scaleX <= 0 || scaleY <= 0 || !double.IsFinite(scaleX) || !double.IsFinite(scaleY) ||
            scores.Length != count || distances.Length != count * 4)
            throw new InvalidDataException("Unexpected SCRFD output shape or scale.");
        var faces = new List<FaceDetectionResult>();
        for (int i = 0; i < count; ++i)
        {
            float score = scores[i];
            if (!float.IsFinite(score) || score < 0 || score > 1)
                throw new InvalidDataException("Invalid SCRFD score.");
            int offset = i * 4;
            if (!float.IsFinite(distances[offset]) || !float.IsFinite(distances[offset + 1]) ||
                !float.IsFinite(distances[offset + 2]) || !float.IsFinite(distances[offset + 3]))
                throw new InvalidDataException("Invalid SCRFD distance.");
            if (score < .5f) continue;
            int cell = i / 2;
            int column = cell % columns;
            int row = cell / columns;
            double x = ((double)column - distances[offset]) * stride / scaleX;
            double y = ((double)row - distances[offset + 1]) * stride / scaleY;
            double w = (distances[offset] + distances[offset + 2]) * stride / scaleX;
            double h = (distances[offset + 1] + distances[offset + 3]) * stride / scaleY;
            faces.Add(Box(x, y, w, h, score));
        }
        return faces;
    }

    internal static IReadOnlyList<FaceDetectionResult> DecodeYuNet(int width, int height, int stride,
        float[] classes, float[] objects, float[] boxes, float[] keypoints, double scaleX, double scaleY,
        YuNetDecodeProfile? profile = null)
    {
        profile ??= YuNetDecodeProfile.OpenCvYuNet;
        int columns = width / stride;
        int count = checked(columns * (height / stride));
        if (scaleX <= 0 || scaleY <= 0 || !double.IsFinite(scaleX) || !double.IsFinite(scaleY) ||
            classes.Length != count || objects.Length != count || boxes.Length != count * 4 || keypoints.Length != count * 10)
            throw new InvalidDataException("Unexpected YuNet output shape or scale.");
        var faces = new List<FaceDetectionResult>();
        for (int i = 0; i < count; ++i)
        {
            if (!float.IsFinite(classes[i]) || !float.IsFinite(objects[i]))
                throw new InvalidDataException("Invalid YuNet score.");
            double score = Math.Sqrt(Math.Clamp(classes[i], 0, 1) * Math.Clamp(objects[i], 0, 1));
            if (score < profile.ScoreThreshold) continue;
            int offset = i * 4;
            double w = Math.Exp(boxes[offset + 2]) * stride;
            double h = Math.Exp(boxes[offset + 3]) * stride;
            int column = i % columns;
            int row = i / columns;
            double x = (((double)column + boxes[offset]) * stride) - (w / 2);
            double y = (((double)row + boxes[offset + 1]) * stride) - (h / 2);
            for (int k = 0; k < 10; ++k)
                if (!float.IsFinite(keypoints[(i * 10) + k])) throw new InvalidDataException("Invalid YuNet keypoint.");
            faces.Add(Box(x / scaleX, y / scaleY, w / scaleX, h / scaleY, score));
        }
        return faces;
    }

    internal static IReadOnlyList<FaceDetectionResult> Suppress(IReadOnlyList<FaceDetectionResult> values,
        double threshold, bool scrfd, double scaleX, double scaleY)
        => Suppress(values, threshold, scrfd ? values.Count : 5000, scrfd, scaleX, scaleY);

    internal static IReadOnlyList<FaceDetectionResult> Suppress(IReadOnlyList<FaceDetectionResult> values,
        double threshold, int topK, bool scrfd, double scaleX, double scaleY)
    {
        if (topK < 0) throw new ArgumentOutOfRangeException(nameof(topK));
        var result = new List<FaceDetectionResult>();
        foreach (var face in values.OrderByDescending(x => x.Confidence).Take(topK))
        {
            if (!result.Any(other => Iou(face.PrimaryFace!, other.PrimaryFace!, scrfd, scaleX, scaleY) > threshold))
                result.Add(face);
        }
        return result;
    }

    private static FaceDetectionResult Box(double x, double y, double w, double h, double score)
    {
        if (!double.IsFinite(x) || !double.IsFinite(y) || !double.IsFinite(w) || !double.IsFinite(h) || w <= 0 || h <= 0 || Math.Abs(x) > 1e7 || Math.Abs(y) > 1e7 || w > 1e7 || h > 1e7)
            throw new InvalidDataException("Invalid confident face box.");
        return new(true, score, new FaceRegion(x, y, w, h));
    }

    private static double Iou(FaceRegion a, FaceRegion b, bool scrfd, double sx, double sy)
    {
        if (!scrfd)
        {
            a = new((int)(a.X * sx), (int)(a.Y * sy), (int)(a.Width * sx), (int)(a.Height * sy));
            b = new((int)(b.X * sx), (int)(b.Y * sy), (int)(b.Width * sx), (int)(b.Height * sy));
        }
        double edge = scrfd ? 1 : 0;
        double overlapW = Math.Max(0, Math.Min(a.X + a.Width, b.X + b.Width) - Math.Max(a.X, b.X) + edge);
        double overlapH = Math.Max(0, Math.Min(a.Y + a.Height, b.Y + b.Height) - Math.Max(a.Y, b.Y) + edge);
        double inter = overlapW * overlapH;
        double union = ((a.Width + edge) * (a.Height + edge)) + ((b.Width + edge) * (b.Height + edge)) - inter;
        return union > 0 ? inter / union : 0;
    }
}
