namespace Trackdub.Inference.Onnx.SepFormer;

internal static class SourcePermutationCorrelator
{
    private const float AmbiguityThreshold = 0.05f;
    private const float MinimumMatchScore = 0.35f;

    public static (float[] Source0, float[] Source1, bool Ambiguous) AlignChunk(
        float[] source0,
        float[] source1,
        float[]? previousSource0Tail,
        float[]? previousSource1Tail,
        bool priorAmbiguity)
    {
        if (previousSource0Tail is null || previousSource1Tail is null || priorAmbiguity)
        {
            return (source0, source1, priorAmbiguity);
        }

        // Tails start at the next chunk's source-time boundary, not at an
        // arbitrary final 100ms. Scores are scale-independent signed cosine.
        float directScore = Correlation(previousSource0Tail, source0) + Correlation(previousSource1Tail, source1);
        float swappedScore = Correlation(previousSource0Tail, source1) + Correlation(previousSource1Tail, source0);
        float delta = MathF.Abs(directScore - swappedScore);
        if (delta < AmbiguityThreshold || MathF.Max(directScore, swappedScore) < MinimumMatchScore)
            return (source0, source1, true);

        return swappedScore > directScore ? (source1, source0, false) : (source0, source1, false);
    }

    public static float[] TakeTail(float[] samples, int overlapSampleCount)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(overlapSampleCount);
        return samples[^Math.Min(samples.Length, overlapSampleCount)..];
    }

    private static float Correlation(float[] left, float[] right)
    {
        int length = Math.Min(left.Length, right.Length);
        double sum = 0d, leftEnergy = 0d, rightEnergy = 0d;
        for (int i = 0; i < length; i++)
        {
            double a = left[i], b = right[i];
            if (!double.IsFinite(a) || !double.IsFinite(b))
                return 0f;
            sum += a * b;
            leftEnergy += a * a;
            rightEnergy += b * b;
        }

        return leftEnergy > 1e-12 && rightEnergy > 1e-12
            ? (float)(sum / Math.Sqrt(leftEnergy * rightEnergy))
            : 0f;
    }
}
