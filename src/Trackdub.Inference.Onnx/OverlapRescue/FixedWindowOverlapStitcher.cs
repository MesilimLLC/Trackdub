namespace Trackdub.Inference.Onnx.OverlapRescue;

internal static class FixedWindowOverlapStitcher
{
    private static readonly int[][] Permutations =
    [
        [0, 1, 2], [0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]
    ];

    public static float[][] Run(float[] input, int windowSamples, int sampleRate, int sourceCount,
        Func<float[], int, float[][]> infer, bool alignPermutation, CancellationToken cancellationToken,
        out bool permutationWarning)
    {
        int overlap = sampleRate;
        if (windowSamples <= overlap || input.Length == 0 ||
            (alignPermutation && sourceCount != 3) || sourceCount <= 0)
        {
            throw new ArgumentException("Invalid fixed-window overlap configuration.");
        }

        float[][] result = Enumerable.Range(0, sourceCount).Select(_ => new float[input.Length]).ToArray();
        float[] weights = new float[input.Length];
        float[][]? previous = null;
        permutationWarning = false;
        for (int start = 0; ; start += windowSamples - overlap)
        {
            cancellationToken.ThrowIfCancellationRequested();
            int length = Math.Min(windowSamples, input.Length - start);
            float[] window = new float[windowSamples];
            input.AsSpan(start, length).CopyTo(window);
            float[][] pieces = infer(window, start);
            if (pieces.Length != sourceCount ||
                pieces.Any(piece => piece.Length != windowSamples || piece.Any(static sample => !float.IsFinite(sample))))
            {
                throw new InvalidOperationException("Overlap rescue graph emitted an unexpected source count, length or non-finite sample.");
            }

            if (alignPermutation && previous is not null)
            {
                (pieces, bool ambiguous) = Align(previous, pieces, windowSamples - overlap, Math.Min(length, overlap));
                permutationWarning |= ambiguous;
            }

            bool final = start + length >= input.Length;
            for (int i = 0; i < length; i++)
            {
                float weight = 1f;
                if (start > 0 && i < overlap)
                {
                    weight = (i + 1f) / (overlap + 1f);
                }

                if (!final && i >= windowSamples - overlap)
                {
                    weight = (windowSamples - i) / (overlap + 1f);
                }

                weights[start + i] += weight;
                for (int source = 0; source < sourceCount; source++)
                {
                    result[source][start + i] += pieces[source][i] * weight;
                }
            }

            if (final)
            {
                break;
            }

            previous = pieces;
        }

        for (int i = 0; i < input.Length; i++)
        {
            for (int source = 0; source < sourceCount; source++)
            {
                result[source][i] /= weights[i];
            }
        }

        return result;
    }

    internal static (float[][] Sources, bool Ambiguous) Align(float[][] previous, float[][] current, int offset, int overlap)
    {
        float[,] scores = new float[3, 3];
        for (int prior = 0; prior < 3; prior++)
        {
            for (int candidate = 0; candidate < 3; candidate++)
            {
                scores[prior, candidate] = Correlation(previous[prior].AsSpan(offset, overlap),
                    current[candidate].AsSpan(0, overlap));
            }
        }

        var ranked = Permutations
            .Select(permutation => (Permutation: permutation,
                Score: scores[0, permutation[0]] + scores[1, permutation[1]] + scores[2, permutation[2]]))
            .OrderByDescending(static item => item.Score).ToArray();
        int[] best = ranked[0].Permutation;
        bool ambiguous = ranked[0].Score - ranked[1].Score < 0.05f ||
            Enumerable.Range(0, 3).Any(index => scores[index, best[index]] < 0.3f);
        return ([current[best[0]], current[best[1]], current[best[2]]], ambiguous);
    }

    private static float Correlation(ReadOnlySpan<float> left, ReadOnlySpan<float> right)
    {
        double dot = 0d, sumLeft = 0d, sumRight = 0d, leftEnergy = 0d, rightEnergy = 0d;
        for (int i = 0; i < left.Length; i++)
        {
            dot += (double)left[i] * right[i];
            sumLeft += left[i];
            sumRight += right[i];
            leftEnergy += (double)left[i] * left[i];
            rightEnergy += (double)right[i] * right[i];
        }

        double leftCentered = leftEnergy - (sumLeft * sumLeft / left.Length);
        double rightCentered = rightEnergy - (sumRight * sumRight / left.Length);
        double denominator = Math.Sqrt(Math.Max(0d, leftCentered * rightCentered));
        return denominator > 1e-12 ? (float)((dot - (sumLeft * sumRight / left.Length)) / denominator) : 0f;
    }
}
