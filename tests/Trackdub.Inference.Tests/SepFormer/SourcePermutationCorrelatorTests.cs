using Trackdub.Inference.Onnx.SepFormer;

namespace Trackdub.Inference.Tests.SepFormer;

public sealed class SourcePermutationCorrelatorTests
{
    [Fact]
    public void AlignChunk_WithAmbiguousCorrelation_FlagsPermutationWarning()
    {
        float[] previous0 = [1f, 0f, 1f, 0f];
        float[] previous1 = [0f, 1f, 0f, 1f];
        float[] current0 = [0.5f, 0.5f, 0.5f, 0.5f];
        float[] current1 = [0.5f, 0.5f, 0.5f, 0.5f];

        (_, _, bool ambiguous) = SourcePermutationCorrelator.AlignChunk(
            current0,
            current1,
            previous0,
            previous1,
            priorAmbiguity: false);

        Assert.True(ambiguous);
    }

    [Fact]
    public void AlignChunk_WithClearSwap_SwapsSources()
    {
        float[] previous0 = [1f, 1f, 1f, 1f];
        float[] previous1 = [0f, 0f, 0f, 0f];
        float[] current0 = [0f, 0f, 0f, 0f];
        float[] current1 = [1f, 1f, 1f, 1f];

        (float[] aligned0, float[] aligned1, bool ambiguous) = SourcePermutationCorrelator.AlignChunk(
            current0,
            current1,
            previous0,
            previous1,
            priorAmbiguity: false);

        Assert.False(ambiguous);
        Assert.Equal(current1, aligned0);
        Assert.Equal(current0, aligned1);
    }
    [Fact]
    public void AlignChunk_UsesEntireCoincident500MsOverlapAtLowAmplitude()
    {
        const int overlap = 8000;
        float[] a = new float[64000], b = new float[64000];
        var random = new Random(42);
        for (int i = 56000; i < 64000; i++)
        {
            a[i] = (float)(random.NextDouble() - .5) * .01f;
            b[i] = (float)(random.NextDouble() - .5) * .01f;
        }
        float[] tailA = SourcePermutationCorrelator.TakeTail(a, overlap);
        float[] tailB = SourcePermutationCorrelator.TakeTail(b, overlap);
        Assert.Equal(overlap, tailA.Length);
        Assert.Equal(a[56000], tailA[0]);
        float[] next0 = new float[64000], next1 = new float[64000];
        for (int i = 0; i < overlap; i++)
        {
            next0[i] = 5f * tailB[i];
            next1[i] = .2f * tailA[i];
        }
        (float[] first, float[] second, bool ambiguous) = SourcePermutationCorrelator.AlignChunk(next0, next1, tailA, tailB, false);
        Assert.False(ambiguous);
        Assert.Same(next1, first);
        Assert.Same(next0, second);
    }

    [Fact]
    public void AlignChunk_UnrelatedOrSilentOverlapAbstainsAndRetainsWarning()
    {
        float[] current0 = [0f, 1f, 0f, 1f], current1 = [0f, 1f, 0f, -1f];
        float[] previous0 = [1f, 0f, 1f, 0f], previous1 = [0f, 0f, 0f, 0f];
        var result = SourcePermutationCorrelator.AlignChunk(current0, current1, previous0, previous1, false);
        Assert.True(result.Ambiguous);
        Assert.Same(current0, result.Source0);
        var next = SourcePermutationCorrelator.AlignChunk(current1, current0, current0, current1, true);
        Assert.True(next.Ambiguous);
        Assert.Same(current1, next.Source0);
    }

}
