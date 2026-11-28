using System.Numerics;
using System.Numerics.Tensors;
using BenchmarkDotNet.Attributes;

namespace Trackdub.Benchmarks.Micro;

/// <summary>
/// Measures the WSOLA cross-correlation search kernel from
/// Trackdub.Media/Stretch/WsolaPhonemeStretchService.cs with production parameters at 48 kHz
/// (window 960, output hop 480, correlation length 240, search delta 192 = 385 candidates per
/// frame). The scalar benchmark copies the production loop verbatim, including its per-sample
/// bounds checks and double accumulation. The variants isolate the bounds-check cost, manual
/// Vector&lt;float&gt; SIMD, and TensorPrimitives.Dot so the production decision can compare
/// each step rather than a single before/after number.
/// </summary>
[BenchmarkCategory("Audio")]
[MemoryDiagnoser]
public class WsolaCorrelationBenchmarks
{
    private const int CorrelationLength = 240;
    private const int SearchMin = 96;
    private const int SearchMax = 480;

    private float[] source = null!;
    private float[] outputSoFar = null!;
    private int outputPos;

    [GlobalSetup]
    public void Setup()
    {
        // One second of a voice-like periodic-plus-noise signal so the correlation has
        // realistic structure rather than a trivial constant maximum.
        var random = new Random(42);
        source = new float[48000];
        for (int i = 0; i < source.Length; i++)
        {
            source[i] = (0.4f * MathF.Sin(2f * MathF.PI * 220f * i / 48000f))
                + (0.1f * MathF.Sin(2f * MathF.PI * 440f * i / 48000f))
                + (0.02f * (float)(random.NextDouble() - 0.5d));
        }

        outputSoFar = new float[48000 + 960];
        for (int i = 0; i < outputSoFar.Length; i++)
        {
            outputSoFar[i] = (0.4f * MathF.Sin(2f * MathF.PI * 220f * i / 48000f))
                + (0.02f * (float)(random.NextDouble() - 0.5d));
        }

        outputPos = 24000;
    }

    [Benchmark(Baseline = true)]
    public int SearchScalarProduction()
    {
        int outStart = outputPos - CorrelationLength;
        int bestPos = SearchMin;
        double bestCorr = double.MinValue;

        for (int candidate = SearchMin; candidate <= SearchMax; candidate++)
        {
            double corr = 0.0;
            for (int n = 0; n < CorrelationLength; n++)
            {
                int outIdx = outStart + n;
                if (outIdx < 0 || outIdx >= outputSoFar.Length)
                    continue;

                int srcIdx = candidate + n;
                if (srcIdx >= source.Length)
                    break;

                corr += (double)outputSoFar[outIdx] * source[srcIdx];
            }

            if (corr > bestCorr)
            {
                bestCorr = corr;
                bestPos = candidate;
            }
        }

        return bestPos;
    }

    [Benchmark]
    public int SearchScalarFloatNoBoundsCheck()
    {
        ReadOnlySpan<float> outSpan = outputSoFar.AsSpan(outputPos - CorrelationLength, CorrelationLength);
        int bestPos = SearchMin;
        float bestCorr = float.MinValue;

        for (int candidate = SearchMin; candidate <= SearchMax; candidate++)
        {
            ReadOnlySpan<float> srcSpan = source.AsSpan(candidate, CorrelationLength);
            float corr = 0f;
            for (int n = 0; n < CorrelationLength; n++)
            {
                corr += outSpan[n] * srcSpan[n];
            }

            if (corr > bestCorr)
            {
                bestCorr = corr;
                bestPos = candidate;
            }
        }

        return bestPos;
    }

    [Benchmark]
    public int SearchVectorManual()
    {
        ReadOnlySpan<float> outSpan = outputSoFar.AsSpan(outputPos - CorrelationLength, CorrelationLength);
        int bestPos = SearchMin;
        float bestCorr = float.MinValue;
        int vectorLength = Vector<float>.Count;

        for (int candidate = SearchMin; candidate <= SearchMax; candidate++)
        {
            ReadOnlySpan<float> srcSpan = source.AsSpan(candidate, CorrelationLength);
            var acc = Vector<float>.Zero;
            int n = 0;
            for (; n + vectorLength <= CorrelationLength; n += vectorLength)
            {
                acc += new Vector<float>(outSpan.Slice(n, vectorLength))
                    * new Vector<float>(srcSpan.Slice(n, vectorLength));
            }

            float corr = Vector.Sum(acc);
            for (; n < CorrelationLength; n++)
            {
                corr += outSpan[n] * srcSpan[n];
            }

            if (corr > bestCorr)
            {
                bestCorr = corr;
                bestPos = candidate;
            }
        }

        return bestPos;
    }

    [Benchmark]
    public int SearchTensorPrimitives()
    {
        ReadOnlySpan<float> outSpan = outputSoFar.AsSpan(outputPos - CorrelationLength, CorrelationLength);
        int bestPos = SearchMin;
        float bestCorr = float.MinValue;

        for (int candidate = SearchMin; candidate <= SearchMax; candidate++)
        {
            float corr = TensorPrimitives.Dot(outSpan, source.AsSpan(candidate, CorrelationLength));
            if (corr > bestCorr)
            {
                bestCorr = corr;
                bestPos = candidate;
            }
        }

        return bestPos;
    }
}
