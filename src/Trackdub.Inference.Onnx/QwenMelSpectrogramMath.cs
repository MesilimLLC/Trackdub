using System.Collections.Concurrent;
using System.Numerics.Tensors;
using System.Runtime.CompilerServices;

namespace Trackdub.Inference.Onnx;

internal static class QwenMelSpectrogramMath
{
    private readonly record struct DftBasis(float[][] Cos, float[][] Sin);

    private readonly record struct SparseMelFilter(int StartBin, float[] Weights);

    private static readonly ConcurrentDictionary<int, DftBasis> DftBasisCache = new();

    // Callers reuse one filter-bank array across chunks; a weak cache keyed on that
    // reference avoids rebuilding the sparse form per call without leaking banks.
    private static readonly ConditionalWeakTable<float[,], SparseMelFilter[]> SparseFilterCache = new();
    public static float[] BuildPeriodicHannWindow(int length)
    {
        var window = new float[length];
        for (int index = 0; index < length; index++)
        {
            window[index] = (float)(0.5 - (0.5 * Math.Cos((2 * Math.PI * index) / length)));
        }

        return window;
    }

    public static float[,] BuildMelFilterBank(int sampleRate, int fftSize, int melBins)
    {
        int frequencyBins = 1 + (fftSize / 2);
        var filters = new float[melBins, frequencyBins];
        double[] fftFrequencies = Enumerable.Range(0, frequencyBins)
            .Select(index => index * (sampleRate / 2d) / (frequencyBins - 1))
            .ToArray();

        double melMin = HertzToMel(0);
        double melMax = HertzToMel(sampleRate / 2d);
        double[] melPoints = Enumerable.Range(0, melBins + 2)
            .Select(index => melMin + ((melMax - melMin) * index / (melBins + 1d)))
            .ToArray();
        double[] hzPoints = melPoints.Select(MelToHertz).ToArray();

        for (int melIndex = 0; melIndex < melBins; melIndex++)
        {
            double lower = hzPoints[melIndex];
            double center = hzPoints[melIndex + 1];
            double upper = hzPoints[melIndex + 2];
            double enorm = 2.0 / Math.Max(upper - lower, double.Epsilon);

            for (int binIndex = 0; binIndex < frequencyBins; binIndex++)
            {
                double frequency = fftFrequencies[binIndex];
                double lowerSlope = (frequency - lower) / Math.Max(center - lower, double.Epsilon);
                double upperSlope = (upper - frequency) / Math.Max(upper - center, double.Epsilon);
                double weight = Math.Max(0, Math.Min(lowerSlope, upperSlope));
                filters[melIndex, binIndex] = (float)(weight * enorm);
            }
        }

        return filters;
    }

    public static float[,] ComputePowerSpectrum(
        ReadOnlySpan<float> paddedSamples,
        int frameCount,
        int fftSize,
        int hopLength,
        float[] hannWindow)
    {
        int frequencyBins = 1 + (fftSize / 2);
        var result = new float[frequencyBins, frameCount];
        DftBasis basis = DftBasisCache.GetOrAdd(fftSize, static size => BuildDftBasis(size, 1 + (size / 2)));
        float[][] cosTable = basis.Cos;
        float[][] sinTable = basis.Sin;
        var windowed = new float[fftSize];

        for (int frameIndex = 0; frameIndex < frameCount; frameIndex++)
        {
            int sampleOffset = frameIndex * hopLength;
            bool hasSignal = false;
            for (int sampleIndex = 0; sampleIndex < fftSize; sampleIndex++)
            {
                float sample = paddedSamples[sampleOffset + sampleIndex];
                if (sample != 0f)
                {
                    hasSignal = true;
                }

                windowed[sampleIndex] = sample * hannWindow[sampleIndex];
            }

            // All-zero windows (e.g. right-padded silence tail) have zero power across every bin.
            if (!hasSignal)
            {
                continue;
            }

            for (int binIndex = 0; binIndex < frequencyBins; binIndex++)
            {
                float re = TensorPrimitives.Dot(windowed, cosTable[binIndex]);
                float im = TensorPrimitives.Dot(windowed, sinTable[binIndex]);
                result[binIndex, frameIndex] = (re * re) + (im * im);
            }
        }

        return result;
    }

    public static float[,] ApplyMelFilters(float[,] powerSpectrum, float[,] melFilters)
    {
        int melBins = melFilters.GetLength(0);
        int frequencyBins = melFilters.GetLength(1);
        int frameCount = powerSpectrum.GetLength(1);
        var melSpectrum = new float[melBins, frameCount];
        SparseMelFilter[] sparseFilters = SparseFilterCache.GetValue(melFilters, BuildSparseMelFilters);
        var framePower = new float[frequencyBins];

        for (int frameIndex = 0; frameIndex < frameCount; frameIndex++)
        {
            bool hasSignal = false;
            for (int binIndex = 0; binIndex < frequencyBins; binIndex++)
            {
                float p = powerSpectrum[binIndex, frameIndex];
                framePower[binIndex] = p;
                if (p != 0f)
                {
                    hasSignal = true;
                }
            }

            if (!hasSignal)
            {
                continue;
            }

            for (int melIndex = 0; melIndex < melBins; melIndex++)
            {
                SparseMelFilter filter = sparseFilters[melIndex];
                if (filter.Weights.Length == 0)
                {
                    continue;
                }

                melSpectrum[melIndex, frameIndex] = TensorPrimitives.Dot(
                    framePower.AsSpan(filter.StartBin, filter.Weights.Length),
                    filter.Weights);
            }
        }

        return melSpectrum;
    }

    private static DftBasis BuildDftBasis(int fftSize, int frequencyBins)
    {
        var cos = new float[frequencyBins][];
        var sin = new float[frequencyBins][];
        double scale = (2.0 * Math.PI) / fftSize;
        for (int k = 0; k < frequencyBins; k++)
        {
            var cosRow = new float[fftSize];
            var sinRow = new float[fftSize];
            for (int n = 0; n < fftSize; n++)
            {
                double angle = scale * k * n;
                cosRow[n] = (float)Math.Cos(angle);
                sinRow[n] = (float)(-Math.Sin(angle));
            }

            cos[k] = cosRow;
            sin[k] = sinRow;
        }

        return new DftBasis(cos, sin);
    }

    private static SparseMelFilter[] BuildSparseMelFilters(float[,] dense)
    {
        int melBins = dense.GetLength(0);
        int frequencyBins = dense.GetLength(1);
        var filters = new SparseMelFilter[melBins];
        for (int m = 0; m < melBins; m++)
        {
            int start = -1;
            int end = -1;
            for (int k = 0; k < frequencyBins; k++)
            {
                if (dense[m, k] != 0f)
                {
                    if (start < 0)
                    {
                        start = k;
                    }

                    end = k;
                }
            }

            if (start < 0)
            {
                filters[m] = new SparseMelFilter(0, []);
                continue;
            }

            int len = end - start + 1;
            var weights = new float[len];
            for (int i = 0; i < len; i++)
            {
                weights[i] = dense[m, start + i];
            }

            filters[m] = new SparseMelFilter(start, weights);
        }

        return filters;
    }

    public static void NormalizeLogMel(float[,] melSpectrum)
    {
        int melBins = melSpectrum.GetLength(0);
        int frameCount = melSpectrum.GetLength(1);
        float maxValue = float.NegativeInfinity;
        for (int melIndex = 0; melIndex < melBins; melIndex++)
        {
            for (int frameIndex = 0; frameIndex < frameCount; frameIndex++)
            {
                float clamped = Math.Max(melSpectrum[melIndex, frameIndex], 1e-10f);
                float logValue = MathF.Log10(clamped);
                melSpectrum[melIndex, frameIndex] = logValue;
                if (logValue > maxValue)
                {
                    maxValue = logValue;
                }
            }
        }

        float minimumAllowed = maxValue - 8f;
        for (int melIndex = 0; melIndex < melBins; melIndex++)
        {
            for (int frameIndex = 0; frameIndex < frameCount; frameIndex++)
            {
                float normalized = Math.Max(melSpectrum[melIndex, frameIndex], minimumAllowed);
                melSpectrum[melIndex, frameIndex] = (normalized + 4f) / 4f;
            }
        }
    }

    public static ReadOnlySpan<float> ReflectPad(
        ReadOnlySpan<float> samples,
        int padding,
        out float[]? rentedArray)
    {
        if (samples.Length == 0 || padding <= 0)
        {
            rentedArray = null;
            return samples;
        }

        int targetLength = samples.Length + (padding * 2);
        rentedArray = System.Buffers.ArrayPool<float>.Shared.Rent(targetLength);
        Array.Clear(rentedArray, 0, targetLength);
        for (int index = 0; index < padding; index++)
        {
            rentedArray[index] = samples[Math.Min(padding - index, samples.Length - 1)];
        }

        samples.CopyTo(new Span<float>(rentedArray, padding, samples.Length));
        for (int index = 0; index < padding; index++)
        {
            int sourceIndex = Math.Max(samples.Length - 2 - index, 0);
            rentedArray[padding + samples.Length + index] = samples[sourceIndex];
        }

        return new ReadOnlySpan<float>(rentedArray, 0, targetLength);
    }

    private static double HertzToMel(double frequencyHertz)
    {
        const double fSp = 200d / 3d;
        const double minLogHertz = 1000d;
        double minLogMel = minLogHertz / fSp;
        double logStep = Math.Log(6.4) / 27d;
        return frequencyHertz >= minLogHertz
            ? minLogMel + (Math.Log(frequencyHertz / minLogHertz) / logStep)
            : frequencyHertz / fSp;
    }

    private static double MelToHertz(double mel)
    {
        const double fSp = 200d / 3d;
        const double minLogHertz = 1000d;
        double minLogMel = minLogHertz / fSp;
        double logStep = Math.Log(6.4) / 27d;
        return mel >= minLogMel
            ? minLogHertz * Math.Exp(logStep * (mel - minLogMel))
            : mel * fSp;
    }
}
