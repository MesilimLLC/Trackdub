using System.Numerics.Tensors;
using Microsoft.ML.OnnxRuntime.Tensors;
using Trackdub.Inference.Onnx;

namespace Trackdub.Inference.Onnx.ForcedAlignment;

/// <summary>
/// Converts 16 kHz mono PCM float32 audio to the log-mel spectrogram expected by
/// Qwen3-ForcedAligner, matching the parameters in its <c>preprocessor_config.json</c>:
/// 128 mel bins, a 400-sample FFT, a 160-sample hop, and 3,000 frames.
/// </summary>
internal sealed class QwenAudioFeatureExtractor
{
    private const int SampleRate = 16_000;
    private const int FftSize = 400;
    private const int HopLength = 160;
    private const int MelBins = 128;
    private const int MaxSamples = 480_000;
    private const int MaxFrames = 3_000;

    private const int FrequencyBins = 1 + (FftSize / 2);

    private readonly float[] hannWindow = QwenMelSpectrogramMath.BuildPeriodicHannWindow(FftSize);
    private readonly float[,] melFilters;
    private readonly float[][] dftCos = BuildDftBasis(FftSize, FrequencyBins, isSin: false);
    private readonly float[][] dftSin = BuildDftBasis(FftSize, FrequencyBins, isSin: true);
    private readonly SparseMelFilter[] sparseMelFilters;

    public QwenAudioFeatureExtractor()
    {
        melFilters = QwenMelSpectrogramMath.BuildMelFilterBank(SampleRate, FftSize, MelBins);
        sparseMelFilters = BuildSparseMelFilters(melFilters);
    }

    private readonly record struct SparseMelFilter(int StartBin, float[] Weights);

    /// <summary>Extracts the normalized log-mel spectrogram, padding or trimming audio to 30 seconds.</summary>
    public DenseTensor<float> Extract(ReadOnlySpan<float> inputSamples) =>
        ExtractWithMask(inputSamples).MelFeatures;

    /// <summary>
    /// Extracts the normalized log-mel spectrogram padded/trimmed to 30 seconds along with its
    /// frame-level <c>feature_attention_mask</c> (<c>1</c> for valid frames, <c>0</c> for padded tail).
    /// </summary>
    public (DenseTensor<float> MelFeatures, DenseTensor<long> FeatureAttentionMask, int ValidFrames) ExtractWithMask(
        ReadOnlySpan<float> inputSamples)
    {
        float[]? rentedPaddedOrTrimmed = null;
        float[]? rentedPaddedForStft = null;
        try
        {
            int effectiveSamples = Math.Min(inputSamples.Length, MaxSamples);
            int validFrames = Math.Clamp(1 + (effectiveSamples / HopLength), 1, MaxFrames);
            if (inputSamples.Length == 0)
            {
                validFrames = 1;
            }

            ReadOnlySpan<float> paddedOrTrimmed = PadOrTrim(inputSamples, MaxSamples, out rentedPaddedOrTrimmed);
            ReadOnlySpan<float> paddedForStft = QwenMelSpectrogramMath.ReflectPad(
                paddedOrTrimmed, FftSize / 2, out rentedPaddedForStft);
            int frameCount = Math.Min(
                MaxFrames,
                1 + ((paddedForStft.Length - FftSize) / HopLength));
            float[,] powerSpectrum = QwenMelSpectrogramMath.ComputePowerSpectrum(
                paddedForStft, frameCount, FftSize, HopLength, hannWindow);
            float[,] melSpectrum = QwenMelSpectrogramMath.ApplyMelFilters(powerSpectrum, melFilters);
            QwenMelSpectrogramMath.NormalizeLogMel(melSpectrum);

            var data = new float[MelBins * MaxFrames];
            for (int melIndex = 0; melIndex < MelBins; melIndex++)
            {
                for (int frameIndex = 0; frameIndex < MaxFrames; frameIndex++)
                {
                    data[(melIndex * MaxFrames) + frameIndex] = melSpectrum[melIndex, frameIndex];
                }
            }

            var maskData = new long[MaxFrames];
            for (int frameIndex = 0; frameIndex < validFrames; frameIndex++)
            {
                maskData[frameIndex] = 1L;
            }

            return (
                new DenseTensor<float>(data, [1, MelBins, MaxFrames]),
                new DenseTensor<long>(maskData, [1, MaxFrames]),
                validFrames);
        }
        finally
        {
            if (rentedPaddedOrTrimmed is not null)
            {
                System.Buffers.ArrayPool<float>.Shared.Return(rentedPaddedOrTrimmed);
            }

            if (rentedPaddedForStft is not null)
            {
                System.Buffers.ArrayPool<float>.Shared.Return(rentedPaddedForStft);
            }
        }
    }

    /// <summary>
    /// Computes only the valid <c>[0, ValidFrames)</c> columns of the normalized log-mel spectrogram
    /// in row-major <c>[MelBins, ValidFrames]</c> layout without padding to 30 s or invoking a
    /// non-power-of-two Bluestein FFT on padded silence.
    /// </summary>
    public (float[] Data, int ValidFrames) ExtractValidFrames(ReadOnlySpan<float> inputSamples)
    {
        int effectiveSamples = Math.Min(inputSamples.Length, MaxSamples);
        int validFrames = inputSamples.Length == 0
            ? 1
            : Math.Clamp(1 + (effectiveSamples / HopLength), 1, MaxFrames);

        var data = new float[MelBins * validFrames];
        var windowed = new float[FftSize];
        var power = new float[FrequencyBins];
        int pad = FftSize / 2;
        // Include any padded tail frames whose STFT window still overlaps real samples so
        // normalization maxValue matches ExtractWithMask's full padded spectrogram.
        int maxScanFrames = effectiveSamples == 0
            ? validFrames
            : Math.Clamp(1 + ((effectiveSamples - 1 + pad) / HopLength), validFrames, MaxFrames);
        float maxValue = float.NegativeInfinity;

        for (int frameIndex = 0; frameIndex < maxScanFrames; frameIndex++)
        {
            int frameStart = (frameIndex * HopLength) - pad;
            for (int n = 0; n < FftSize; n++)
            {
                int src = frameStart + n;
                float sample;
                if (src < 0)
                {
                    int reflected = Math.Min(-src, MaxSamples - 1);
                    sample = reflected < effectiveSamples ? inputSamples[reflected] : 0f;
                }
                else if (src >= MaxSamples)
                {
                    int reflected = Math.Max((2 * MaxSamples) - 2 - src, 0);
                    sample = reflected < effectiveSamples ? inputSamples[reflected] : 0f;
                }
                else
                {
                    sample = src < effectiveSamples ? inputSamples[src] : 0f;
                }

                windowed[n] = sample * hannWindow[n];
            }

            for (int k = 0; k < FrequencyBins; k++)
            {
                float re = TensorPrimitives.Dot(windowed, dftCos[k]);
                float im = TensorPrimitives.Dot(windowed, dftSin[k]);
                power[k] = (re * re) + (im * im);
            }

            for (int melIndex = 0; melIndex < MelBins; melIndex++)
            {
                SparseMelFilter filter = sparseMelFilters[melIndex];
                float energy = filter.Weights.Length > 0
                    ? TensorPrimitives.Dot(power.AsSpan(filter.StartBin, filter.Weights.Length), filter.Weights)
                    : 0f;
                float logValue = MathF.Log10(Math.Max(energy, 1e-10f));
                if (frameIndex < validFrames)
                {
                    data[(melIndex * validFrames) + frameIndex] = logValue;
                }

                if (logValue > maxValue)
                {
                    maxValue = logValue;
                }
            }
        }

        float minimumAllowed = maxValue - 8f;
        for (int i = 0; i < data.Length; i++)
        {
            data[i] = (Math.Max(data[i], minimumAllowed) + 4f) / 4f;
        }

        return (data, validFrames);
    }

    private static float[][] BuildDftBasis(int fftSize, int frequencyBins, bool isSin)
    {
        var table = new float[frequencyBins][];
        double scale = (2.0 * Math.PI) / fftSize;
        for (int k = 0; k < frequencyBins; k++)
        {
            var row = new float[fftSize];
            for (int n = 0; n < fftSize; n++)
            {
                double angle = scale * k * n;
                row[n] = (float)(isSin ? -Math.Sin(angle) : Math.Cos(angle));
            }

            table[k] = row;
        }

        return table;
    }

    private static SparseMelFilter[] BuildSparseMelFilters(float[,] dense)
    {
        int melBins = dense.GetLength(0);
        int freqBins = dense.GetLength(1);
        var result = new SparseMelFilter[melBins];
        for (int m = 0; m < melBins; m++)
        {
            int start = -1;
            int end = -1;
            for (int k = 0; k < freqBins; k++)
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
                result[m] = new SparseMelFilter(0, []);
                continue;
            }

            int len = end - start + 1;
            var weights = new float[len];
            for (int i = 0; i < len; i++)
            {
                weights[i] = dense[m, start + i];
            }

            result[m] = new SparseMelFilter(start, weights);
        }

        return result;
    }

    private static ReadOnlySpan<float> PadOrTrim(
        ReadOnlySpan<float> inputSamples,
        int targetLength,
        out float[]? rentedArray)
    {
        if (inputSamples.Length == targetLength)
        {
            rentedArray = null;
            return inputSamples;
        }

        rentedArray = System.Buffers.ArrayPool<float>.Shared.Rent(targetLength);
        Array.Clear(rentedArray, 0, targetLength);
        int copyLength = Math.Min(inputSamples.Length, targetLength);
        inputSamples.Slice(0, copyLength).CopyTo(rentedArray);
        return new ReadOnlySpan<float>(rentedArray, 0, targetLength);
    }
}
