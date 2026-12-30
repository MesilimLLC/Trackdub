using System.Numerics;
using MathNet.Numerics.IntegralTransforms;

namespace Trackdub.Inference.Onnx.ActiveSpeaking;

/// <summary>Developer feature profile for TalkNet: PCM16 at 16 kHz, true 25 fps source-aligned faces.
/// The final incomplete audio/visual group remains unscored; never repeat an image or fabricate audio.
/// This extractor does not detect speakers, authorize an edit or enable a model.</summary>
internal static class TalkNetMfccExtractor
{
    private const int SampleRate = 16000;
    private const int AudioSamplesPerVideoFrame = 640;
    private const int Window = 400;
    private const int Hop = 160;
    private const int FftSize = 512;
    private const int FrequencyBins = (FftSize / 2) + 1;
    private const int FilterCount = 26;
    internal const int CoefficientCount = 13;
    private const int MaximumVideoFrames = 2500;
    private const double PreEmphasis = 0.97;
    private const double MachineEpsilon = 2.220446049250313e-16;

    private static readonly double[,] filters = BuildFilters();
    private static readonly double[,] dct = BuildDct();

    internal static TalkNetMfccBatch Extract(ReadOnlySpan<short> pcm16, int faceFrames,
        CancellationToken cancellationToken = default)
    {
        if (faceFrames is < 2 or > MaximumVideoFrames ||
            pcm16.Length != faceFrames * AudioSamplesPerVideoFrame)
        {
            throw new ArgumentException("Exact 16 kHz mono PCM16 and bounded 25 fps face-frame duration are required.");
        }

        int rawFrames = 1 + ((pcm16.Length - Window + Hop - 1) / Hop);
        int usableVideoFrames = Math.Min(faceFrames, rawFrames / 4);
        int audioFrames = usableVideoFrames * 4;
        float[] values = new float[checked(audioFrames * CoefficientCount)];
        var spectrum = new Complex[FftSize];
        var power = new double[FrequencyBins];
        var logBands = new double[FilterCount];
        for (int frame = 0; frame < audioFrames; frame++)
        {
            cancellationToken.ThrowIfCancellationRequested();
            Array.Clear(spectrum);
            int offset = frame * Hop;
            for (int i = 0; i < Window; i++)
            {
                int index = offset + i;
                if (index >= pcm16.Length)
                {
                    break;
                }
                double sample = index == 0 ? pcm16[0] : pcm16[index] - (PreEmphasis * pcm16[index - 1]);
                spectrum[i] = new Complex(sample, 0);
            }

            // Rectangular analysis window, FFT size 512, one-sided unscaled DFT / N power.
            Fourier.Forward(spectrum, FourierOptions.Matlab);
            double energy = 0;
            for (int bin = 0; bin < FrequencyBins; bin++)
            {
                double magnitude = spectrum[bin].Magnitude;
                power[bin] = magnitude * magnitude / FftSize;
                energy += power[bin];
            }

            for (int band = 0; band < FilterCount; band++)
            {
                double sum = 0;
                for (int bin = 0; bin < FrequencyBins; bin++)
                {
                    sum += power[bin] * filters[band, bin];
                }
                logBands[band] = Math.Log(sum > 0 ? sum : MachineEpsilon);
            }

            int row = frame * CoefficientCount;
            // Append log-energy in coefficient zero (python_speech_features MFCC default).
            values[row] = (float)Math.Log(energy > 0 ? energy : MachineEpsilon);
            for (int coeff = 1; coeff < CoefficientCount; coeff++)
            {
                double sum = 0;
                for (int band = 0; band < FilterCount; band++)
                {
                    sum += logBands[band] * dct[coeff, band];
                }
                double lifter = 1 + (11 * Math.Sin(Math.PI * coeff / 22));
                values[row + coeff] = (float)(sum * lifter);
            }
        }
        return new(values, audioFrames, usableVideoFrames, faceFrames - usableVideoFrames);
    }

    private static double[,] BuildFilters()
    {
        var result = new double[FilterCount, FrequencyBins];
        var bins = new int[FilterCount + 2];
        double highMel = 2595 * Math.Log10(1 + ((SampleRate / 2.0) / 700));
        for (int i = 0; i < bins.Length; i++)
        {
            double mel = highMel * i / (bins.Length - 1);
            double hz = 700 * (Math.Pow(10, mel / 2595) - 1);
            bins[i] = (int)Math.Floor((FftSize + 1) * hz / SampleRate);
        }
        for (int i = 0; i < FilterCount; i++)
        {
            int left = bins[i], mid = bins[i + 1], right = bins[i + 2];
            if (mid > left)
            {
                for (int k = left; k < mid; k++)
                {
                    result[i, k] = (double)(k - left) / (mid - left);
                }
            }
            if (right > mid)
            {
                for (int k = mid; k < right; k++)
                {
                    result[i, k] = (double)(right - k) / (right - mid);
                }
            }
        }
        return result;
    }

    private static double[,] BuildDct()
    {
        var result = new double[CoefficientCount, FilterCount];
        for (int k = 0; k < CoefficientCount; k++)
        {
            double scale = Math.Sqrt((k == 0 ? 1.0 : 2.0) / FilterCount);
            for (int band = 0; band < FilterCount; band++)
            {
                result[k, band] = scale * Math.Cos(Math.PI * k * ((2.0 * band) + 1.0) / (2.0 * FilterCount));
            }
        }
        return result;
    }
}

/// <summary>Row-major MFCC features. UnscoredTrailingVideoFrames must not be treated as inactivity.</summary>
internal sealed record TalkNetMfccBatch(float[] Values, int AudioFrames, int UsableVideoFrames,
    int UnscoredTrailingVideoFrames);
