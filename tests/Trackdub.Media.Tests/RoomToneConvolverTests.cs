using Trackdub.Media.Mixing;

namespace Trackdub.Media.Tests;

public sealed class RoomToneConvolverTests
{
    [Fact]
    public void TryApply_returns_non_null_for_sufficient_non_silent_preroll()
    {
        float[] input = CreateSineWave(length: 1000);
        float[] preRoll = CreateSineWave(length: 512);

        float[]? result = RoomToneConvolver.TryApply(input, preRoll);

        Assert.NotNull(result);
    }

    [Fact]
    public void TryApply_output_length_equals_input_length()
    {
        float[] input = CreateSineWave(length: 2000);
        float[] preRoll = CreateSineWave(length: 512);

        float[]? result = RoomToneConvolver.TryApply(input, preRoll);

        Assert.NotNull(result);
        Assert.Equal(input.Length, result!.Length);
    }

    [Fact]
    public void TryApply_output_differs_from_dry_input()
    {
        float[] input = CreateSineWave(length: 1000, frequencyMultiplier: 1f);
        float[] preRoll = CreateSineWave(length: 512, frequencyMultiplier: 7f);

        float[]? result = RoomToneConvolver.TryApply(input, preRoll);

        Assert.NotNull(result);
        bool anyDifference = result!.Zip(input).Any(pair => Math.Abs(pair.First - pair.Second) > 1e-6f);
        Assert.True(anyDifference, "Expected wet convolution to produce output different from dry input.");
    }

    [Fact]
    public void TryApply_returns_null_when_preroll_below_minimum_length()
    {
        float[] input = CreateSineWave(length: 1000);
        float[] shortPreRoll = CreateSineWave(length: 64); // below MinIrSamples (128)

        float[]? result = RoomToneConvolver.TryApply(input, shortPreRoll);

        Assert.Null(result);
    }

    [Fact]
    public void TryApply_returns_null_for_empty_preroll()
    {
        float[] input = CreateSineWave(length: 1000);

        float[]? result = RoomToneConvolver.TryApply(input, ReadOnlySpan<float>.Empty);

        Assert.Null(result);
    }

    [Fact]
    public void TryApply_returns_null_when_preroll_is_silence()
    {
        float[] input = CreateSineWave(length: 1000);
        float[] silentPreRoll = new float[512]; // all zeros

        float[]? result = RoomToneConvolver.TryApply(input, silentPreRoll);

        Assert.Null(result);
    }

    [Fact]
    public void TryApply_returns_null_for_empty_input()
    {
        float[] preRoll = CreateSineWave(length: 512);

        float[]? result = RoomToneConvolver.TryApply(ReadOnlySpan<float>.Empty, preRoll);

        Assert.Null(result);
    }

    [Fact]
    public void TryApply_amplitude_stays_within_safe_range_for_normalized_inputs()
    {
        float[] input = CreateSineWave(length: 2000, amplitude: 0.9f);
        float[] preRoll = CreateSineWave(length: 512, amplitude: 0.9f, frequencyMultiplier: 3f);

        float[]? result = RoomToneConvolver.TryApply(input, preRoll);

        Assert.NotNull(result);
        Assert.All(result!, sample => Assert.InRange(sample, -2f, 2f));
    }

    [Fact]
    public void TryApply_longer_preroll_than_max_ir_samples_still_applies_reverb()
    {
        float[] input = CreateSineWave(length: 2000);
        // 2048 > MaxIrSamples (1024) — should truncate to tail and still apply
        float[] longPreRoll = CreateSineWave(length: 2048);

        float[]? result = RoomToneConvolver.TryApply(input, longPreRoll);

        Assert.NotNull(result);
        Assert.Equal(input.Length, result!.Length);
    }

    [Fact]
    public void TryApply_when_input_is_shorter_than_ir_applies_reverb_without_throwing()
    {
        float[] input = CreateSineWave(length: 64, frequencyMultiplier: 1f);
        float[] preRoll = CreateSineWave(length: 1024, frequencyMultiplier: 7f);

        float[]? result = RoomToneConvolver.TryApply(input, preRoll);

        Assert.NotNull(result);
        Assert.Equal(input.Length, result!.Length);
        Assert.All(result!, sample => Assert.True(float.IsFinite(sample)));
        bool anyDifference = result!.Zip(input).Any(pair => Math.Abs(pair.First - pair.Second) > 1e-6f);
        Assert.True(anyDifference, "Expected wet convolution to produce output different from dry input.");

        // Parity check against the previous scalar scatter-accumulate loop for input.Length < ir.Length.
        float l1Norm = preRoll.Sum(Math.Abs);
        float[] irNormalized = preRoll.Select(s => s / l1Norm).ToArray();
        int fadeSamples = Math.Min(32, irNormalized.Length / 4);
        for (int i = 0; i < fadeSamples; i++)
        {
            irNormalized[i] *= (float)i / fadeSamples;
        }

        float[] expectedConvolved = new float[input.Length];
        for (int j = 0; j < irNormalized.Length; j++)
        {
            int limit = input.Length - j;
            for (int k = 0; k < limit; k++)
            {
                expectedConvolved[k + j] += irNormalized[j] * input[k];
            }
        }

        for (int i = 0; i < input.Length; i++)
        {
            float expected = (input[i] * 0.80f) + (expectedConvolved[i] * 0.20f);
            Assert.InRange(result![i] - expected, -1e-5f, 1e-5f);
        }
    }

    [Fact]
    public void TryApply_when_input_has_single_sample_shorter_than_ir_does_not_throw()
    {
        float[] input = [0.5f];
        float[] preRoll = CreateSineWave(length: 512);

        float[]? result = RoomToneConvolver.TryApply(input, preRoll);

        Assert.NotNull(result);
        Assert.Single(result!);
        Assert.True(float.IsFinite(result![0]));
    }

    private static float[] CreateSineWave(int length, float amplitude = 0.5f, float frequencyMultiplier = 1f)
    {
        var samples = new float[length];
        for (int i = 0; i < length; i++)
        {
            samples[i] = amplitude * (float)Math.Sin(2d * Math.PI * frequencyMultiplier * i / length);
        }

        return samples;
    }
}
