using Trackdub.Domain;
using Trackdub.Inference.Onnx.Spleeter;
using Trackdub.Inference.Runtime.Planning;

namespace Trackdub.Inference.Onnx.Tests.Spleeter;

/// <summary>
/// Compares the C# streaming STFT/mask/ISTFT pipeline with the official sherpa-onnx
/// scripts/spleeter/separate_onnx.py output on a deterministic stereo fixture. The fixture
/// is produced by the official Python implementation and stays outside the public repo;
/// set TRACKDUB_SPLEETER_ONNX_PATH and TRACKDUB_SPLEETER_PARITY_PATH to run this test.
/// </summary>
public sealed class SpleeterOfficialParityTests
{
    private const int InputSamples = 44100 * 12;
    private const int HannEdgeSamples = 256;
    private const int ZeroedEdgeSamples = 16;

    [Fact]
    public void Stft_istft_roundtrip_matches_kaldi_away_from_hann_edges()
    {
        string? fixtureDir = Environment.GetEnvironmentVariable("TRACKDUB_SPLEETER_PARITY_PATH");
        Assert.SkipWhen(string.IsNullOrWhiteSpace(fixtureDir), "Set TRACKDUB_SPLEETER_PARITY_PATH.");
        Assert.SkipUnless(File.Exists(Path.Join(fixtureDir, "roundtrip_left.f32")), "Kaldi roundtrip fixture is not present.");
        var processor = new SpleeterStftProcessor();
        float[] left = Read(fixtureDir!, "input_left");
        (float[] mag, float[] phase, _) = processor.Forward(left);
        int frames = processor.GetReconstructionFrameCount(left.Length);
        int officialLength = ((frames - 1) * 1024) + 4096;
        float[] actual = processor.Inverse(mag, phase, frames, officialLength);
        float[] expected = Read(fixtureDir!, "roundtrip_left");
        Assert.Equal(officialLength, expected.Length);
        double signal = 0;
        double error = 0;
        double max = 0;
        for (int i = HannEdgeSamples; i < officialLength - HannEdgeSamples; i++)
        {
            signal += (double)expected[i] * expected[i];
            double diff = expected[i] - actual[i];
            error += diff * diff;
            max = Math.Max(max, Math.Abs(diff));
        }

        // The product deliberately zeroes a few extreme Hann-edge samples rather than
        // amplifying float32 FFT/mask quantization noise; the official output has its
        // own arbitrary values there. This does not affect the audible stem.
        for (int i = 0; i < ZeroedEdgeSamples; i++)
        {
            Assert.Equal(0f, actual[i]);
            Assert.Equal(0f, actual[officialLength - 1 - i]);
        }

        for (int i = 0; i < HannEdgeSamples; i++)
        {
            Assert.True(float.IsFinite(actual[i]));
            Assert.True(float.IsFinite(actual[officialLength - 1 - i]));
        }

        Assert.True(max < 1e-4,
            $"Kaldi roundtrip mismatch: max={max:E3}, SNR={10 * Math.Log10(signal / Math.Max(error, 1e-20)):F2} dB.");
    }

    [Fact]
    public void Stft_matches_kaldi_complex_values_before_masking()
    {
        string? fixtureDir = Environment.GetEnvironmentVariable("TRACKDUB_SPLEETER_PARITY_PATH");
        Assert.SkipWhen(string.IsNullOrWhiteSpace(fixtureDir), "Set TRACKDUB_SPLEETER_PARITY_PATH.");
        Assert.SkipUnless(File.Exists(Path.Join(fixtureDir, "stft_real_left.f32")), "Kaldi STFT fixture is not present.");
        var processor = new SpleeterStftProcessor();
        (float[] mag, float[] phase, _) = processor.Forward(Read(fixtureDir!, "input_left"));
        float[] real = Read(fixtureDir!, "stft_real_left");
        float[] imag = Read(fixtureDir!, "stft_imag_left");
        double max = 0;
        double energy = 0;
        double error = 0;
        double magEnergy = 0;
        double magError = 0;
        for (int i = 0; i < 2 * 1024; i++)
        {
            var expected = new System.Numerics.Complex(real[i], imag[i]);
            System.Numerics.Complex actual = System.Numerics.Complex.FromPolarCoordinates(mag[i], phase[i]);
            max = Math.Max(max, (actual - expected).Magnitude);
            energy += expected.Magnitude * expected.Magnitude;
            error += (actual - expected).Magnitude * (actual - expected).Magnitude;
            magEnergy += expected.Magnitude * expected.Magnitude;
            double magDiff = expected.Magnitude - mag[i];
            magError += magDiff * magDiff;
        }

        Assert.True(max < 1e-3,
            $"Kaldi STFT mismatch: max={max:E3}, SNR={10 * Math.Log10(energy / Math.Max(error, 1e-20)):F2} dB, " +
            $"magnitude SNR={10 * Math.Log10(magEnergy / Math.Max(magError, 1e-20)):F2} dB, " +
            $"expected mag[1]={new System.Numerics.Complex(real[1], imag[1]).Magnitude:E3} actual mag[1]={mag[1]:E3}, " +
            $"expected phase[1]={new System.Numerics.Complex(real[1], imag[1]).Phase:E3} actual phase[1]={phase[1]:E3}.");
    }

    [Fact]
    public async Task Product_stems_match_official_sherpa_stereo_reconstruction()
    {
        string? modelDir = Environment.GetEnvironmentVariable("TRACKDUB_SPLEETER_ONNX_PATH");
        string? fixtureDir = Environment.GetEnvironmentVariable("TRACKDUB_SPLEETER_PARITY_PATH");
        Assert.SkipWhen(
            string.IsNullOrWhiteSpace(modelDir) || string.IsNullOrWhiteSpace(fixtureDir),
            "Set TRACKDUB_SPLEETER_ONNX_PATH and TRACKDUB_SPLEETER_PARITY_PATH to run Spleeter parity.");
        Assert.SkipUnless(File.Exists(Path.Join(fixtureDir, "vocals_left.f32")), "Official Spleeter fixture is not present.");

        float[] left = Read(fixtureDir!, "input_left");
        float[] right = Read(fixtureDir!, "input_right");
        Assert.Equal(InputSamples, left.Length);
        SpleeterSeparation separated = await new SpleeterOnnxSeparator().SeparateAsync(
            new SpleeterSeparatorRequest(
                modelDir!,
                new StageRuntimePlan
                {
                    Stage = RuntimeStage.Separation,
                    Status = StageRuntimePlanStatus.Ready,
                    EngineFamily = SpleeterStemSeparationEngine.EngineFamilyName,
                    ExecutionProvider = ExecutionProviderKind.Cpu,
                    ModelId = "csukuangfj/sherpa-onnx-spleeter-2stems",
                    ModelAlias = "spleeter",
                },
                left,
                right,
                44100),
            progress: null,
            TestContext.Current.CancellationToken);

        Assert.Equal(2, separated.Vocals.Length);
        Assert.Equal(2, separated.Accompaniment.Length);
        Assert.All(separated.Vocals, channel => Assert.Equal(InputSamples, channel.Length));
        float[] expectedVocalsL = Read(fixtureDir!, "vocals_left");
        float[] expectedVocalsR = Read(fixtureDir!, "vocals_right");
        float[] expectedBedL = Read(fixtureDir!, "accompaniment_left");
        float[] expectedBedR = Read(fixtureDir!, "accompaniment_right");
        AssertMatchesOfficialLengthAndSilentTail(expectedVocalsL, expectedVocalsR, separated.Vocals, InputSamples);
        AssertMatchesOfficialLengthAndSilentTail(expectedBedL, expectedBedR, separated.Accompaniment, InputSamples);

        int officialLength = expectedVocalsL.Length;
        (double vocalsSnr, double vocalsMax) = CompareRegion(
            expectedVocalsL, expectedVocalsR, separated.Vocals, HannEdgeSamples, officialLength - HannEdgeSamples);
        (double bedSnr, double bedMax) = CompareRegion(
            expectedBedL, expectedBedR, separated.Accompaniment, HannEdgeSamples, officialLength - HannEdgeSamples);
        // The fixture's vocals target is near-silent, so absolute error is the meaningful vocals check;
        // the accompaniment carries the signal and also has an SNR bound.
        Assert.True(bedSnr > 80 && vocalsMax < 1e-4 && bedMax < 1e-4,
            $"Official Spleeter parity too low outside the {HannEdgeSamples}-sample Hann edge: " +
            $"vocals {vocalsSnr:F2} dB (max {vocalsMax:E3}), bed {bedSnr:F2} dB (max {bedMax:E3}).");
    }

    private static (double SnrDb, double MaxAbs) CompareRegion(
        float[] expectedLeft,
        float[] expectedRight,
        float[][] actual,
        int start,
        int end)
    {
        double signal = 0;
        double error = 0;
        double max = 0;
        for (int i = start; i < end; i++)
        {
            foreach ((float expected, float estimate) in new[] { (expectedLeft[i], actual[0][i]), (expectedRight[i], actual[1][i]) })
            {
                signal += (double)expected * expected;
                double diff = expected - estimate;
                error += diff * diff;
                max = Math.Max(max, Math.Abs(diff));
            }
        }

        return (10 * Math.Log10(signal / Math.Max(error, 1e-20)), max);
    }

    private static void AssertMatchesOfficialLengthAndSilentTail(
        float[] expectedLeft,
        float[] expectedRight,
        float[][] actual,
        int inputSamples)
    {
        int officialLength = expectedLeft.Length;
        Assert.Equal(expectedLeft.Length, expectedRight.Length);
        Assert.Equal(inputSamples, actual[0].Length);
        Assert.Equal(inputSamples, actual[1].Length);

        // Product stems keep the input duration; the official script stops at the last complete
        // ISTFT frame. The remaining product tail must be silent rather than fabricated.
        for (int i = officialLength; i < inputSamples; i++)
        {
            Assert.Equal(0f, actual[0][i]);
            Assert.Equal(0f, actual[1][i]);
        }
    }

    private static float[] Read(string directory, string name)
    {
        byte[] bytes = File.ReadAllBytes(Path.Join(directory, name + ".f32"));
        float[] values = new float[bytes.Length / sizeof(float)];
        Buffer.BlockCopy(bytes, 0, values, 0, bytes.Length);
        return values;
    }
}
