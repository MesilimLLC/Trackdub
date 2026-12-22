using System.Diagnostics;
using Trackdub.Contracts.Pipeline;
using Trackdub.Domain;
using Trackdub.Inference.Onnx.Audio;
using Trackdub.Inference.Onnx.AudioCpp;
using Trackdub.Inference.Onnx.SamAudio;
using Trackdub.Inference.Runtime.Planning;

namespace Trackdub.Inference.Onnx.Tests.SamAudio;

/// <summary>
/// Separates speech from a synthetic music bed with the real audio.cpp library and GGUF model on this machine's Vulkan
/// GPU. Skipped unless TRACKDUB_AUDIOCPP_DIR (the extracted library archive), TRACKDUB_SAM_AUDIO_GGUF_PATH (the model
/// file) and TRACKDUB_SAM_AUDIO_SPEECH_WAV (a clean 16-bit speech recording) are set.
/// </summary>
public sealed class SamAudioVulkanNativeTests(ITestOutputHelper output)
{
    /// <summary>Long enough for several overlapping windows, so the crossfade is covered too.</summary>
    private const int ClipSeconds = 40;

    [Fact]
    public async Task Speech_and_music_are_separated_on_the_gpu()
    {
        (string model, string speechPath) = RequireSetup();
        float[] speech = await ReadLoopedSpeechAsync(speechPath);
        float[] music = Music(speech.Length, Rms(speech));
        float[] mix = [.. speech.Zip(music, static (s, m) => s + m)];

        Stopwatch elapsed = Stopwatch.StartNew();
        SamAudioSeparation separated = await new SamAudioVulkanSeparator(new SamAudioCppRuntime(AudioCppLibraryLocator.FromEnvironment(null)))
            .SeparateAsync(
                new SamAudioSeparatorRequest(Path.GetDirectoryName(model)!, Plan(model), [mix]),
                new Reporter(progress => output.WriteLine($"{elapsed.Elapsed.TotalSeconds:F1} s: {progress.CompletedChunks} of {progress.TotalChunks} windows")),
                TestContext.Current.CancellationToken);

        double speechDb = SiSdrDb(speech, separated.Speech[0]);
        double musicDb = SiSdrDb(music, separated.Bed[0]);
        output.WriteLine($"{separated.Metadata!["bootstrap_detail"]} {ClipSeconds} s of audio in {elapsed.Elapsed.TotalSeconds:F1} s.");
        output.WriteLine($"SI-SDR speech {speechDb:F1} dB (mix {SiSdrDb(speech, mix):F1}), music {musicDb:F1} dB (mix {SiSdrDb(music, mix):F1}).");
        Assert.True(separated.WindowCount > 1);
        Assert.InRange(speechDb, 8, double.MaxValue);
        Assert.InRange(musicDb, 8, double.MaxValue);
    }

    [Fact]
    public async Task The_smoke_test_passes_on_the_gpu()
    {
        (string model, _) = RequireSetup();
        ExecutionProviderSmokeTestResult result = await new AudioCppSmokeTester(new Unused(), new SamAudioCppRuntime(AudioCppLibraryLocator.FromEnvironment(null)))
            .SmokeTestAsync(
                new(RuntimeStage.Separation, "id", "alias", SamAudioVulkanStemSeparationEngine.EngineFamilyName, "default",
                    ExecutionProviderKind.Vulkan, Path.GetDirectoryName(model)!, model),
                TestContext.Current.CancellationToken);

        output.WriteLine(result.Detail ?? string.Empty);
        Assert.True(result.Passed, result.Detail);
    }

    private static (string Model, string Speech) RequireSetup()
    {
        string? model = Environment.GetEnvironmentVariable("TRACKDUB_SAM_AUDIO_GGUF_PATH");
        string? speech = Environment.GetEnvironmentVariable("TRACKDUB_SAM_AUDIO_SPEECH_WAV");
        Assert.SkipWhen(
            string.IsNullOrWhiteSpace(model) || string.IsNullOrWhiteSpace(speech) ||
            string.IsNullOrWhiteSpace(Environment.GetEnvironmentVariable(AudioCppLibraryLocator.DirectoryVariable)),
            "Set TRACKDUB_AUDIOCPP_DIR, TRACKDUB_SAM_AUDIO_GGUF_PATH and TRACKDUB_SAM_AUDIO_SPEECH_WAV to run SAM-Audio on Vulkan.");
        return (model!, speech!);
    }

    private static StageRuntimePlan Plan(string model) => new()
    {
        Stage = RuntimeStage.Separation,
        Status = StageRuntimePlanStatus.Ready,
        EngineFamily = SamAudioVulkanStemSeparationEngine.EngineFamilyName,
        ExecutionProvider = ExecutionProviderKind.Vulkan,
        ModelEntryPath = model,
    };

    private static async Task<float[]> ReadLoopedSpeechAsync(string path)
    {
        using IAudioChannelSamples source = await WaveAudioReader.ReadPcm16Async(path, TestContext.Current.CancellationToken);
        float[] samples = new float[checked((int)source.SampleFrameCount)];
        source.ReadChannelSamples(0, 0, samples);
        float[] resampled = AudioResampler.Resample(samples, source.SampleRate, SamAudioModelConstants.SampleRate);
        return [.. Enumerable.Range(0, ClipSeconds * SamAudioModelConstants.SampleRate).Select(i => resampled[i % resampled.Length] * 0.6f)];
    }

    /// <summary>Plucked major and minor triads with harmonics, changing every second, at the given loudness.</summary>
    private static float[] Music(int length, double rms)
    {
        double[][] chords = [[220, 277.18, 329.63], [174.61, 220, 261.63], [196, 246.94, 293.66], [164.81, 196, 246.94]];
        float[] music = new float[length];
        for (int i = 0; i < length; i++)
        {
            double t = i / (double)SamAudioModelConstants.SampleRate;
            double sinceStrike = t % 0.5;
            music[i] = (float)(Math.Exp(-3 * sinceStrike) * Math.Min(1, sinceStrike * 200) * chords[(int)t % chords.Length]
                .Sum(note => Enumerable.Range(1, 5).Sum(harmonic => Math.Sin(2 * Math.PI * note * harmonic * t) / (harmonic * harmonic))));
        }

        float gain = (float)(rms / Rms(music));
        return [.. music.Select(sample => sample * gain)];
    }

    private static double Rms(float[] samples) => Math.Sqrt(samples.Average(static sample => (double)sample * sample));

    /// <summary>Scale-invariant signal-to-distortion ratio: how much of the estimate is the reference, whatever its gain.</summary>
    private static double SiSdrDb(float[] reference, float[] estimate)
    {
        double dot = reference.Zip(estimate, static (r, e) => (double)r * e).Sum();
        double scale = dot / reference.Sum(static r => (double)r * r);
        double signal = reference.Sum(r => scale * r * scale * r);
        double error = reference.Zip(estimate, (r, e) => Math.Pow(e - (scale * r), 2)).Sum();
        return 10 * Math.Log10(signal / Math.Max(error, 1e-20));
    }

    private sealed class Reporter(Action<StemSeparationProgress> report) : IProgress<StemSeparationProgress>
    {
        public void Report(StemSeparationProgress value) => report(value);
    }

    private sealed class Unused : IExecutionProviderSmokeTester
    {
        public Task<ExecutionProviderSmokeTestResult> SmokeTestAsync(
            ExecutionProviderSmokeTestRequest request, CancellationToken cancellationToken = default) =>
            throw new InvalidOperationException("Vulkan must not reach the ONNX Runtime tester.");
    }
}
