using System.Text;
using Trackdub.Contracts.Pipeline;
using Trackdub.Domain;
using Trackdub.Inference.Ggml.Audio;
using Trackdub.Inference.Ggml.Whisper;
using Trackdub.Inference.Runtime.Planning;

namespace Trackdub.Inference.Ggml.Tests.Whisper;

/// <summary>
/// Exercises the real, manually provisioned whisper.cpp library on this machine's Vulkan GPU. Skipped unless
/// TRACKDUB_WHISPERCPP_DIR and TRACKDUB_WHISPERCPP_MODEL_PATH are set. The transcription test also needs
/// TRACKDUB_WHISPERCPP_SPEECH_WAV, a clean 16-bit PCM WAV whose first seconds contain speech.
/// </summary>
public sealed class WhisperCppVulkanNativeTests(ITestOutputHelper output)
{
    [Fact]
    public async Task The_smoke_test_passes_on_the_gpu()
    {
        string model = RequireModel();
        WhisperCppRuntime runtime = new((string?)null);

        ExecutionProviderSmokeTestResult result = await new WhisperCppSmokeTester(new Unused(), runtime)
            .SmokeTestAsync(
                new(
                    RuntimeStage.Asr,
                    "ggerganov/whisper.cpp-small",
                    "whisper-cpp",
                    WhisperCppAudioTranscriptionEngine.EngineFamilyName,
                    "default",
                    ExecutionProviderKind.Vulkan,
                    Path.GetDirectoryName(model)!,
                    model),
                TestContext.Current.CancellationToken);

        output.WriteLine(result.Detail ?? string.Empty);
        Assert.True(result.Passed, result.Detail);
    }

    [Fact]
    public async Task Speech_is_transcribed_on_the_gpu_with_region_identity()
    {
        string model = RequireModel();
        string speechPath = Require("TRACKDUB_WHISPERCPP_SPEECH_WAV");
        double duration = Pcm16WavFile.GetDurationSeconds(speechPath);
        double end = Math.Min(12.0, duration);
        Assert.SkipWhen(end < 2.0, "The speech WAV must contain at least two seconds of audio.");

        float[] sourceMono16K = Pcm16WavFile.ReadRegionMono16K(speechPath, 0, end);
        string stereo48KPath = Path.Join(Path.GetTempPath(), $"whispercpp-stereo48k-{Guid.NewGuid():N}.wav");
        float[] samples;
        try
        {
            WriteStereo48KHzPcmWav(stereo48KPath, sourceMono16K);
            samples = Pcm16WavFile.ReadRegionMono16K(stereo48KPath, 0, end);
        }
        finally
        {
            File.Delete(stereo48KPath);
        }

        WhisperCppTranscriptionResult result = await new WhisperCppTranscriber(new WhisperCppRuntime((string?)null))
            .TranscribeAsync(
                model,
                deviceIndex: null,
                strictAdmission: false,
                threads: Math.Max(1, Math.Min(4, Environment.ProcessorCount)),
                language: null,
                translateToEnglish: false,
                [new WhisperCppAudioRegion(7, 2.5, 2.5 + (samples.Length / 16000.0), samples)],
                TestContext.Current.CancellationToken);

        output.WriteLine($"whisper.cpp {result.LibraryVersion} on {result.DeviceDescription} (ggml device {result.DeviceIndex}).");
        RecognizedTranscriptSegment segment = Assert.Single(result.Segments);
        output.WriteLine(segment.Text);
        Assert.Equal(WhisperCppNative.RequiredVersion, result.LibraryVersion);
        Assert.NotNull(result.DeviceIndex);
        Assert.Equal(7, segment.Index);
        Assert.Equal(2.5, segment.StartSeconds, 3);
        Assert.NotEmpty(segment.Words);
        Assert.False(string.IsNullOrWhiteSpace(segment.Text));
    }

    [Fact]
    public async Task An_unsupported_language_is_rejected_before_native_decode()
    {
        string model = RequireModel();

        ArgumentException error = await Assert.ThrowsAsync<ArgumentException>(() =>
            new WhisperCppTranscriber(new WhisperCppRuntime((string?)null))
                .TranscribeAsync(
                    model,
                    deviceIndex: null,
                    strictAdmission: false,
                    threads: 1,
                    language: "zz",
                    translateToEnglish: false,
                    [new WhisperCppAudioRegion(0, 0, 0.01, new float[160])],
                    TestContext.Current.CancellationToken));

        Assert.Contains("not supported", error.Message, StringComparison.OrdinalIgnoreCase);
    }

    private static void WriteStereo48KHzPcmWav(string path, float[] mono16K)
    {
        const int framesPerInputSample = 3;
        const int channels = 2;
        int frameCount = mono16K.Length * framesPerInputSample;
        int dataBytes = frameCount * channels * sizeof(short);
        using BinaryWriter writer = new(File.Create(path), Encoding.ASCII, leaveOpen: false);
        writer.Write(Encoding.ASCII.GetBytes("RIFF"));
        writer.Write(36 + dataBytes);
        writer.Write(Encoding.ASCII.GetBytes("WAVE"));
        writer.Write(Encoding.ASCII.GetBytes("fmt "));
        writer.Write(16);
        writer.Write((ushort)1);
        writer.Write((ushort)channels);
        writer.Write(48000);
        writer.Write(48000 * channels * sizeof(short));
        writer.Write((ushort)(channels * sizeof(short)));
        writer.Write((ushort)16);
        writer.Write(Encoding.ASCII.GetBytes("data"));
        writer.Write(dataBytes);
        foreach (float sample in mono16K)
        {
            short pcm = (short)Math.Clamp((int)MathF.Round(sample * 32767f), short.MinValue, short.MaxValue);
            for (int repeat = 0; repeat < framesPerInputSample; repeat++)
            {
                writer.Write(pcm);
                writer.Write(pcm);
            }
        }
    }

    private static string RequireModel()
    {
        Require(WhisperCppLibraryLocator.DirectoryVariable);
        return Require("TRACKDUB_WHISPERCPP_MODEL_PATH");
    }

    private static string Require(string variable)
    {
        string? value = Environment.GetEnvironmentVariable(variable);
        Assert.SkipWhen(string.IsNullOrWhiteSpace(value), $"Set {variable} to run this test on a Vulkan GPU.");
        return value!;
    }

    private sealed class Unused : IExecutionProviderSmokeTester
    {
        public Task<ExecutionProviderSmokeTestResult> SmokeTestAsync(
            ExecutionProviderSmokeTestRequest request,
            CancellationToken cancellationToken = default) =>
            throw new InvalidOperationException("whisper.cpp Vulkan must not reach the ONNX Runtime tester.");
    }
}
