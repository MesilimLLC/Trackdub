using Trackdub.Contracts;
using Trackdub.Media.Loudness;
using Trackdub.Media.Process;
using Trackdub.Media.Waveforms;

namespace Trackdub.Media.Tests;

public sealed class FfmpegLoudnessCommandBuilderTests
{
    [Fact]
    public void BuildFirstPassArguments_uses_loudnorm_json_analysis_filter()
    {
        IReadOnlyList<string> arguments = FfmpegLoudnessCommandBuilder.BuildFirstPassArguments(
            "input.wav",
            -23d);

        Assert.Contains("loudnorm=I=-23:TP=-1.5:LRA=11:print_format=json", arguments);
        Assert.Contains("-f", arguments);
        Assert.Contains("null", arguments);
    }

    [Fact]
    public void BuildSecondPassArguments_uses_measured_loudnorm_values()
    {
        var stats = new LoudnormStats(
            InputIntegratedLufs: -19.6d,
            InputTruePeak: -2.2d,
            InputLra: 6.8d,
            InputThreshold: -30.1d,
            OutputIntegratedLufs: -14.1d,
            TargetOffset: -0.4d);

        IReadOnlyList<string> arguments = FfmpegLoudnessCommandBuilder.BuildSecondPassArguments(
            "input.wav",
            "output.wav",
            -14d,
            stats);

        Assert.Contains(
            "volume=5.6dB,alimiter=limit=0.8414:attack=5:release=50:level=0:latency=1",
            arguments);
        Assert.DoesNotContain(arguments, argument => argument.Contains("loudnorm", StringComparison.Ordinal));
        Assert.Contains("pcm_s16le", arguments);
        Assert.Contains("48000", arguments);
    }

    [Fact]
    public void ParseStats_reads_ffmpeg_loudnorm_json_from_stderr()
    {
        const string standardError = """
            [Parsed_loudnorm_0 @ 000001] 
            {
                "input_i" : "-18.72",
                "input_tp" : "-1.48",
                "input_lra" : "5.20",
                "input_thresh" : "-28.80",
                "output_i" : "-13.94",
                "target_offset" : "-0.06"
            }
            """;

        LoudnormStats stats = FfmpegLoudnessCommandBuilder.ParseStats(standardError);

        Assert.Equal(-18.72d, stats.InputIntegratedLufs);
        Assert.Equal(-1.48d, stats.InputTruePeak);
        Assert.Equal(5.20d, stats.InputLra);
        Assert.Equal(-28.80d, stats.InputThreshold);
        Assert.Equal(-13.94d, stats.OutputIntegratedLufs);
        Assert.Equal(-0.06d, stats.TargetOffset);
    }

    [Fact]
    public void ParseStats_skips_non_loudnorm_json_blocks()
    {
        const string standardError = """
            [graph @ 000001] {"filter":"not-loudnorm"}
            [Parsed_loudnorm_0 @ 000002]
            {
                "input_i" : "-18.72",
                "input_tp" : "-1.48",
                "input_lra" : "5.20",
                "input_thresh" : "-28.80",
                "output_i" : "-13.94",
                "target_offset" : "-0.06"
            }
            [Parsed_other_0 @ 000003] {"ignored":true}
            """;

        LoudnormStats stats = FfmpegLoudnessCommandBuilder.ParseStats(standardError);

        Assert.Equal(-18.72d, stats.InputIntegratedLufs);
        Assert.Equal(-0.06d, stats.TargetOffset);
    }

    [Fact]
    public void ParseStats_rejects_missing_target_offset()
    {
        const string standardError = """
            {
                "input_i" : "-18.72",
                "input_tp" : "-1.48",
                "input_lra" : "5.20",
                "input_thresh" : "-28.80"
            }
            """;

        InvalidOperationException exception = Assert.Throws<InvalidOperationException>(() =>
            FfmpegLoudnessCommandBuilder.ParseStats(standardError));

        Assert.Contains("parseable JSON stats", exception.Message);
    }

    [Fact]
    public void BuildSecondPassFilter_replaces_loudnorm_infinity_values_with_finite_fallbacks()
    {
        const string standardError = """
            {
                "input_i" : "-inf",
                "input_tp" : "inf",
                "input_lra" : "0.00",
                "input_thresh" : "-70.00",
                "target_offset" : "-inf"
            }
            """;

        LoudnormStats stats = FfmpegLoudnessCommandBuilder.ParseStats(standardError);
        string filter = FfmpegLoudnessCommandBuilder.BuildSecondPassFilter(-14d, stats);

        Assert.Equal(double.NegativeInfinity, stats.InputIntegratedLufs);
        Assert.Equal(double.PositiveInfinity, stats.InputTruePeak);
        Assert.Equal(double.NegativeInfinity, stats.TargetOffset);
        Assert.StartsWith("volume=0dB,alimiter=", filter);
        Assert.DoesNotContain("-inf", filter, StringComparison.OrdinalIgnoreCase);
        Assert.DoesNotContain("=inf", filter, StringComparison.OrdinalIgnoreCase);
    }

    [Fact]
    public void BuildSecondPassFilter_uses_linear_gain_when_true_peak_headroom_is_enough()
    {
        var stats = new LoudnormStats(
            InputIntegratedLufs: -16d,
            InputTruePeak: -8d,
            InputLra: 4d,
            InputThreshold: -26d,
            OutputIntegratedLufs: -14d,
            TargetOffset: 0d);

        string filter = FfmpegLoudnessCommandBuilder.BuildSecondPassFilter(-14d, stats);

        Assert.Equal("volume=2dB", filter);
        Assert.False(FfmpegLoudnessCommandBuilder.LinearGainExceedsTruePeak(-14d, stats));
    }

    [Fact]
    public async Task NormalizeAsync_limiter_required_reports_trim_and_achieved_loudness()
    {
        string tempDirectory = Path.Join("test-artifacts", $"trackdub-loudness-limiter-{Guid.NewGuid():N}");
        Directory.CreateDirectory(tempDirectory);
        string inputPath = Path.GetFullPath(Path.Join(tempDirectory, "input.wav"));
        string outputPath = Path.GetFullPath(Path.Join(tempDirectory, "output.wav"));
        string ffmpegPath = Path.GetFullPath(Path.Join(tempDirectory, "ffmpeg"));
        await File.WriteAllBytesAsync(inputPath, [1, 2, 3], TestContext.Current.CancellationToken);
        await File.WriteAllBytesAsync(ffmpegPath, [], TestContext.Current.CancellationToken);
        var processRunner = new LimiterRecordingProcessRunner();
        var normalizer = new FfmpegLoudnessNormalizer(processRunner, ffmpegPath);

        try
        {
            LoudnessNormalizationResult result = await normalizer.NormalizeAsync(
                new LoudnessNormalizationRequest(inputPath, outputPath, -14d),
                TestContext.Current.CancellationToken);

            Assert.Equal(outputPath, result.OutputPath);
            Assert.Equal(-14d, result.TargetLufs);
            Assert.Equal(-14.5d, result.AchievedLufs);
            Assert.Contains(result.Warnings, warning =>
                warning.Contains("peaks were limited", StringComparison.Ordinal));
            Assert.Contains(result.Warnings, warning =>
                warning.Contains("lowered by", StringComparison.Ordinal));

            Assert.Equal(5, processRunner.Calls.Count);
            ProcessRunCall secondPass = processRunner.Calls[1];
            Assert.Contains(secondPass.Arguments, argument =>
                argument.Contains("alimiter=limit=0.8414:attack=5:release=50:level=0:latency=1", StringComparison.Ordinal));

            ProcessRunCall trimPass = processRunner.Calls[3];
            Assert.Contains(trimPass.Arguments, argument =>
                argument.Contains("volume=-0.5dB", StringComparison.Ordinal));
        }
        finally
        {
            Directory.Delete(tempDirectory, recursive: true);
        }
    }

    [RequiresFfmpegFact]
    public async Task NormalizeAsync_preserves_quiet_to_loud_ratio()
    {
        string tempDirectory = Path.Join(Path.GetTempPath(), $"trackdub-loudness-ratio-{Guid.NewGuid():N}");
        Directory.CreateDirectory(tempDirectory);
        string inputPath = Path.Join(tempDirectory, "mix.wav");
        string outputPath = Path.Join(tempDirectory, "normalized.wav");
        WriteSteppedWave(inputPath, sampleRate: 48000, loudAmplitude: 0.4f, quietAmplitude: 0.08f);

        try
        {
            var normalizer = new FfmpegLoudnessNormalizer();
            await normalizer.NormalizeAsync(
                new LoudnessNormalizationRequest(inputPath, outputPath, -14d),
                TestContext.Current.CancellationToken);

            double inputRatioDb = MeasureHalfRatioDb(inputPath);
            double outputRatioDb = MeasureHalfRatioDb(outputPath);
            Assert.InRange(outputRatioDb, inputRatioDb - 0.75d, inputRatioDb + 0.75d);
        }
        finally
        {
            Directory.Delete(tempDirectory, recursive: true);
        }
    }

    [RequiresFfmpegFact]
    public async Task NormalizeAsync_keeps_limiter_path_aligned_and_under_the_peak_ceiling()
    {
        string tempDirectory = Path.Join(Path.GetTempPath(), $"trackdub-loudness-limiter-{Guid.NewGuid():N}");
        Directory.CreateDirectory(tempDirectory);
        string inputPath = Path.Join(tempDirectory, "quiet-peak.wav");
        string outputPath = Path.Join(tempDirectory, "normalized.wav");
        const int sampleRate = 48000;
        const int impulseIndex = 1000;
        WriteQuietImpulseWave(inputPath, sampleRate, impulseIndex, endIndex: sampleRate - 1, toneAmplitude: 0.02f, impulseAmplitude: 0.25f);

        try
        {
            var normalizer = new FfmpegLoudnessNormalizer();
            LoudnessAnalysisResult analysis = await normalizer.AnalyzeAsync(
                new LoudnessAnalysisRequest(inputPath),
                TestContext.Current.CancellationToken);
            Assert.True(analysis.IntegratedLufs < -20d);

            LoudnessNormalizationResult result = await normalizer.NormalizeAsync(
                new LoudnessNormalizationRequest(inputPath, outputPath, -14d),
                TestContext.Current.CancellationToken);

            Assert.Contains(result.Warnings, warning => warning.Contains("peaks were limited", StringComparison.Ordinal));
            Assert.DoesNotContain(result.Warnings, warning => warning.Contains("lowered by -", StringComparison.Ordinal));

            WaveMonoSamples output = await WavePcm16.ReadAllMonoSamplesAsync(outputPath, TestContext.Current.CancellationToken);
            Assert.Equal(sampleRate, output.Samples.Length);
            int impulseAt = IndexOfPeak(output.Samples, impulseIndex - 8, impulseIndex + 8);
            Assert.InRange(impulseAt, impulseIndex - 1, impulseIndex + 1);
            Assert.True(Math.Abs(output.Samples[^1]) > 0.05f);

            LoudnessAnalysisResult outputAnalysis = await normalizer.AnalyzeAsync(
                new LoudnessAnalysisRequest(outputPath),
                TestContext.Current.CancellationToken);
            Assert.True(outputAnalysis.IntegratedLufs > analysis.IntegratedLufs + 4d);
            Assert.True(outputAnalysis.IntegratedLufs <= -12.5d);
            float samplePeak = 0f;
            foreach (float sample in output.Samples)
            {
                samplePeak = Math.Max(samplePeak, Math.Abs(sample));
            }

            Assert.True(samplePeak <= 0.86f);
        }
        finally
        {
            Directory.Delete(tempDirectory, recursive: true);
        }
    }

    private static void WriteQuietImpulseWave(
        string path,
        int sampleRate,
        int impulseIndex,
        int endIndex,
        float toneAmplitude,
        float impulseAmplitude)
    {
        using var stream = File.Create(path);
        using var writer = new BinaryWriter(stream);
        int dataBytes = sampleRate * 2;
        writer.Write("RIFF"u8);
        writer.Write(36 + dataBytes);
        writer.Write("WAVE"u8);
        writer.Write("fmt "u8);
        writer.Write(16);
        writer.Write((short)1);
        writer.Write((short)1);
        writer.Write(sampleRate);
        writer.Write(sampleRate * 2);
        writer.Write((short)2);
        writer.Write((short)16);
        writer.Write("data"u8);
        writer.Write(dataBytes);
        for (int frame = 0; frame < sampleRate; frame++)
        {
            float sample = toneAmplitude * (float)Math.Sin(2d * Math.PI * 440d * frame / sampleRate);
            if (frame == impulseIndex || frame == endIndex)
            {
                sample = impulseAmplitude;
            }

            writer.Write((short)Math.Round(sample * short.MaxValue));
        }
    }

    private static int IndexOfPeak(float[] samples, int start, int end)
    {
        int peakIndex = start;
        float peak = 0f;
        for (int index = start; index <= end; index++)
        {
            float magnitude = Math.Abs(samples[index]);
            if (magnitude > peak)
            {
                peak = magnitude;
                peakIndex = index;
            }
        }

        return peakIndex;
    }

    private static void WriteSteppedWave(string path, int sampleRate, float loudAmplitude, float quietAmplitude)
    {
        int frames = sampleRate * 2;
        using var stream = File.Create(path);
        using var writer = new BinaryWriter(stream);
        int dataBytes = frames * 2;
        writer.Write("RIFF"u8);
        writer.Write(36 + dataBytes);
        writer.Write("WAVE"u8);
        writer.Write("fmt "u8);
        writer.Write(16);
        writer.Write((short)1);
        writer.Write((short)1);
        writer.Write(sampleRate);
        writer.Write(sampleRate * 2);
        writer.Write((short)2);
        writer.Write((short)16);
        writer.Write("data"u8);
        writer.Write(dataBytes);
        for (int frame = 0; frame < frames; frame++)
        {
            float amplitude = frame < sampleRate ? loudAmplitude : quietAmplitude;
            short sample = (short)Math.Round(amplitude * Math.Sin(2d * Math.PI * 440d * frame / sampleRate) * short.MaxValue);
            writer.Write(sample);
        }
    }

    private static double MeasureHalfRatioDb(string path)
    {
        WaveMonoSamples audio = WavePcm16.ReadAllMonoSamplesAsync(path).GetAwaiter().GetResult();
        int half = Math.Min(audio.SampleRate, audio.Samples.Length / 2);
        double loud = 0d;
        double quiet = 0d;
        for (int frame = 0; frame < half; frame++)
        {
            loud += audio.Samples[frame] * audio.Samples[frame];
            int quietIndex = audio.SampleRate + frame;
            quiet += audio.Samples[quietIndex] * audio.Samples[quietIndex];
        }

        return 10d * Math.Log10(quiet / loud);
    }

    [Fact]
    public async Task NormalizeAsync_rejects_output_path_that_matches_input_before_delete()
    {
        string tempDirectory = Path.Join(Path.GetTempPath(), $"trackdub-loudness-tests-{Guid.NewGuid():N}");
        Directory.CreateDirectory(tempDirectory);
        string inputPath = Path.Join(tempDirectory, "dub.wav");
        await File.WriteAllBytesAsync(inputPath, [1, 2, 3], TestContext.Current.CancellationToken);
        var normalizer = new FfmpegLoudnessNormalizer(new RecordingProcessRunner(), ffmpegPath: "ffmpeg");

        try
        {
            InvalidOperationException exception = await Assert.ThrowsAsync<InvalidOperationException>(() =>
                normalizer.NormalizeAsync(
                    new LoudnessNormalizationRequest(inputPath, inputPath, -14d),
                    TestContext.Current.CancellationToken));

            Assert.Contains("must be different", exception.Message);
            Assert.True(File.Exists(inputPath));
        }
        finally
        {
            Directory.Delete(tempDirectory, recursive: true);
        }
    }

    [Fact]
    public async Task AnalyzeAsync_runs_first_pass_and_returns_integrated_loudness_without_output_file()
    {
        string tempDirectory = Path.Join(Path.GetTempPath(), $"trackdub-loudness-tests-{Guid.NewGuid():N}");
        Directory.CreateDirectory(tempDirectory);
        string inputPath = Path.Join(tempDirectory, "source.wav");
        string unexpectedOutputPath = Path.Join(tempDirectory, "analysis-output.wav");
        string ffmpegPath = Path.Join(tempDirectory, OperatingSystem.IsWindows() ? "ffmpeg.exe" : "ffmpeg");
        await File.WriteAllBytesAsync(inputPath, [1, 2, 3], TestContext.Current.CancellationToken);
        await File.WriteAllBytesAsync(ffmpegPath, [], TestContext.Current.CancellationToken);
        var processRunner = new RecordingProcessRunner(
            new ProcessResult(0, string.Empty, """
                {
                    "input_i" : "-18.72",
                    "input_tp" : "-1.48",
                    "input_lra" : "5.20",
                    "input_thresh" : "-28.80",
                    "output_i" : "-13.94",
                    "target_offset" : "-0.06"
                }
                """));
        var normalizer = new FfmpegLoudnessNormalizer(processRunner, ffmpegPath);

        try
        {
            LoudnessAnalysisResult result = await normalizer.AnalyzeAsync(
                new LoudnessAnalysisRequest(inputPath),
                TestContext.Current.CancellationToken);

            IReadOnlyList<string> arguments = Assert.Single(processRunner.Calls).Arguments;
            Assert.Equal(-18.72d, result.IntegratedLufs);
            Assert.Contains("-f", arguments);
            Assert.Contains("null", arguments);
            Assert.DoesNotContain(unexpectedOutputPath, arguments);
            Assert.False(File.Exists(unexpectedOutputPath));
        }
        finally
        {
            Directory.Delete(tempDirectory, recursive: true);
        }
    }

    private sealed class RecordingProcessRunner(params ProcessResult[] results) : IProcessRunner
    {
        private readonly Queue<ProcessResult> results = new(results);
        private readonly List<ProcessRunCall> calls = [];

        public IReadOnlyList<ProcessRunCall> Calls => calls;

        public Task<ProcessResult> RunAsync(
            string executablePath,
            IReadOnlyList<string> arguments,
            CancellationToken cancellationToken,
            ProcessRunOptions? options = null)
        {
            calls.Add(new ProcessRunCall(executablePath, arguments));
            return Task.FromResult(results.TryDequeue(out ProcessResult? result)
                ? result
                : new ProcessResult(0, string.Empty, string.Empty));
        }
    }

    private sealed class LimiterRecordingProcessRunner : IProcessRunner
    {
        private readonly List<ProcessRunCall> calls = [];
        public IReadOnlyList<ProcessRunCall> Calls => calls;

        public Task<ProcessResult> RunAsync(
            string executablePath,
            IReadOnlyList<string> arguments,
            CancellationToken cancellationToken,
            ProcessRunOptions? options = null)
        {
            calls.Add(new ProcessRunCall(executablePath, arguments));
            int callIndex = calls.Count - 1;
            if (callIndex == 1)
            {
                File.WriteAllBytes(arguments[^1], [1, 2, 3]);
                return Task.FromResult(new ProcessResult(0, string.Empty, string.Empty));
            }

            if (callIndex == 3)
            {
                string trimmedPath = arguments[^1];
                File.WriteAllBytes(trimmedPath, [1, 2, 3]);
                return Task.FromResult(new ProcessResult(0, string.Empty, string.Empty));
            }

            if (callIndex == 0)
            {
                return Task.FromResult(new ProcessResult(0, string.Empty, """
                    {
                        "input_i" : "-20.00",
                        "input_tp" : "-0.80",
                        "input_lra" : "6.00",
                        "input_thresh" : "-30.00",
                        "output_i" : "-14.00",
                        "target_offset" : "0.00"
                    }
                    """));
            }

            if (callIndex == 2)
            {
                return Task.FromResult(new ProcessResult(0, string.Empty, """
                    {
                        "input_i" : "-14.00",
                        "input_tp" : "-1.00",
                        "input_lra" : "6.00",
                        "input_thresh" : "-24.00",
                        "output_i" : "-14.00",
                        "target_offset" : "0.00"
                    }
                    """));
            }

            return Task.FromResult(new ProcessResult(0, string.Empty, """
                {
                    "input_i" : "-14.50",
                    "input_tp" : "-1.50",
                    "input_lra" : "6.00",
                    "input_thresh" : "-24.50",
                    "output_i" : "-14.50",
                    "target_offset" : "0.00"
                }
                """));
        }
    }

    private sealed record ProcessRunCall(
        string ExecutablePath,
        IReadOnlyList<string> Arguments);
}
