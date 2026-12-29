using Trackdub.Media.Extraction;
using Trackdub.Media.Process;

namespace Trackdub.Media.Tests;

public sealed class FfmpegVideoFrameExtractorTests
{
    [Fact]
    public async Task ExtractTurnFramesAsync_writes_rgba_frame_sequence_with_image2_muxer()
    {
        var runner = new RecordingProcessRunner();
        string outputDirectory = Path.Join(Path.GetTempPath(), "Trackdub.Media.Tests", Guid.NewGuid().ToString("N"));
        var extractor = new FfmpegVideoFrameExtractor(runner, Environment.ProcessPath, Environment.ProcessPath);

        await extractor.ExtractTurnFramesAsync(
            "video.mp4",
            0,
            1,
            outputDirectory,
            CancellationToken.None);

        IReadOnlyList<string> extractionArgs = runner.Calls[1].Arguments;
        AssertOptionValue(extractionArgs, "-f", "image2");
        AssertOptionValue(extractionArgs, "-c:v", "rawvideo");
        AssertOptionValue(extractionArgs, "-pix_fmt", "rgba");
        Assert.Equal(Path.Join(outputDirectory, "frame_%06d.rgba"), extractionArgs[^1]);
    }

    [Fact]
    public async Task ExtractTurnFramesAsync_uses_fps_mode_because_ffmpeg_9_removed_vsync()
    {
        var runner = new RecordingProcessRunner();
        string outputDirectory = Path.Join(Path.GetTempPath(), "Trackdub.Media.Tests", Guid.NewGuid().ToString("N"));
        var extractor = new FfmpegVideoFrameExtractor(runner, Environment.ProcessPath, Environment.ProcessPath);

        await extractor.ExtractTurnFramesAsync("video.mp4", 0, 1, outputDirectory, CancellationToken.None);

        IReadOnlyList<string> extractionArgs = runner.Calls[1].Arguments;
        AssertOptionValue(extractionArgs, "-fps_mode", "passthrough");
        Assert.DoesNotContain("-vsync", extractionArgs);
    }

    [Fact]
    public async Task Fixed_rate_extraction_explicitly_resamples_and_reports_the_requested_rate()
    {
        var runner = new RecordingProcessRunner();
        string output = Path.Join(Path.GetTempPath(), "Trackdub.Media.Tests", Guid.NewGuid().ToString("N"));
        var extractor = new FfmpegVideoFrameExtractor(runner, Environment.ProcessPath, Environment.ProcessPath);

        var result = await extractor.ExtractTurnFramesAtRateAsync("video.mp4", 1, 3, output, 25, CancellationToken.None);

        Assert.Equal(25d, result.FrameRate);
        AssertOptionValue(runner.Calls[0].Arguments, "-vf", "fps=25");
        AssertOptionValue(runner.Calls[0].Arguments, "-fps_mode", "passthrough");
        Assert.DoesNotContain(runner.Calls, call => call.Arguments.Contains("stream=r_frame_rate"));
    }
    [Fact]
    public async Task First_frame_decode_uses_same_window_and_rate_but_limits_output_to_one()
    {
        var runner = new RecordingProcessRunner();
        string output = Path.Join(Path.GetTempPath(), "Trackdub.Media.Tests", Guid.NewGuid().ToString("N"));
        var extractor = new FfmpegVideoFrameExtractor(runner, Environment.ProcessPath, Environment.ProcessPath);
        var result = await extractor.ExtractFirstFrameAtRateAsync("video.mp4", 1.2, 3.6, output, 25,
            TestContext.Current.CancellationToken);
        Assert.Equal(1, result.FrameCount);
        Assert.Equal(25d, result.FrameRate);
        var args = runner.Calls[0].Arguments;
        AssertOptionValue(args, "-ss", "1.200000");
        AssertOptionValue(args, "-to", "3.600000");
        AssertOptionValue(args, "-vf", "fps=25");
        AssertOptionValue(args, "-frames:v", "1");
        AssertOptionValue(args, "-pix_fmt", "rgba");
    }

    [Fact]
    public async Task AssembleFramesAsync_reads_rgba_frame_sequence_with_image2_demuxer()
    {
        var runner = new RecordingProcessRunner();
        string framesDirectory = Path.Join(Path.GetTempPath(), "Trackdub.Media.Tests", Guid.NewGuid().ToString("N"));
        var extractor = new FfmpegVideoFrameExtractor(runner, Environment.ProcessPath);

        await extractor.AssembleFramesAsync(
            framesDirectory,
            Path.Join(framesDirectory, "out.mp4"),
            320,
            180,
            24,
            CancellationToken.None);

        IReadOnlyList<string> args = runner.Calls.Single().Arguments;
        AssertOptionValue(args, "-f", "image2");
        AssertOptionValue(args, "-framerate", "24.000000");
        AssertOptionValue(args, "-video_size", "320x180");
        AssertOptionValue(args, "-pix_fmt", "rgba");
        AssertOptionValue(args, "-c:v", "rawvideo");
        Assert.Contains(Path.Join(framesDirectory, "frame_%06d.rgba"), args);
    }

    private static void AssertOptionValue(IReadOnlyList<string> args, string option, string expectedValue)
    {
        int index = Enumerable.Range(0, args.Count).FirstOrDefault(i => args[i] == option, -1);
        Assert.True(index >= 0, $"Expected FFmpeg option '{option}'.");
        Assert.True(index + 1 < args.Count, $"Expected value for FFmpeg option '{option}'.");
        Assert.Equal(expectedValue, args[index + 1]);
    }

    private sealed class RecordingProcessRunner : IProcessRunner
    {
        public List<ProcessCall> Calls { get; } = [];

        public Task<ProcessResult> RunAsync(
            string executablePath,
            IReadOnlyList<string> arguments,
            CancellationToken cancellationToken,
            ProcessRunOptions? options = null)
        {
            Calls.Add(new ProcessCall(executablePath, arguments.ToArray()));
            string joined = string.Join(' ', arguments);
            if (joined.Contains("r_frame_rate", StringComparison.Ordinal))
            {
                return Task.FromResult(new ProcessResult(0, "24/1", string.Empty));
            }

            if (joined.Contains("stream=width,height", StringComparison.Ordinal))
            {
                return Task.FromResult(new ProcessResult(0, "320x180", string.Empty));
            }

            string? framePattern = arguments.LastOrDefault(arg => arg.EndsWith("frame_%06d.rgba", StringComparison.Ordinal));
            if (framePattern is not null)
            {
                string frameDirectory = Path.GetDirectoryName(framePattern)!;
                Directory.CreateDirectory(frameDirectory);
                File.WriteAllBytes(Path.Join(frameDirectory, "frame_000001.rgba"), [0, 0, 0, 255]);
            }

            return Task.FromResult(new ProcessResult(0, string.Empty, string.Empty));
        }
    }

    private sealed record ProcessCall(string ExecutablePath, IReadOnlyList<string> Arguments);
}
