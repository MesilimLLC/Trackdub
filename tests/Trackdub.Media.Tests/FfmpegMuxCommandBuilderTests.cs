using Trackdub.Contracts;
using Trackdub.Domain.Media;
using Trackdub.Media.Muxing;
using Trackdub.Media.Probe;
using Trackdub.Media.Process;

namespace Trackdub.Media.Tests;

public sealed class FfmpegMuxCommandBuilderTests
{
    [Fact]
    public void BuildArguments_copies_video_stream_for_mp4_sidecar_export()
    {
        ExportPlan plan = new(
            "source.mp4",
            "dub.wav",
            "output.mp4",
            ExportOutputContainer.Mp4,
            BurnInSubtitlePath: null,
            SourceLanguage: "EN",
            TargetLanguage: "ES");

        IReadOnlyList<string> arguments = FfmpegMuxCommandBuilder.BuildArguments(plan);

        Assert.Contains("-c:v", arguments);
        Assert.Contains("copy", arguments);
        Assert.DoesNotContain("-vf", arguments);
        Assert.Contains("aac", arguments);
        Assert.Contains("192k", arguments);
        Assert.Contains("-shortest", arguments);
        Assert.Contains("DUBBED_BY=Trackdub", arguments);
        Assert.Contains("source_language=en", arguments);
        Assert.Contains("target_language=es", arguments);
        Assert.Contains("+faststart", arguments);
    }

    [Theory]
    [InlineData(null)]
    [InlineData("captions.ass")]
    public void BuildArguments_ends_the_export_at_a_given_time(string? burnInSubtitlePath)
    {
        ExportPlan plan = new(
            "source.mp4",
            "dub.wav",
            "output.mp4",
            ExportOutputContainer.Mp4,
            burnInSubtitlePath,
            SourceLanguage: null,
            TargetLanguage: null,
            EndSeconds: 12.3456789d);

        IReadOnlyList<string> arguments = FfmpegMuxCommandBuilder.BuildArguments(plan);

        Assert.Contains("-t 12.345679", string.Join(' ', arguments), StringComparison.Ordinal);
        Assert.DoesNotContain("-shortest", arguments);
    }

    [RequiresFfmpegAndFfprobeFact]
    public async Task RenderAsync_keeps_every_frame_before_the_end_of_the_audio()
    {
        const double AudioSeconds = 11.31d;
        string root = Directory.CreateTempSubdirectory("trackdub-mux-frames-").FullName;
        try
        {
            string source = Path.Join(root, "slides.mp4");
            string audio = Path.Join(root, "dub.wav");
            string output = Path.Join(root, "out.mp4");
            string ffmpeg = new FfmpegToolResolver().ResolveFfmpegPath();
            string[][] commands =
            [
                ["-y", "-v", "error", "-f", "lavfi", "-i", "testsrc=s=160x90:r=25:d=16", "-vf", "select='lt(t,4)+not(mod(n,20))'", "-fps_mode", "passthrough", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-bf", "0", source],
                ["-y", "-v", "error", "-f", "lavfi", "-i", string.Create(System.Globalization.CultureInfo.InvariantCulture, $"sine=d={AudioSeconds}"), audio]
            ];
            foreach (string[] arguments in commands)
            {
                ProcessResult run = await new ProcessRunner().RunAsync(ffmpeg, arguments, TestContext.Current.CancellationToken);
                Assert.True(run.ExitCode == 0, run.StandardError);
            }

            await new FfmpegMuxer(new ProcessRunner(), ffmpeg).RenderAsync(
                new ExportPlan(source, audio, output, ExportOutputContainer.Mp4, BurnInSubtitlePath: null, SourceLanguage: null, TargetLanguage: null, EndSeconds: AudioSeconds),
                TestContext.Current.CancellationToken);

            // The last slide before the end is shown from 11.2 s to 12 s, and copied video keeps that whole time.
            var probe = new FfmpegMediaProbe();
            Assert.True(await probe.HasVideoFramesBetweenAsync(output, 11.1d, 11.3d, TestContext.Current.CancellationToken));
            MediaProbeSnapshot snapshot = await probe.ProbeAsync(output, TestContext.Current.CancellationToken);
            Assert.Equal(AudioSeconds, Assert.Single(snapshot.AudioStreams).EndSeconds!.Value, 0.1d);
            Assert.Equal(12d, snapshot.DurationSeconds, 0.1d);
        }
        finally
        {
            Directory.Delete(root, recursive: true);
        }
    }

    [Fact]
    public void BuildArguments_reencodes_video_when_subtitles_are_burned_in()
    {
        ExportPlan plan = new(
            "source.mp4",
            "dub.wav",
            "output.mkv",
            ExportOutputContainer.Mkv,
            BurnInSubtitlePath: "captions.ass",
            SourceLanguage: "en",
            TargetLanguage: "es");

        VideoEncodeProfile softwareProfile = FfmpegVideoEncoderSelector.Resolve(
            VideoEncoderPreference.Software,
            FfmpegVideoEncoderSnapshot.Empty);
        IReadOnlyList<string> arguments = FfmpegMuxCommandBuilder.BuildArguments(plan, softwareProfile);

        Assert.Contains("-vf", arguments);
        Assert.Contains("libx264", arguments);
        Assert.Contains("libopus", arguments);
        Assert.Contains("160k", arguments);
        Assert.DoesNotContain("+faststart", arguments);
        Assert.Contains(arguments, value => value.StartsWith("subtitles='", StringComparison.Ordinal));
    }

    [Fact]
    public void BuildArguments_escapes_subtitle_filter_delimiters_in_burn_in_path()
    {
        ExportPlan plan = new(
            "source.mp4",
            "dub.wav",
            "output.mp4",
            ExportOutputContainer.Mp4,
            BurnInSubtitlePath: Path.Join("folder;bad", "captions[1].ass"),
            SourceLanguage: null,
            TargetLanguage: null);

        IReadOnlyList<string> arguments = FfmpegMuxCommandBuilder.BuildArguments(plan);

        string filter = Assert.Single(arguments, value => value.StartsWith("subtitles='", StringComparison.Ordinal));
        Assert.Contains(@"\;", filter);
        Assert.Contains(@"\[", filter);
        Assert.Contains(@"\]", filter);
    }

    [Fact]
    public void BuildArguments_copy_path_never_uses_hardware_encoders()
    {
        ExportPlan plan = new(
            "source.mp4",
            "dub.wav",
            "output.mp4",
            ExportOutputContainer.Mp4,
            BurnInSubtitlePath: null,
            SourceLanguage: null,
            TargetLanguage: null,
            VideoEncoder: VideoEncoderPreference.Nvenc);

        string joined = string.Join("|", FfmpegMuxCommandBuilder.BuildArguments(plan));

        Assert.DoesNotContain("h264_nvenc", joined, StringComparison.OrdinalIgnoreCase);
        Assert.DoesNotContain("h264_qsv", joined, StringComparison.OrdinalIgnoreCase);
        Assert.DoesNotContain("h264_amf", joined, StringComparison.OrdinalIgnoreCase);
        Assert.DoesNotContain("d3d11va", joined, StringComparison.OrdinalIgnoreCase);
    }

    [Fact]
    public void BuildArguments_burn_in_with_nvenc_profile_uses_nvenc_encoder()
    {
        ExportPlan plan = new(
            "source.mp4",
            "dub.wav",
            "output.mp4",
            ExportOutputContainer.Mp4,
            BurnInSubtitlePath: "captions.ass",
            SourceLanguage: null,
            TargetLanguage: null,
            VideoEncoder: VideoEncoderPreference.Nvenc);

        VideoEncodeProfile profile = FfmpegVideoEncoderSelector.Resolve(
            VideoEncoderPreference.Nvenc,
            SnapshotWithEncoders("h264_nvenc"));

        string joined = string.Join("|", FfmpegMuxCommandBuilder.BuildArguments(plan, profile));

        Assert.Contains("h264_nvenc", joined, StringComparison.OrdinalIgnoreCase);
    }

    [Fact]
    public async Task RenderAsync_rejects_output_path_that_matches_source_before_delete()
    {
        string tempDirectory = Path.Join(Path.GetTempPath(), $"trackdub-mux-tests-{Guid.NewGuid():N}");
        Directory.CreateDirectory(tempDirectory);
        string sourcePath = Path.Join(tempDirectory, "source.mp4");
        string audioPath = Path.Join(tempDirectory, "dub.wav");
        await File.WriteAllBytesAsync(sourcePath, [1, 2, 3], TestContext.Current.CancellationToken);
        await File.WriteAllBytesAsync(audioPath, [4, 5, 6], TestContext.Current.CancellationToken);
        var muxer = new FfmpegMuxer(new RecordingProcessRunner(), ffmpegPath: "ffmpeg");

        try
        {
            InvalidOperationException exception = await Assert.ThrowsAsync<InvalidOperationException>(() =>
                muxer.RenderAsync(
                    new ExportPlan(
                        sourcePath,
                        audioPath,
                        sourcePath,
                        ExportOutputContainer.Mp4,
                        BurnInSubtitlePath: null,
                        SourceLanguage: null,
                        TargetLanguage: null),
                    TestContext.Current.CancellationToken));

            Assert.Contains("must be different", exception.Message);
            Assert.True(File.Exists(sourcePath));
        }
        finally
        {
            Directory.Delete(tempDirectory, recursive: true);
        }
    }

    [Fact]
    public async Task RenderAsync_canceled_before_mux_throws_operation_canceled()
    {
        using var cts = new CancellationTokenSource();
        await cts.CancelAsync();
        string tempDirectory = Path.Join(Path.GetTempPath(), $"trackdub-mux-cancel-{Guid.NewGuid():N}");
        Directory.CreateDirectory(tempDirectory);
        string sourcePath = Path.Join(tempDirectory, "source.mp4");
        string audioPath = Path.Join(tempDirectory, "dub.wav");
        string outputPath = Path.Join(tempDirectory, "out.mp4");
        string ffmpegPath = Path.Join(tempDirectory, OperatingSystem.IsWindows() ? "ffmpeg.exe" : "ffmpeg");
        await File.WriteAllBytesAsync(sourcePath, [1, 2, 3], CancellationToken.None);
        await File.WriteAllBytesAsync(audioPath, [4, 5, 6], CancellationToken.None);
        await File.WriteAllBytesAsync(ffmpegPath, [], CancellationToken.None);
        var muxer = new FfmpegMuxer(new CancelAwareProcessRunner(), ffmpegPath);

        try
        {
            await Assert.ThrowsAnyAsync<OperationCanceledException>(() =>
                muxer.RenderAsync(
                    new ExportPlan(
                        sourcePath,
                        audioPath,
                        outputPath,
                        ExportOutputContainer.Mp4,
                        BurnInSubtitlePath: null,
                        SourceLanguage: null,
                        TargetLanguage: null),
                    cts.Token));
        }
        finally
        {
            Directory.Delete(tempDirectory, recursive: true);
        }
    }

    private static FfmpegVideoEncoderSnapshot SnapshotWithEncoders(params string[] encoders) =>
        new(
            new HashSet<string>(encoders, StringComparer.OrdinalIgnoreCase),
            new HashSet<string>(StringComparer.OrdinalIgnoreCase),
            DateTimeOffset.UtcNow);

    private sealed class CancelAwareProcessRunner : IProcessRunner
    {
        public async Task<ProcessResult> RunAsync(
            string executablePath,
            IReadOnlyList<string> arguments,
            CancellationToken cancellationToken,
            ProcessRunOptions? options = null)
        {
            await Task.Delay(Timeout.InfiniteTimeSpan, cancellationToken).ConfigureAwait(false);
            return new ProcessResult(0, string.Empty, string.Empty);
        }
    }

    private sealed class RecordingProcessRunner : IProcessRunner
    {
        public Task<ProcessResult> RunAsync(
            string executablePath,
            IReadOnlyList<string> arguments,
            CancellationToken cancellationToken,
            ProcessRunOptions? options = null) =>
            Task.FromResult(new ProcessResult(0, string.Empty, string.Empty));
    }
}
