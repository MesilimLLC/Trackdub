using Trackdub.Contracts;
using Trackdub.Media.Muxing;
using Trackdub.Media.Process;

namespace Trackdub.Media.Tests;

public sealed class SubtitleFontExportTests
{
    [RequiresFfmpegAndFfprobeFact]
    public async Task RenderAsync_burns_multilingual_subtitles_without_missing_glyphs()
    {
        string root = Directory.CreateTempSubdirectory("trackdub-subtitle-fonts-").FullName;
        try
        {
            string ffmpeg = new FfmpegToolResolver().ResolveFfmpegPath();
            string source = Path.Join(root, "source.mp4");
            string audio = Path.Join(root, "audio.wav");
            string subtitles = Path.Join(root, "captions.srt");
            string output = Path.Join(root, "output.mp4");
            await File.WriteAllTextAsync(subtitles,
                "1\n00:00:00,000 --> 00:00:01,800\nHello world\nمرحبا بالعالم\nשלום עולם\nनमस्ते दुनिया\nこんにちは世界\n",
                TestContext.Current.CancellationToken);
            var runner = new ProcessRunner();
            ProcessResult video = await runner.RunAsync(ffmpeg,
                ["-y", "-v", "error", "-f", "lavfi", "-i", "color=c=black:s=640x360:r=10:d=2", "-c:v", "libx264", source],
                TestContext.Current.CancellationToken);
            Assert.True(video.ExitCode == 0, video.StandardError);
            ProcessResult sound = await runner.RunAsync(ffmpeg,
                ["-y", "-v", "error", "-f", "lavfi", "-i", "sine=frequency=440:duration=2", audio],
                TestContext.Current.CancellationToken);
            Assert.True(sound.ExitCode == 0, sound.StandardError);

            ExportRenderResult result = await new FfmpegMuxer(runner, ffmpeg).RenderAsync(
                new ExportPlan(source, audio, output, ExportOutputContainer.Mp4, subtitles, null, null,
                    VideoEncoder: VideoEncoderPreference.Software), TestContext.Current.CancellationToken);
            Assert.True(File.Exists(output));
            Assert.DoesNotContain(result.Warnings, warning => warning.Contains("subtitle characters", StringComparison.Ordinal));
            Assert.True(new FileInfo(output).Length > 0);
            string pixels = Path.Join(root, "frame.gray");
            ProcessResult frame = await runner.RunAsync(ffmpeg,
                ["-y", "-v", "error", "-i", output, "-frames:v", "1", "-pix_fmt", "gray", "-f", "rawvideo", pixels],
                TestContext.Current.CancellationToken);
            Assert.True(frame.ExitCode == 0, frame.StandardError);
            byte[] image = await File.ReadAllBytesAsync(pixels, TestContext.Current.CancellationToken);
            Assert.True(image.Count(static pixel => pixel > 200) > 10, "Expected visible subtitle pixels on the black frame.");
        }
        finally
        {
            Directory.Delete(root, recursive: true);
        }
    }

    [Fact]
    public void Missing_glyph_diagnostic_is_reported_to_the_caller()
    {
        var warnings = new List<string>();
        SubtitleFontConfiguration.AddWarnings("captions.ass", "fontselect: failed to find any fallback with glyph 0x1234", warnings);
        Assert.Single(warnings);
    }
}
