using System.Buffers.Binary;
using Trackdub.Contracts;
using Trackdub.Contracts.Editing;
using Trackdub.Domain.Editing;
using Trackdub.Domain.Media;
using Trackdub.Media.Muxing;
using Trackdub.Media.Process;
using Trackdub.Media.Probe;

namespace Trackdub.Media.Tests;

public sealed class FfmpegSequenceRendererTests
{
    private const int PcmSampleRate = 48_000;

    [RequiresFfmpegAndFfprobeFact]
    public async Task RenderAsync_burns_multilingual_subtitles_in_sequence()
    {
        using RealMediaFixture fixture = await RealMediaFixture.CreateAsync(TestContext.Current.CancellationToken);
        Guid projectId = Guid.NewGuid();
        Guid sourceId = Guid.NewGuid();
        Guid placementId = Guid.NewGuid();
        var sequence = new SequenceDocument(
            SequenceDocument.CurrentVersion, projectId, new SequenceFrame(64, 64),
            [new SequenceSource(sourceId, projectId, Guid.NewGuid(), null, 1.25, 64, 64)],
            [new SequencePlacement(placementId, sourceId, 0, 1, new SequenceCrop())]);
        string subtitles = Path.Join(fixture.Root, "captions.srt");
        await File.WriteAllTextAsync(subtitles,
            "1\n00:00:00,000 --> 00:00:01,000\nनमस्ते दुनिया\nこんにちは世界\n",
            TestContext.Current.CancellationToken);
        var plan = new SequenceExportPlan(sequence,
            new Dictionary<Guid, SequenceRenderPlacementAssets> { [placementId] = new(fixture.SourcePath, null) },
            Path.Join(fixture.Root, "subtitled.mp4"), ExportOutputContainer.Mp4,
            AudioMode: SequenceExportAudioMode.None, VideoEncoder: VideoEncoderPreference.Software,
            OutputFrameRate: 24, BurnInSubtitlePath: subtitles);

        SequenceExportRenderResult result = await new FfmpegSequenceRenderer(fixture.Probe, fixture.FfmpegPath)
            .RenderAsync(plan, TestContext.Current.CancellationToken);
        Assert.True(new FileInfo(result.OutputPath).Length > 0);
        Assert.DoesNotContain(result.Warnings, warning => warning.Contains("subtitle characters", StringComparison.Ordinal));
    }

    [RequiresFfmpegAndFfprobeFact]
    public async Task RenderAsync_renders_duplicate_source_ranges_with_linked_audio()
    {
        using RealMediaFixture fixture = await RealMediaFixture.CreateAsync(TestContext.Current.CancellationToken);
        Guid projectId = Guid.NewGuid();
        Guid sourceId = Guid.NewGuid();
        Guid firstPlacementId = Guid.NewGuid();
        Guid secondPlacementId = Guid.NewGuid();
        var sequence = new SequenceDocument(
            SequenceDocument.CurrentVersion,
            projectId,
            new SequenceFrame(64, 64),
            [new SequenceSource(sourceId, projectId, Guid.NewGuid(), null, 1.25, 64, 64)],
            [
                new SequencePlacement(firstPlacementId, sourceId, 0, 0.5, new SequenceCrop()),
                new SequencePlacement(secondPlacementId, sourceId, 0.5, 1, new SequenceCrop(1.5, 0.75, 0.5))
            ]);
        string outputPath = Path.Join(fixture.Root, "sequence-output.mp4");
        var plan = new SequenceExportPlan(
            sequence,
            new Dictionary<Guid, SequenceRenderPlacementAssets>
            {
                [firstPlacementId] = new(fixture.SourcePath, fixture.SourcePath),
                [secondPlacementId] = new(fixture.SourcePath, fixture.SourcePath)
            },
            outputPath,
            ExportOutputContainer.Mp4,
            AudioMode: SequenceExportAudioMode.Dubbed,
            VideoEncoder: VideoEncoderPreference.Software,
            OutputFrameRate: 24);
        var renderer = new FfmpegSequenceRenderer(fixture.Probe, fixture.FfmpegPath);

        SequenceExportRenderResult result = await renderer.RenderAsync(plan, TestContext.Current.CancellationToken);
        MediaProbeSnapshot rendered = await fixture.Probe.ProbeAsync(result.OutputPath, TestContext.Current.CancellationToken);

        Assert.True(File.Exists(result.OutputPath));
        Assert.Equal(64, Assert.Single(rendered.VideoStreams).Width);
        Assert.Equal(64, Assert.Single(rendered.VideoStreams).Height);
        Assert.Single(rendered.AudioStreams);
        Assert.InRange(rendered.DurationSeconds, 0.9, 1.1);
    }

    [RequiresFfmpegAndFfprobeFact]
    public async Task RenderAsync_keeps_original_audio_from_each_video_input()
    {
        using RealMediaFixture fixture = await RealMediaFixture.CreateAsync(TestContext.Current.CancellationToken);
        Guid projectId = Guid.NewGuid();
        Guid sourceId = Guid.NewGuid();
        Guid placementId = Guid.NewGuid();
        var sequence = new SequenceDocument(
            SequenceDocument.CurrentVersion,
            projectId,
            new SequenceFrame(64, 64),
            [new SequenceSource(sourceId, projectId, Guid.NewGuid(), null, 1.25, 64, 64)],
            [new SequencePlacement(placementId, sourceId, 0.25, 1.0, new SequenceCrop())]);
        var plan = new SequenceExportPlan(
            sequence,
            new Dictionary<Guid, SequenceRenderPlacementAssets>
            {
                [placementId] = new(fixture.SourcePath, AudioPath: null)
            },
            Path.Join(fixture.Root, "original-audio-sequence.mp4"),
            ExportOutputContainer.Mp4,
            AudioMode: SequenceExportAudioMode.OriginalSource,
            VideoEncoder: VideoEncoderPreference.Software,
            OutputFrameRate: 24);
        var renderer = new FfmpegSequenceRenderer(fixture.Probe, fixture.FfmpegPath);

        SequenceExportRenderResult result = await renderer.RenderAsync(plan, TestContext.Current.CancellationToken);
        MediaProbeSnapshot rendered = await fixture.Probe.ProbeAsync(result.OutputPath, TestContext.Current.CancellationToken);

        Assert.Single(rendered.VideoStreams);
        Assert.Single(rendered.AudioStreams);
        Assert.InRange(rendered.DurationSeconds, 0.7, 0.8);
    }

    [RequiresFfmpegAndFfprobeFact]
    public async Task RenderAsync_original_audio_keeps_delayed_tone_at_the_source_time()
    {
        (double duration, byte[] pcm) = await RenderDelayedAudioCutAsync(
            0.25, 1.75, TestContext.Current.CancellationToken);
        Assert.InRange(duration, 1.4, 1.6);

        double earlyRms = MeasurePcmRms(pcm, 0.10, 0.60);
        double toneRms = MeasurePcmRms(pcm, 0.90, 1.20);
        Assert.True(
            earlyRms < 0.005 && toneRms > 0.025,
            FormattableString.Invariant(
                $"Expected RMS < 0.005 at 0.10-0.60 s and > 0.025 at 0.90-1.20 s; measured {earlyRms:F6} and {toneRms:F6}, respectively."));
    }

    [RequiresFfmpegAndFfprobeFact]
    public async Task RenderAsync_original_audio_handles_nonzero_container_start()
    {
        (double duration, byte[] pcm) = await RenderDelayedAudioCutAsync(
            0.25, 1.75, TestContext.Current.CancellationToken, containerStartSeconds: 5);
        Assert.InRange(duration, 1.4, 1.6);

        double earlyRms = MeasurePcmRms(pcm, 0.10, 0.60);
        double toneRms = MeasurePcmRms(pcm, 0.90, 1.20);
        Assert.True(
            earlyRms < 0.005 && toneRms > 0.025,
            FormattableString.Invariant(
                $"Expected RMS < 0.005 at 0.10-0.60 s and > 0.025 at 0.90-1.20 s; measured {earlyRms:F6} and {toneRms:F6}, respectively."));
    }

    [RequiresFfmpegAndFfprobeFact]
    public async Task RenderAsync_original_audio_accepts_a_later_cut_on_a_delayed_track()
    {
        (double duration, byte[] pcm) = await RenderDelayedAudioCutAsync(
            1.25, 2.50, TestContext.Current.CancellationToken);
        Assert.InRange(duration, 1.15, 1.35);

        double earlyRms = MeasurePcmRms(pcm, 0.10, 0.40);
        double lateRms = MeasurePcmRms(pcm, 0.90, 1.10);
        Assert.True(
            earlyRms > 0.025 && lateRms > 0.025,
            FormattableString.Invariant(
                $"Expected RMS > 0.025 at 0.10-0.40 s and 0.90-1.10 s; measured {earlyRms:F6} and {lateRms:F6}, respectively."));
    }

    private static async Task<(double DurationSeconds, byte[] Pcm)> RenderDelayedAudioCutAsync(
        double sourceInSeconds,
        double sourceOutSeconds,
        CancellationToken cancellationToken,
        int containerStartSeconds = 0)
    {
        using RealMediaFixture fixture = await RealMediaFixture.CreateAsync(cancellationToken, delayedAudioContainerStartSeconds: containerStartSeconds);
        MediaProbeSnapshot source = await fixture.Probe.ProbeAsync(fixture.SourcePath, cancellationToken);
        MediaAudioStream sourceAudio = Assert.Single(source.AudioStreams);
        Assert.InRange(sourceAudio.DurationSeconds, 1.95, 2.05);
        Assert.InRange(sourceAudio.EndSeconds ?? 0d, 2.95, 3.05);

        Guid projectId = Guid.NewGuid();
        Guid sourceId = Guid.NewGuid();
        Guid placementId = Guid.NewGuid();
        var sequence = new SequenceDocument(
            SequenceDocument.CurrentVersion,
            projectId,
            new SequenceFrame(64, 64),
            [new SequenceSource(sourceId, projectId, Guid.NewGuid(), null, 3, 64, 64)],
            [new SequencePlacement(placementId, sourceId, sourceInSeconds, sourceOutSeconds, new SequenceCrop())]);
        var plan = new SequenceExportPlan(
            sequence,
            new Dictionary<Guid, SequenceRenderPlacementAssets>
            {
                [placementId] = new(fixture.SourcePath, AudioPath: null)
            },
            Path.Join(fixture.Root, "delayed-audio-sequence.mp4"),
            ExportOutputContainer.Mp4,
            AudioMode: SequenceExportAudioMode.OriginalSource,
            VideoEncoder: VideoEncoderPreference.Software,
            OutputFrameRate: 24);
        var renderer = new FfmpegSequenceRenderer(fixture.Probe, fixture.FfmpegPath);

        SequenceExportRenderResult result = await renderer.RenderAsync(plan, cancellationToken);
        MediaProbeSnapshot rendered = await fixture.Probe.ProbeAsync(result.OutputPath, cancellationToken);

        string pcmPath = Path.Join(fixture.Root, "rendered-audio.pcm");
        ProcessResult decode = await new ProcessRunner().RunAsync(
            fixture.FfmpegPath,
            [
                "-hide_banner", "-loglevel", "error", "-i", result.OutputPath,
                "-map", "0:a:0", "-ac", "1", "-ar", "48000", "-f", "s16le", pcmPath
            ],
            cancellationToken,
            new ProcessRunOptions(Timeout: TimeSpan.FromSeconds(30)));
        Assert.True(decode.ExitCode == 0, $"ffmpeg failed to decode rendered audio: {decode.StandardError}");
        byte[] pcm = await File.ReadAllBytesAsync(pcmPath, cancellationToken);
        return (rendered.DurationSeconds, pcm);
    }

    [Fact]
    public async Task RenderAsync_publishes_completed_output_and_preserves_existing_output_on_failure()
    {
        string root = CreateTestDirectory();
        try
        {
            var files = new RendererTestFiles(root);
            await File.WriteAllBytesAsync(files.SourcePath, [1, 2, 3], TestContext.Current.CancellationToken);
            await File.WriteAllBytesAsync(files.DubPath, [4, 5, 6], TestContext.Current.CancellationToken);
            await File.WriteAllBytesAsync(files.FfmpegPath, [7], TestContext.Current.CancellationToken);
            await File.WriteAllBytesAsync(files.OutputPath, [8, 9], TestContext.Current.CancellationToken);

            var failingRunner = new RecordingProcessRunner((_, _, _) =>
                Task.FromResult(new ProcessResult(1, string.Empty, "render failed")));
            FfmpegSequenceRenderer failingRenderer = CreateRenderer(failingRunner, files);

            await Assert.ThrowsAsync<InvalidOperationException>(() =>
                failingRenderer.RenderAsync(
                    CreatePlan(files),
                    TestContext.Current.CancellationToken));

            Assert.Equal(new byte[] { 8, 9 }, await File.ReadAllBytesAsync(files.OutputPath, TestContext.Current.CancellationToken));
            Assert.Empty(Directory.GetFiles(root, "*.partial.mp4"));

            var successfulRunner = new RecordingProcessRunner(async (arguments, _, cancellationToken) =>
            {
                string temporaryOutput = arguments[^1];
                await File.WriteAllBytesAsync(temporaryOutput, [10, 11, 12], cancellationToken);
                return new ProcessResult(0, string.Empty, string.Empty);
            });
            FfmpegSequenceRenderer successfulRenderer = CreateRenderer(successfulRunner, files);

            SequenceExportRenderResult result = await successfulRenderer.RenderAsync(
                CreatePlan(files),
                TestContext.Current.CancellationToken);

            Assert.Equal(files.OutputPath, result.OutputPath);
            Assert.Equal(new byte[] { 10, 11, 12 }, await File.ReadAllBytesAsync(files.OutputPath, TestContext.Current.CancellationToken));
            Assert.Empty(Directory.GetFiles(root, "*.partial.mp4"));
            Assert.Single(successfulRunner.Calls);
        }
        finally
        {
            Directory.Delete(root, recursive: true);
        }
    }

    [Fact]
    public async Task RenderAsync_rejects_audio_that_does_not_cover_the_selected_source_range()
    {
        string root = CreateTestDirectory();
        try
        {
            var files = new RendererTestFiles(root);
            await File.WriteAllBytesAsync(files.SourcePath, [1], TestContext.Current.CancellationToken);
            await File.WriteAllBytesAsync(files.DubPath, [2], TestContext.Current.CancellationToken);
            await File.WriteAllBytesAsync(files.FfmpegPath, [3], TestContext.Current.CancellationToken);

            var mediaProbe = new FixedMediaProbe(audioDurationSeconds: 3);
            var runner = new RecordingProcessRunner((_, _, _) =>
                Task.FromResult(new ProcessResult(0, string.Empty, string.Empty)));
            var renderer = new FfmpegSequenceRenderer(
                runner,
                mediaProbe,
                new EmptyVideoEncoderCapabilities(),
                gpuHintProvider: null,
                files.FfmpegPath);

            InvalidDataException exception = await Assert.ThrowsAsync<InvalidDataException>(() =>
                renderer.RenderAsync(
                    CreatePlan(files with { OutputFileName = "output.mp4" }),
                    TestContext.Current.CancellationToken));

            Assert.Contains("ends before the selected source range", exception.Message);
            Assert.Empty(runner.Calls);
        }
        finally
        {
            Directory.Delete(root, recursive: true);
        }
    }

    [Fact]
    public async Task RenderAsync_rejects_original_audio_when_a_source_has_no_audio_stream()
    {
        string root = CreateTestDirectory();
        try
        {
            var files = new RendererTestFiles(root);
            await File.WriteAllBytesAsync(files.SourcePath, [1], TestContext.Current.CancellationToken);
            await File.WriteAllBytesAsync(files.FfmpegPath, [2], TestContext.Current.CancellationToken);

            var runner = new RecordingProcessRunner((_, _, _) =>
                Task.FromResult(new ProcessResult(0, string.Empty, string.Empty)));
            var renderer = new FfmpegSequenceRenderer(
                runner,
                new FixedMediaProbe(audioDurationSeconds: 0, includeAudio: false),
                new EmptyVideoEncoderCapabilities(),
                gpuHintProvider: null,
                files.FfmpegPath);

            InvalidDataException exception = await Assert.ThrowsAsync<InvalidDataException>(() =>
                renderer.RenderAsync(
                    CreatePlan(files with { OutputFileName = "output.mp4" }, includeDub: false) with
                    {
                        AudioMode = SequenceExportAudioMode.OriginalSource
                    },
                    TestContext.Current.CancellationToken));

            Assert.Contains("Original source audio", exception.Message);
            Assert.Empty(runner.Calls);
        }
        finally
        {
            Directory.Delete(root, recursive: true);
        }
    }

    [Theory]
    [InlineData(0d, 3d, false)]
    [InlineData(4d, null, false)]
    [InlineData(4d, double.PositiveInfinity, false)]
    [InlineData(4d, 0d, false)]
    [InlineData(0d, null, true)]
    public async Task RenderAsync_original_audio_validates_coverage_using_the_first_mapped_track(
        double durationSeconds,
        double? endSeconds,
        bool coversCut)
    {
        CancellationToken cancellationToken = TestContext.Current.CancellationToken;
        string root = CreateTestDirectory();
        try
        {
            var files = new RendererTestFiles(root);
            await File.WriteAllBytesAsync(files.SourcePath, [1], cancellationToken);
            await File.WriteAllBytesAsync(files.FfmpegPath, [2], cancellationToken);
            var runner = new RecordingProcessRunner(async (arguments, _, token) =>
            {
                await File.WriteAllBytesAsync(arguments[^1], [3], token);
                return new ProcessResult(0, string.Empty, string.Empty);
            });
            var renderer = new FfmpegSequenceRenderer(
                runner,
                new FixedMediaProbe(
                    [
                        new MediaAudioStream(0, "aac", 2, 48_000, durationSeconds, endSeconds),
                        new MediaAudioStream(1, "aac", 2, 48_000, 20, 20)
                    ]),
                new EmptyVideoEncoderCapabilities(),
                gpuHintProvider: null,
                files.FfmpegPath);
            SequenceExportPlan plan = CreatePlan(files, includeDub: false) with
            {
                AudioMode = SequenceExportAudioMode.OriginalSource
            };

            if (coversCut)
            {
                await renderer.RenderAsync(plan, cancellationToken);
                Assert.Single(runner.Calls);
            }
            else
            {
                InvalidDataException exception = await Assert.ThrowsAsync<InvalidDataException>(() =>
                    renderer.RenderAsync(plan, cancellationToken));
                Assert.Contains("Original source audio", exception.Message);
                Assert.Contains("does not contain the selected source range", exception.Message);
                Assert.Empty(runner.Calls);
            }
        }
        finally
        {
            Directory.Delete(root, recursive: true);
        }
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public async Task RenderAsync_handles_gpu_discovery_failure_and_propagates_cancellation(bool cancel)
    {
        string root = CreateTestDirectory();
        try
        {
            var files = new RendererTestFiles(root);
            await File.WriteAllBytesAsync(files.SourcePath, [1], TestContext.Current.CancellationToken);
            await File.WriteAllBytesAsync(files.DubPath, [2], TestContext.Current.CancellationToken);
            await File.WriteAllBytesAsync(files.FfmpegPath, [3], TestContext.Current.CancellationToken);
            var runner = new RecordingProcessRunner(async (args, _, token) =>
            {
                await File.WriteAllBytesAsync(args[^1], [4], token);
                return new ProcessResult(0, string.Empty, string.Empty);
            });
            var renderer = new FfmpegSequenceRenderer(runner, new FixedMediaProbe(20),
                new EmptyVideoEncoderCapabilities(), new FailingGpuHintProvider(cancel), files.FfmpegPath);
            SequenceExportPlan plan = CreatePlan(files) with { VideoEncoder = VideoEncoderPreference.Auto };

            if (cancel)
            {
                await Assert.ThrowsAnyAsync<OperationCanceledException>(() => renderer.RenderAsync(plan, TestContext.Current.CancellationToken));
                Assert.Empty(runner.Calls);
            }
            else
            {
                await renderer.RenderAsync(plan, TestContext.Current.CancellationToken);
                Assert.Contains("libx264", Assert.Single(runner.Calls));
            }
        }
        finally
        {
            Directory.Delete(root, recursive: true);
        }
    }

    private sealed class FailingGpuHintProvider(bool cancel) : IMediaGpuHintProvider
    {
        public Task<MediaGpuHint> GetCurrentAsync(CancellationToken cancellationToken = default) =>
            cancel ? throw new OperationCanceledException() : throw new InvalidOperationException("discovery failed");
    }

    private static FfmpegSequenceRenderer CreateRenderer(RecordingProcessRunner runner, RendererTestFiles files) =>
        new(
            runner,
            new FixedMediaProbe(audioDurationSeconds: 20),
            new EmptyVideoEncoderCapabilities(),
            gpuHintProvider: null,
            files.FfmpegPath);

    private static SequenceExportPlan CreatePlan(RendererTestFiles files, bool includeDub = true)
    {
        Guid projectId = Guid.NewGuid();
        Guid sourceId = Guid.NewGuid();
        Guid placementId = Guid.NewGuid();
        var sequence = new SequenceDocument(
            SequenceDocument.CurrentVersion,
            projectId,
            new SequenceFrame(1920, 1080),
            [new SequenceSource(sourceId, projectId, Guid.NewGuid(), null, 10, 1920, 1080)],
            [new SequencePlacement(placementId, sourceId, 0, 5, new SequenceCrop())]);

        return new SequenceExportPlan(
            sequence,
            new Dictionary<Guid, SequenceRenderPlacementAssets>
            {
                [placementId] = new(files.SourcePath, includeDub ? files.DubPath : null)
            },
            files.OutputPath,
            ExportOutputContainer.Mp4,
            AudioMode: SequenceExportAudioMode.Dubbed,
            VideoEncoder: VideoEncoderPreference.Software);
    }

    private static string CreateTestDirectory()
    {
        string path = Path.Join(Path.GetTempPath(), $"trackdub-sequence-export-{Guid.NewGuid():N}");
        Directory.CreateDirectory(path);
        return path;
    }

    private static double MeasurePcmRms(ReadOnlySpan<byte> pcm, double startSeconds, double endSeconds)
    {
        int firstSample = (int)Math.Round(startSeconds * PcmSampleRate);
        int endSample = (int)Math.Round(endSeconds * PcmSampleRate);
        Assert.True(
            pcm.Length >= endSample * sizeof(short),
            FormattableString.Invariant($"Decoded audio is shorter than the {endSeconds:F2} s analysis window."));

        double sumSquares = 0;
        for (int sampleIndex = firstSample; sampleIndex < endSample; sampleIndex++)
        {
            double sample = BinaryPrimitives.ReadInt16LittleEndian(pcm[(sampleIndex * sizeof(short))..]) / 32768.0;
            sumSquares += sample * sample;
        }

        return Math.Sqrt(sumSquares / (endSample - firstSample));
    }

    private sealed record RendererTestFiles(string Root)
    {
        public string DubFileName { get; init; } = "dub.wav";

        public string OutputFileName { get; init; } = "delivery.mp4";

        public string SourcePath => Path.Join(Root, "source.mp4");

        public string DubPath => Path.Join(Root, DubFileName);

        public string FfmpegPath => Path.Join(Root, "ffmpeg.exe");

        public string OutputPath => Path.Join(Root, OutputFileName);
    }

    private sealed class RealMediaFixture : IDisposable
    {
        public required string Root { get; init; }

        public required string SourcePath { get; init; }

        public required string FfmpegPath { get; init; }

        public required FfmpegMediaProbe Probe { get; init; }

        public static async Task<RealMediaFixture> CreateAsync(CancellationToken cancellationToken, int? delayedAudioContainerStartSeconds = null)
        {
            string root = CreateTestDirectory();
            try
            {
                string ffmpegPath = FfmpegToolResolver.TryResolveExecutableForCurrentProcess(
                    null,
                    "TRACKDUB_FFMPEG_PATH",
                    ["ffmpeg.exe", "ffmpeg"],
                    allowAutoDownload: false)!;
                string ffprobePath = FfmpegToolResolver.TryResolveExecutableForCurrentProcess(
                    null,
                    "TRACKDUB_FFPROBE_PATH",
                    ["ffprobe.exe", "ffprobe"],
                    allowAutoDownload: false)!;
                string sourcePath = delayedAudioContainerStartSeconds is int containerStartSeconds
                    ? await CreateDelayedAudioSourceAsync(root, ffmpegPath, containerStartSeconds, cancellationToken)
                    : await MediaFixtureFactory.CreateSampleVideoAsync(root, cancellationToken);
                return new RealMediaFixture
                {
                    Root = root,
                    SourcePath = sourcePath,
                    FfmpegPath = ffmpegPath,
                    Probe = new FfmpegMediaProbe(ffmpegPath, ffprobePath)
                };
            }
            catch
            {
                Directory.Delete(root, recursive: true);
                throw;
            }
        }

        private static async Task<string> CreateDelayedAudioSourceAsync(
            string root,
            string ffmpegPath,
            int containerStartSeconds,
            CancellationToken cancellationToken)
        {
            string sourcePath = Path.Join(root, "delayed-audio-source.mp4");
            ProcessResult create = await new ProcessRunner().RunAsync(
                ffmpegPath,
                [
                    "-hide_banner", "-loglevel", "error",
                    "-f", "lavfi", "-i", "color=blue:s=64x64:r=24:d=3",
                    "-itsoffset", "1", "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=2",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac",
                    "-output_ts_offset", containerStartSeconds.ToString(System.Globalization.CultureInfo.InvariantCulture), sourcePath
                ],
                cancellationToken,
                new ProcessRunOptions(Timeout: TimeSpan.FromSeconds(30)));
            Assert.True(create.ExitCode == 0, $"ffmpeg failed to create delayed-audio source: {create.StandardError}");
            return sourcePath;
        }

        public void Dispose() => Directory.Delete(Root, recursive: true);
    }

    private sealed class RecordingProcessRunner(
        Func<IReadOnlyList<string>, ProcessRunOptions?, CancellationToken, Task<ProcessResult>> runAsync)
        : IProcessRunner
    {
        public List<IReadOnlyList<string>> Calls { get; } = [];

        public Task<ProcessResult> RunAsync(
            string executablePath,
            IReadOnlyList<string> arguments,
            CancellationToken cancellationToken,
            ProcessRunOptions? options = null)
        {
            Calls.Add(arguments);
            return runAsync(arguments, options, cancellationToken);
        }
    }

    private sealed class FixedMediaProbe(IReadOnlyList<MediaAudioStream> audioStreams) : IMediaProbe
    {
        public FixedMediaProbe(double audioDurationSeconds, bool includeAudio = true)
            : this(includeAudio ? [new MediaAudioStream(0, "pcm_s16le", 2, 48_000, audioDurationSeconds)] : [])
        {
        }

        public Task<MediaProbeSnapshot> ProbeAsync(string sourcePath, CancellationToken cancellationToken)
        {
            _ = sourcePath;
            cancellationToken.ThrowIfCancellationRequested();
            return Task.FromResult(new MediaProbeSnapshot(
                "mp4",
                "test media",
                20,
                null,
                audioStreams,
                [new MediaVideoStream(0, "h264", 1920, 1080, 30, 20)]));
        }
    }

    private sealed class EmptyVideoEncoderCapabilities : IFfmpegVideoEncoderCapabilities
    {
        public FfmpegVideoEncoderSnapshot GetSnapshot() => FfmpegVideoEncoderSnapshot.Empty;

        public Task<FfmpegVideoEncoderSnapshot> RefreshAsync(CancellationToken cancellationToken = default) =>
            Task.FromResult(FfmpegVideoEncoderSnapshot.Empty);
    }
}
