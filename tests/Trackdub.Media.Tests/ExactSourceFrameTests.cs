using System.Buffers.Binary;
using System.Diagnostics;
using System.Security.Cryptography;
using System.Text.RegularExpressions;
using Trackdub.Contracts.VisualTracking;
using Trackdub.Domain.VisualTracking;
using Trackdub.Media.Extraction;
using Trackdub.Media.Process;

namespace Trackdub.Media.Tests;

public sealed class ExactSourceFrameTests : IDisposable
{
    private readonly string root = Directory.CreateTempSubdirectory("trackdub-exact-session-test-").FullName;
    private static CancellationToken Token => TestContext.Current.CancellationToken;

    [Fact]
    public async Task OpenProbesOnceAndEnumerationIsCached()
    {
        var (decoder, runner, source, path) = Make();
        await using var session = await decoder.OpenSessionAsync(path, source, Token);
        Assert.Equal(1, runner.Calls.Count(c => c.Contains("-show_streams")));

        Assert.Equal([120, 160, 200], await session.EnumerateFramePtsAsync(Token));
        Assert.Equal([120, 160, 200], await session.EnumerateFramePtsAsync(Token));
        Assert.Equal(1, runner.Calls.Count(c => c.Contains("-show_frames")));
        await session.CompleteAsync(Token);
    }

    [Fact]
    public async Task DecodeUsesOneProcessForTheRequestedUnionAndExactPts()
    {
        var (decoder, runner, source, path) = Make();
        await using var session = await decoder.OpenSessionAsync(path, source, Token);
        var frames = new List<SourceRgbaFrame>();
        await foreach (var frame in session.DecodeFramesAsync([120, 200], Token))
        {
            frames.Add(frame);
        }

        Assert.Equal([120, 200], frames.Select(f => f.Pts));
        Assert.All(frames, frame => Assert.Equal(source.Width * source.Height * 4, frame.Pixels.Length));
        var decode = Assert.Single(runner.Calls, c => c.Contains("rawvideo"));
        string filter = Assert.Single(runner.FilterGraphs);
        Assert.Contains(@"eq(pts\,120)+eq(pts\,200)", filter, StringComparison.Ordinal);
        Assert.DoesNotContain("gte", filter, StringComparison.Ordinal);
        Assert.Equal(1, runner.Calls.Count(c => c.Contains("rawvideo")));
        await session.CompleteAsync(Token);
    }

    [Fact]
    public async Task MaximumFrameSelectionUsesAFilterFileInsteadOfTheCommandLine()
    {
        var (decoder, runner, source, path) = Make();
        long[] requested = Enumerable.Range(0, FfmpegSemanticSourceDecoder.MaxSessionFrames)
            .Select(index => (long)index).ToArray();
        runner.Timeline = string.Join('\n', requested) + "\n";
        await using var session = await decoder.OpenSessionAsync(path, source, Token);
        int decoded = 0;
        await foreach (var frame in session.DecodeFramesAsync(requested, Token))
        {
            Assert.Equal(requested[decoded], frame.Pts);
            decoded++;
        }

        Assert.Equal(requested.Length, decoded);
        var invocation = Assert.Single(runner.Calls, c => c.Contains("rawvideo"));
        Assert.Contains("-/filter:v", invocation);
        Assert.DoesNotContain("-vf", invocation);
        Assert.DoesNotContain(invocation, argument =>
            argument.StartsWith("select=", StringComparison.Ordinal));
        string filter = Assert.Single(runner.FilterGraphs);
        Assert.Contains(@"between(pts\,0\,9999)", filter, StringComparison.Ordinal);
        Assert.True(filter.Length < 32_767);
        await session.CompleteAsync(Token);
    }

    [Fact]
    public async Task SparseFrameSelectionUsesBoundedFileBackedInvocations()
    {
        var (decoder, runner, source, path) = Make();
        long[] timeline = Enumerable.Range(0, 10_000).Select(index => (long)index).ToArray();
        long[] requested = Enumerable.Range(0, 5_000).Select(index => (long)index * 2).ToArray();
        runner.Timeline = string.Join('\n', timeline) + "\n";
        await using var session = await decoder.OpenSessionAsync(path, source, Token);
        int decoded = 0;
        await foreach (var frame in session.DecodeFramesAsync(requested, Token))
        {
            Assert.Equal(requested[decoded], frame.Pts);
            decoded++;
        }

        Assert.Equal(requested.Length, decoded);
        var invocations = runner.Calls.Where(c => c.Contains("rawvideo")).ToArray();
        Assert.True(invocations.Length > 1);
        Assert.All(invocations, invocation =>
        {
            Assert.Contains("-/filter:v", invocation);
            Assert.DoesNotContain("-vf", invocation);
            Assert.DoesNotContain(invocation, argument =>
                argument.StartsWith("select=", StringComparison.Ordinal));
        });
        Assert.All(runner.FilterGraphs, filter => Assert.True(filter.Length < 32_767));
        await session.CompleteAsync(Token);
    }

    [Fact]
    public async Task LargeExportUsesBoundedFileBackedFilterInvocations()
    {
        var (decoder, runner, source, path) = Make();
        long[] timeline = Enumerable.Range(0, 130).Select(index => (long)index).ToArray();
        long[] requested = Enumerable.Range(0, 65).Select(index => (long)index * 2).ToArray();
        runner.Timeline = string.Join('\n', timeline) + "\n";
        await using var session = await decoder.OpenSessionAsync(path, source, Token);
        string destination = Path.Join(root, "export-many");

        var files = await session.ExportFramesAsync(requested, destination, Token);

        Assert.Equal(requested, files.Select(file => file.SourcePts));
        Assert.All(files, file => Assert.True(File.Exists(file.Path)));
        Assert.Equal(65, Directory.GetFiles(destination, "frame-*.png").Length);
        Assert.Single(Directory.GetFiles(destination, "manifest-*.json"));
        Assert.True(runner.Calls.Count(c => c.Contains("image2")) > 1);
        Assert.All(runner.Calls.Where(c => c.Contains("image2")), invocation =>
        {
            Assert.Contains("-/filter:v", invocation);
            Assert.DoesNotContain("-vf", invocation);
        });
        Assert.All(runner.FilterGraphs, filter => Assert.True(filter.Length < 32_767));
        await session.CompleteAsync(Token);
    }

    [Fact]
    public async Task DecodeRejectsPtsOutsideTheEnumeratedTimelineBeforeStartingFfmpeg()
    {
        var (decoder, runner, source, path) = Make();
        await using var session = await decoder.OpenSessionAsync(path, source, Token);
        await Assert.ThrowsAsync<InvalidDataException>(async () =>
        {
            await foreach (var _ in session.DecodeFramesAsync([120, 121], Token))
            {
                // Enumeration is the operation under test; the expected exception stops it.
            }
        });
        Assert.DoesNotContain(runner.Calls, c => c.Contains("rawvideo"));
    }

    [Fact]
    public async Task DecodeRejectsWrongGeometryInTheFrameProof()
    {
        var (decoder, runner, source, path) = Make();
        runner.GeometryOverride = (source.Width * 2, source.Height);
        await using var session = await decoder.OpenSessionAsync(path, source, Token);
        await Assert.ThrowsAsync<InvalidDataException>(async () =>
        {
            await foreach (var _ in session.DecodeFramesAsync([120], Token))
            {
                // Drain the sequence; geometry validation fails before a valid frame is yielded.
            }
        });
    }

    [Fact]
    public async Task LateRangeUsesInputSeekBeforeTheSingleDecode()
    {
        var (decoder, runner, source, path) = Make();
        runner.Timeline = "5000\n6000\n";
        await using var session = await decoder.OpenSessionAsync(path, source, Token);
        await foreach (var _ in session.DecodeFramesAsync([5000, 6000], Token))
        {
            // Drain the decode so the seek arguments can be inspected.
        }
        var decode = Assert.Single(runner.Calls, c => c.Contains("rawvideo"));
        int seek = Index(decode, "-ss");
        int input = Index(decode, "-i");
        Assert.True(seek >= 0 && seek < input);
        Assert.Equal("4", decode[seek + 1]);
    }

    [Fact]
    public async Task ExportWritesVerifiedPngsAndManifest()
    {
        var (decoder, runner, source, path) = Make();
        await using var session = await decoder.OpenSessionAsync(path, source, Token);
        string destination = Path.Join(root, "export");
        var files = await session.ExportFramesAsync([120, 160], destination, Token);

        Assert.Equal([120, 160], files.Select(f => f.SourcePts));
        Assert.All(files, file =>
        {
            Assert.True(File.Exists(file.Path));
            Assert.Equal((source.Width, source.Height), (file.Width, file.Height));
            Assert.Equal(file.Sha256, Convert.ToHexString(SHA256.HashData(File.ReadAllBytes(file.Path))).ToLowerInvariant());
        });
        string manifest = Assert.Single(Directory.GetFiles(destination, "manifest-*.json"));
        Assert.Contains("\"sourcePts\": 120", File.ReadAllText(manifest), StringComparison.Ordinal);
        Assert.Equal(1, runner.Calls.Count(c => c.Contains("image2")));
        await session.CompleteAsync(Token);
    }

    [Fact]
    public async Task DisposeDoesNotHangBehindAnActiveDecode()
    {
        var (decoder, runner, source, path) = Make();
        runner.BlockDecode = true;
        runner.DecodeStarted = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        runner.ReleaseDecode = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        await using var session = await decoder.OpenSessionAsync(path, source, Token);
        var enumeration = Task.Run(async () =>
        {
            await foreach (var _ in session.DecodeFramesAsync([120], Token))
            {
                // Keep the decode active until disposal is requested.
            }
        }, Token);
        await runner.DecodeStarted.Task.WaitAsync(Token);

        var dispose = session.DisposeAsync().AsTask();
        var winner = await Task.WhenAny(dispose, Task.Delay(TimeSpan.FromSeconds(3), Token));
        runner.ReleaseDecode.TrySetResult();
        await enumeration;

        Assert.Same(dispose, winner);
    }

    [Fact]
    public async Task CompleteRejectsSourceChangedAfterOpen()
    {
        var (decoder, _, source, path) = Make();
        await using var session = await decoder.OpenSessionAsync(path, source, Token);
        await session.EnumerateFramePtsAsync(Token);
        await File.WriteAllBytesAsync(path, [9, 9, 9], Token);
        await Assert.ThrowsAsync<InvalidDataException>(() => session.CompleteAsync(Token));
    }

    [RequiresFfmpegAndFfprobeFact]
    public async Task RealFfmpegSessionDecodesAndExportsExactSourcePts()
    {
        string ffmpeg = FfmpegToolResolver.TryResolveExecutableForCurrentProcess(
            null, "TRACKDUB_FFMPEG_PATH", ["ffmpeg.exe", "ffmpeg"], allowAutoDownload: false)!;
        string directory = Path.Join(root, "real-ffmpeg");
        Directory.CreateDirectory(directory);
        string sourcePath = Path.Join(directory, "source.mp4");
        var start = new ProcessStartInfo
        {
            FileName = ffmpeg,
            UseShellExecute = false,
            CreateNoWindow = true,
            RedirectStandardError = true,
        };
        foreach (string argument in new[]
        {
            "-y", "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i",
            "testsrc2=size=64x64:rate=4:duration=2", "-c:v", "libx264", "-pix_fmt", "yuv420p",
            "-video_track_timescale", "1000", sourcePath,
        })
        {
            start.ArgumentList.Add(argument);
        }
        using (var process = System.Diagnostics.Process.Start(start)!)
        {
            string error = await process.StandardError.ReadToEndAsync(Token);
            await process.WaitForExitAsync(Token);
            Assert.True(process.ExitCode == 0, error);
        }

        string sha = Convert.ToHexString(SHA256.HashData(await File.ReadAllBytesAsync(sourcePath, Token)))
            .ToLowerInvariant();
        var source = new VisualSourceKey(Guid.NewGuid(), Guid.NewGuid(), sha,
            0, 1, 1000, 0, 2000, 64, 64, 0, 1, 1, "test");
        var decoder = new FfmpegSemanticSourceDecoder();
        await using var session = await decoder.OpenSessionAsync(sourcePath, source, Token);

        Assert.Equal([0, 250, 500, 750, 1000, 1250, 1500, 1750],
            await session.EnumerateFramePtsAsync(Token));
        var decoded = new List<SourceRgbaFrame>();
        await foreach (var frame in session.DecodeFramesAsync([250, 1250], Token))
        {
            decoded.Add(frame);
        }
        Assert.Equal([250, 1250], decoded.Select(frame => frame.Pts));
        Assert.All(decoded, frame => Assert.Equal(64 * 64 * 4, frame.Pixels.Length));

        var late = new List<SourceRgbaFrame>();
        await foreach (var frame in session.DecodeFramesAsync([1250, 1750], Token))
        {
            late.Add(frame);
        }
        Assert.Equal([1250, 1750], late.Select(frame => frame.Pts));

        var exported = await session.ExportFramesAsync([500, 1500], Path.Join(directory, "frames"), Token);
        Assert.Equal([500, 1500], exported.Select(frame => frame.SourcePts));
        Assert.All(exported, frame => Assert.True(File.Exists(frame.Path)));
        await session.CompleteAsync(Token);
    }

    [RequiresFfmpegAndFfprobeFact]
    public async Task RealFfmpegMaximumFrameRequestUsesTheFileBackedFilter()
    {
        string ffmpeg = FfmpegToolResolver.TryResolveExecutableForCurrentProcess(
            null, "TRACKDUB_FFMPEG_PATH", ["ffmpeg.exe", "ffmpeg"], allowAutoDownload: false)!;
        string directory = Path.Join(root, "real-many-frames");
        Directory.CreateDirectory(directory);
        string sourcePath = Path.Join(directory, "source.mp4");
        var start = new ProcessStartInfo
        {
            FileName = ffmpeg,
            UseShellExecute = false,
            CreateNoWindow = true,
            RedirectStandardError = true,
        };
        foreach (string argument in new[]
        {
            "-y", "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i",
            "testsrc2=size=16x16:rate=1:duration=10000", "-c:v", "libx264", "-pix_fmt", "yuv420p",
            "-video_track_timescale", "1000", sourcePath,
        })
        {
            start.ArgumentList.Add(argument);
        }
        using (var process = System.Diagnostics.Process.Start(start)!)
        {
            string error = await process.StandardError.ReadToEndAsync(Token);
            await process.WaitForExitAsync(Token);
            Assert.True(process.ExitCode == 0, error);
        }

        string sha = Convert.ToHexString(SHA256.HashData(await File.ReadAllBytesAsync(sourcePath, Token)))
            .ToLowerInvariant();
        var source = new VisualSourceKey(Guid.NewGuid(), Guid.NewGuid(), sha,
            0, 1, 1000, 0, 10_000_000, 16, 16, 0, 1, 1, "test");
        var decoder = new FfmpegSemanticSourceDecoder();
        await using var session = await decoder.OpenSessionAsync(sourcePath, source, Token);
        var timeline = await session.EnumerateFramePtsAsync(Token);
        Assert.Equal(FfmpegSemanticSourceDecoder.MaxSessionFrames, timeline.Count);
        long[] requested = Enumerable.Range(0, FfmpegSemanticSourceDecoder.MaxSessionFrames)
            .Select(index => (long)index * 1000).ToArray();
        int decoded = 0;
        await foreach (var frame in session.DecodeFramesAsync(requested, Token))
        {
            Assert.Equal(requested[decoded], frame.Pts);
            decoded++;
        }
        Assert.Equal(FfmpegSemanticSourceDecoder.MaxSessionFrames, decoded);
        await session.CompleteAsync(Token);
    }

    [Fact]
    public void TimelineAndWorkingSetBoundsFailClosed()
    {
        var (_, _, source, _) = Make();
        Assert.Throws<InvalidDataException>(() => FfmpegSemanticSourceDecoder.ParseFramePts("120\n120\n", source));
        Assert.Throws<InvalidDataException>(() => FfmpegSemanticSourceDecoder.ParseFramePts("120\nN/A\n", source));
        var fourK = source with { Width = 3840, Height = 2160 };
        FfmpegSemanticSourceDecoder.ValidateDecodedWorkingSet(fourK, 1);
        Assert.Throws<InvalidDataException>(() => FfmpegSemanticSourceDecoder.ValidateDecodedWorkingSet(fourK, 130));
    }

    private static int Index(IReadOnlyList<string> args, string value)
    {
        for (int index = 0; index < args.Count; index++)
        {
            if (args[index] == value)
            {
                return index;
            }
        }
        return -1;
    }

    private (FfmpegSemanticSourceDecoder Decoder, FakeRunner Runner, VisualSourceKey Source, string Path) Make()
    {
        string path = Path.Join(root, "source-" + Guid.NewGuid().ToString("N") + ".bin");
        File.WriteAllBytes(path, [1, 2, 3, 4, 5]);
        string sha = Convert.ToHexString(SHA256.HashData(File.ReadAllBytes(path))).ToLowerInvariant();
        var source = new VisualSourceKey(Guid.NewGuid(), Guid.NewGuid(), sha,
            0, 1, 1000, 0, 10000, 4, 2, 0, 1, 1, "test");
        var runner = new FakeRunner(source);
        var decoder = new FfmpegSemanticSourceDecoder(runner, new FakeToolResolver());
        return (decoder, runner, source, path);
    }

    public void Dispose()
    {
        if (Directory.Exists(root))
        {
            Directory.Delete(root, recursive: true);
        }
    }

    private sealed class FakeToolResolver : IFfmpegToolResolver
    {
        public string ResolveFfmpegPath(bool allowAutoDownload = true) => "ffmpeg";
        public string ResolveFfprobePath(bool allowAutoDownload = true) => "ffprobe";
        public void InvalidateResolvedPaths() { }
    }

    private sealed class FakeRunner(VisualSourceKey source) : IProcessRunner
    {
        public List<IReadOnlyList<string>> Calls { get; } = [];
        public List<string> FilterGraphs { get; } = [];
        public string Timeline { get; set; } = "120\n160\n200\n";
        public (int Width, int Height)? GeometryOverride { get; set; }
        public bool BlockDecode { get; set; }
        public TaskCompletionSource? DecodeStarted { get; set; }
        public TaskCompletionSource? ReleaseDecode { get; set; }

        public async Task<ProcessResult> RunAsync(string executablePath, IReadOnlyList<string> arguments,
            CancellationToken cancellationToken, ProcessRunOptions? options = null)
        {
            Calls.Add(arguments);
            if (BlockDecode && (arguments.Contains("rawvideo") || arguments.Contains("image2")))
            {
                DecodeStarted!.TrySetResult();
                await ReleaseDecode!.Task.WaitAsync(cancellationToken).ConfigureAwait(false);
            }
            if (arguments.Contains("-show_streams"))
            {
                string probe = FormattableString.Invariant(
                    $"{{\"streams\":[{{\"index\":0,\"codec_type\":\"video\",\"start_pts\":0,\"duration_ts\":{source.DurationPts},\"width\":{source.Width},\"height\":{source.Height},\"time_base\":\"{source.TimeBaseNumerator}/{source.TimeBaseDenominator}\",\"sample_aspect_ratio\":\"1:1\"}}]}}");
                return new ProcessResult(0, probe, string.Empty);
            }
            if (arguments.Contains("-show_frames"))
            {
                return new ProcessResult(0, Timeline, string.Empty);
            }
            int count = int.Parse(arguments[Index(arguments, "-frames:v") + 1],
                System.Globalization.CultureInfo.InvariantCulture);
            string filter = ReadFilterGraph(arguments);
            FilterGraphs.Add(filter);
            long[] pts = SelectedPts(filter);
            string output = arguments[^1];
            if (arguments.Contains("rawvideo"))
            {
                byte[] bytes = new byte[source.Width * source.Height * 4 * count];
                for (int index = 0; index < count; index++)
                {
                    bytes[index * source.Width * source.Height * 4] = (byte)(index + 1);
                }
                File.WriteAllBytes(output, bytes);
            }
            else if (arguments.Contains("image2"))
            {
                string directory = Path.GetDirectoryName(output)!;
                for (int index = 0; index < count; index++)
                {
                    WritePng(Path.Join(directory, index.ToString("D8", System.Globalization.CultureInfo.InvariantCulture) + ".png"));
                }
            }
            else
            {
                throw new InvalidOperationException("Unexpected fake FFmpeg invocation.");
            }
            return new ProcessResult(0, string.Empty, FrameLog(filter, pts));
        }

        private static string ReadFilterGraph(IReadOnlyList<string> arguments)
        {
            int fileOption = Index(arguments, "-/filter:v");
            if (fileOption >= 0)
            {
                return File.ReadAllText(arguments[fileOption + 1]);
            }
            int inlineOption = Index(arguments, "-vf");
            if (inlineOption >= 0)
            {
                return arguments[inlineOption + 1];
            }
            throw new InvalidOperationException("Fake FFmpeg invocation did not contain a filter graph.");
        }

        private long[] SelectedPts(string filter)
        {
            long[] timeline = Timeline.Split('\n', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries)
                .Select(value => long.Parse(value, System.Globalization.CultureInfo.InvariantCulture))
                .ToArray();
            var selected = new List<long>(SelectedEqPts(filter));
            string slash = ((char)92).ToString();
            string startMarker = "between(pts" + slash + ",";
            string comma = slash + ",";
            var matches = Regex.Matches(filter, Regex.Escape(startMarker) + @"(-?\d+)" +
                Regex.Escape(comma) + @"(-?\d+)\)");
            foreach (Match match in matches)
            {
                long start = long.Parse(match.Groups[1].Value,
                    System.Globalization.CultureInfo.InvariantCulture);
                long end = long.Parse(match.Groups[2].Value,
                    System.Globalization.CultureInfo.InvariantCulture);
                selected.AddRange(timeline.Where(pts => pts >= start && pts <= end));
            }
            return selected.Order().ToArray();
        }

        private static long[] SelectedEqPts(string filter)
        {
            var matches = Regex.Matches(filter, @"eq\(pts\\,(-?\d+)\)");
            return matches.Select(m => long.Parse(m.Groups[1].Value,
                System.Globalization.CultureInfo.InvariantCulture)).ToArray();
        }

        private string FrameLog(string filter, long[] pts)
        {
            string marker = Regex.Match(filter, @"showinfo@([^,]+)").Groups[1].Value;
            var (width, height) = GeometryOverride ?? (source.Width, source.Height);
            var lines = new List<string>
            {
                $"[showinfo@{marker} @ 0001] config in time_base: {source.TimeBaseNumerator}/{source.TimeBaseDenominator}, frame_rate: 25/1"
            };
            for (int index = 0; index < pts.Length; index++)
            {
                lines.Add($"[showinfo@{marker} @ 0001] n: {index,3} pts: {pts[index],5} pts_time:0.1 fmt:rgba sar:1/1 s:{width}x{height}");
            }
            return string.Join('\n', lines) + "\n";
        }

        private void WritePng(string path)
        {
            var (width, height) = GeometryOverride ?? (source.Width, source.Height);
            byte[] png = new byte[24];
            ReadOnlySpan<byte> signature = [137, 80, 78, 71, 13, 10, 26, 10];
            signature.CopyTo(png);
            BinaryPrimitives.WriteInt32BigEndian(png.AsSpan(8, 4), 13);
            "IHDR"u8.CopyTo(png.AsSpan(12, 4));
            BinaryPrimitives.WriteInt32BigEndian(png.AsSpan(16, 4), width);
            BinaryPrimitives.WriteInt32BigEndian(png.AsSpan(20, 4), height);
            File.WriteAllBytes(path, png);
        }
    }
}
