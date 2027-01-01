using System.Diagnostics;
using Trackdub.Domain.Media;
using Trackdub.Media.Playback;

namespace Trackdub.Media.Tests;

/// <summary>
/// Optional live tests against a real LibVLC runtime and ffmpeg. Set TRACKDUB_PLAYBACK_INTEGRATION=1;
/// TRACKDUB_LIBVLC_RUNTIME_PATH and TRACKDUB_FFMPEG_PATH override runtime discovery.
/// The generated clip paints each frame's index into the picture, so seeks are verified against decoded
/// content: LibVLC reports the target position even when the picture never changes.
/// The noise around the index makes decoding cost as much as real footage; with a cheap clip the
/// seek-after-pause race does not reproduce.
/// </summary>
public sealed class LibVlcPausedSeekLiveTests(LibVlcPausedSeekLiveTests.ClipFixture clip)
    : IClassFixture<LibVlcPausedSeekLiveTests.ClipFixture>
{
    private const int Width = 1920;
    private const int Height = 1080;
    private const int PaintWidth = 320;
    private const int PaintHeight = 36;
    private const int IndexStripHeight = 216;
    private const int FrameRate = 24;
    private const int ClipSeconds = 30;
    private const int KeyFrameIntervalSeconds = 10;
    private const int FrameIndexBits = 10;
    private const int FrameTolerance = 2;
    private const double SlowSeekSeconds = 19.9;

    private static readonly TimeSpan FrameTimeout = TimeSpan.FromSeconds(5);

    private static readonly double[] TargetSeconds = [15, 5, 25, 8.5, 18, 3, 27, 12];

    [Fact]
    public async Task Seek_immediately_after_pause_shows_target_frame()
    {
        CancellationToken ct = TestContext.Current.CancellationToken;
        List<string> failures = [];
        double[] targets = [.. TargetSeconds, .. TargetSeconds];

        foreach (double seconds in targets)
        {
            using Session session = await OpenSessionAsync(ct);
            await session.PlayUntilFramesAdvanceAsync(ct);
            await session.Backend.PauseAsync(ct);
            await session.Backend.SeekAsync(TimeSpan.FromSeconds(seconds), ct);
            await session.CheckPausedOnAsync(seconds, failures, ct);
        }

        Assert.True(failures.Count == 0, Describe(failures, targets.Length));
    }

    [Fact]
    public async Task Paused_seek_after_end_of_media_shows_target_frame()
    {
        CancellationToken ct = TestContext.Current.CancellationToken;
        List<string> failures = [];

        foreach (double seconds in TargetSeconds.Take(4))
        {
            using Session session = await OpenSessionAsync(ct);
            await session.PlayToEndAsync(ct);
            await session.Backend.SeekAsync(TimeSpan.FromSeconds(seconds), ct);
            await session.CheckPausedOnAsync(seconds, failures, ct);

            await session.Backend.SeekAsync(TimeSpan.FromSeconds(seconds + 1.5), ct);
            await session.CheckPausedOnAsync(seconds + 1.5, failures, ct);
        }

        Assert.True(failures.Count == 0, Describe(failures, 8));
    }

    [Theory]
    [InlineData(ClipSeconds - (1.0 / FrameRate))]
    [InlineData(ClipSeconds)]
    public async Task Paused_seek_away_from_the_end_shows_target_frame(double endSeconds)
    {
        CancellationToken ct = TestContext.Current.CancellationToken;
        using Session session = await OpenSessionAsync(ct);
        List<string> failures = [];
        await session.PlayUntilFramesAdvanceAsync(ct);
        await session.Backend.PauseAsync(ct);
        await session.Backend.SeekAsync(TimeSpan.FromSeconds(endSeconds), ct);
        await Task.Delay(1000, ct);

        await session.Backend.SeekAsync(TimeSpan.FromSeconds(12), ct);
        await session.CheckPausedOnAsync(12, failures, ct);

        Assert.True(failures.Count == 0, Describe(failures, 1));
    }

    [Fact]
    public async Task Paused_seek_after_pausing_close_to_the_end_shows_target_frame()
    {
        CancellationToken ct = TestContext.Current.CancellationToken;
        using Session session = await OpenSessionAsync(ct);
        List<string> failures = [];
        await session.PlayUntilFramesAdvanceAsync(ct);
        await session.Backend.SeekAsync(TimeSpan.FromSeconds(ClipSeconds - 0.7), ct);
        await Task.Delay(400, ct);
        await session.Backend.PauseAsync(ct);
        await Task.Delay(1000, ct);

        await session.Backend.SeekAsync(TimeSpan.FromSeconds(12), ct);
        await session.CheckPausedOnAsync(12, failures, ct);

        Assert.True(failures.Count == 0, Describe(failures, 1));
    }

    [Fact]
    public async Task Play_resumes_from_position_sought_after_end_of_media()
    {
        CancellationToken ct = TestContext.Current.CancellationToken;
        using Session session = await OpenSessionAsync(ct);
        List<string> failures = [];

        await session.Backend.SetPlaybackRateAsync(1.5, ct);
        await session.PlayToEndAsync(ct);
        await session.Backend.SeekAsync(TimeSpan.FromSeconds(12), ct);
        await session.CheckPausedOnAsync(12, failures, ct);
        Assert.True(failures.Count == 0, Describe(failures, 1));
        Assert.Equal(1.5, (await session.Backend.GetSnapshotAsync(ct)).PlaybackRate, 2);

        await session.Backend.PlayAsync(ct);

        Assert.True(
            await WaitUntilAsync(() => session.Sink.FrameIndex is > 13 * FrameRate and < 20 * FrameRate, FrameTimeout, ct),
            $"Playback did not continue from 12 s; showing frame {session.Sink.FrameIndex}.");
    }

    [Fact]
    public async Task Seek_after_preview_frame_shows_target_frame()
    {
        CancellationToken ct = TestContext.Current.CancellationToken;
        List<string> failures = [];
        double[] targets = [.. TargetSeconds, .. TargetSeconds];

        foreach (double seconds in targets)
        {
            using Session session = await OpenSessionAsync(ct);
            await session.Backend.PreparePreviewFrameAsync(ct);
            await session.Backend.SeekAsync(TimeSpan.FromSeconds(seconds), ct);
            await session.CheckPausedOnAsync(seconds, failures, ct);
        }

        Assert.True(failures.Count == 0, Describe(failures, targets.Length));
    }

    [Fact]
    public async Task Preview_frame_shows_first_frame_and_stays_paused()
    {
        CancellationToken ct = TestContext.Current.CancellationToken;
        List<string> failures = [];

        for (int attempt = 0; attempt < 4; attempt++)
        {
            using Session session = await OpenSessionAsync(ct);
            await session.Backend.PreparePreviewFrameAsync(ct);
            await session.CheckPausedOnAsync(0, failures, ct);
        }

        Assert.True(failures.Count == 0, Describe(failures, 4));
    }

    [Theory]
    [InlineData(ClipSeconds - (1.0 / FrameRate))]
    [InlineData(ClipSeconds)]
    public async Task Preview_frame_returns_promptly_when_paused_at_the_end(double endSeconds)
    {
        CancellationToken ct = TestContext.Current.CancellationToken;
        using Session session = await OpenSessionAsync(ct);
        List<string> failures = [];
        await session.PlayUntilFramesAdvanceAsync(ct);
        await session.Backend.PauseAsync(ct);
        await session.Backend.SeekAsync(TimeSpan.FromSeconds(endSeconds), ct);
        await Task.Delay(1000, ct);

        var elapsed = Stopwatch.StartNew();
        await session.Backend.PreparePreviewFrameAsync(ct);
        elapsed.Stop();
        await session.Backend.SeekAsync(TimeSpan.FromSeconds(12), ct);
        await session.CheckPausedOnAsync(12, failures, ct);

        Assert.True(failures.Count == 0, Describe(failures, 1));
        Assert.True(elapsed.Elapsed < TimeSpan.FromSeconds(4), $"Preparing took {elapsed.Elapsed.TotalSeconds:F1} s.");
    }

    [Fact]
    public async Task Cancelled_preview_frame_leaves_the_player_paused_and_seekable()
    {
        CancellationToken ct = TestContext.Current.CancellationToken;
        List<string> failures = [];
        int[] delaysMilliseconds = [0, 1, 5, 15, 30, 80, 150];

        foreach (int delay in delaysMilliseconds)
        {
            using Session session = await OpenSessionAsync(ct);
            using var cancellation = CancellationTokenSource.CreateLinkedTokenSource(ct);
            cancellation.CancelAfter(delay);
            try
            {
                await session.Backend.PreparePreviewFrameAsync(cancellation.Token);
            }
            catch (OperationCanceledException) when (!ct.IsCancellationRequested)
            {
                // Expected for most delays; the checks below cover the player either way.
            }

            await Task.Delay(1000, ct);
            if ((await session.Backend.GetSnapshotAsync(ct)).IsPlaying)
            {
                failures.Add($"cancelled after {delay} ms: still playing");
                continue;
            }

            // Cancelling before the start leaves the player unprepared, so prepare as a caller would.
            await session.Backend.PreparePreviewFrameAsync(ct);
            await session.Backend.SeekAsync(TimeSpan.FromSeconds(12), ct);
            await session.CheckPausedOnAsync(12, failures, ct);
        }

        Assert.True(failures.Count == 0, Describe(failures, delaysMilliseconds.Length));
    }

    [Fact]
    public async Task Pause_immediately_after_play_stays_paused_and_seekable()
    {
        CancellationToken ct = TestContext.Current.CancellationToken;
        List<string> failures = [];

        foreach (double seconds in TargetSeconds)
        {
            using Session session = await OpenSessionAsync(ct);
            await session.Backend.PlayAsync(ct);
            await session.Backend.PauseAsync(ct);
            await Task.Delay(1000, ct);
            if ((await session.Backend.GetSnapshotAsync(ct)).IsPlaying)
            {
                failures.Add($"seek {seconds} s: still playing after pause");
                continue;
            }

            await session.Backend.SeekAsync(TimeSpan.FromSeconds(seconds), ct);
            await session.CheckPausedOnAsync(seconds, failures, ct);
        }

        Assert.True(failures.Count == 0, Describe(failures, TargetSeconds.Length));
    }

    [Fact]
    public async Task Seek_right_after_the_preview_frame_rewind_starts_shows_target_frame()
    {
        CancellationToken ct = TestContext.Current.CancellationToken;
        using Session session = await OpenSessionAsync(ct, bFrames: false);
        List<string> failures = [];

        foreach (double seconds in TargetSeconds)
        {
            await session.Backend.SeekAsync(TimeSpan.FromSeconds(seconds), ct);
            await session.Backend.PreparePreviewFrameAsync(ct);

            // Long enough for LibVLC to take up the rewind, too short for it to show its picture.
            await Task.Delay(30, ct);
            await session.Backend.SeekAsync(TimeSpan.FromSeconds(seconds), ct);
            await session.CheckPausedOnAsync(seconds, failures, ct);
        }

        Assert.True(failures.Count == 0, Describe(failures, TargetSeconds.Length));
    }

    [Fact]
    public async Task Seek_after_a_cancelled_paused_seek_lets_that_picture_arrive_first()
    {
        CancellationToken ct = TestContext.Current.CancellationToken;
        using Session session = await OpenSessionAsync(ct, bFrames: false);
        await session.Backend.PreparePreviewFrameAsync(ct);
        int slowFrame = (int)(SlowSeekSeconds * FrameRate);
        List<string> failures = [];

        foreach (double seconds in TargetSeconds)
        {
            await session.Backend.SeekAsync(TimeSpan.FromSeconds(seconds + 1), ct);
            using var superseded = CancellationTokenSource.CreateLinkedTokenSource(ct);
            Task slowSeek = session.Backend.SeekAsync(TimeSpan.FromSeconds(SlowSeekSeconds), superseded.Token);

            // Far sooner than the slow seek, which decodes from a key frame well before it, can show its picture.
            await Task.Delay(50, ct);
            await superseded.CancelAsync();
            await Assert.ThrowsAnyAsync<OperationCanceledException>(() => slowSeek);
            int framesBefore = session.Sink.ShownFrames().Count;
            await session.Backend.SeekAsync(TimeSpan.FromSeconds(seconds), ct);

            // A seek sent before that picture is out can lose its own, which only shows when timing is unlucky.
            // The picture arriving is what rules it out.
            if (!session.Sink.ShownFrames().Skip(framesBefore).Any(f => Math.Abs(f - slowFrame) <= FrameTolerance))
            {
                failures.Add($"seek {seconds} s: the cancelled seek's picture never arrived");
            }

            await session.CheckPausedOnAsync(seconds, failures, ct);
        }

        Assert.True(failures.Count == 0, Describe(failures, TargetSeconds.Length));
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public async Task Paused_seek_returns_with_its_picture_and_position(bool bFrames)
    {
        CancellationToken ct = TestContext.Current.CancellationToken;
        using Session session = await OpenSessionAsync(ct, bFrames);
        await session.Backend.PreparePreviewFrameAsync(ct);
        List<string> failures = [];

        foreach (double seconds in TargetSeconds)
        {
            TimeSpan target = TimeSpan.FromSeconds(seconds);
            await session.Backend.SeekAsync(target, ct);

            int shownFrame = session.Sink.FrameIndex;
            TimeSpan? presented = session.Sink.PresentationTime;
            PlaybackSnapshot snapshot = await session.Backend.GetSnapshotAsync(ct);
            if (Math.Abs(shownFrame - (int)(seconds * FrameRate)) > FrameTolerance ||
                presented != target ||
                snapshot.Position != target)
            {
                failures.Add(
                    $"seek {seconds} s: showing {shownFrame}, presentation time {presented}, position {snapshot.Position}");
            }
        }

        Assert.True(failures.Count == 0, Describe(failures, TargetSeconds.Length));
    }

    private static string Describe(List<string> failures, int attempts) =>
        $"{failures.Count} of {attempts} seeks failed:{Environment.NewLine}{string.Join(Environment.NewLine, failures)}";

    private async Task<Session> OpenSessionAsync(CancellationToken ct, bool bFrames = true)
    {
        Assert.SkipWhen(clip.SkipReason is not null, clip.SkipReason ?? string.Empty);

        var session = new Session(clip.RuntimePath!);
        try
        {
            await session.Backend.OpenAsync(BuildSource(bFrames ? clip.MediaPath! : clip.NoBFramesMediaPath!), ct);
            PlaybackSnapshot snapshot = await session.Backend.GetSnapshotAsync(ct);
            Assert.True(snapshot.IsLoaded, snapshot.WarningMessage ?? "backend not loaded");
            return session;
        }
        catch
        {
            session.Dispose();
            throw;
        }
    }

    private static async Task<bool> WaitUntilAsync(Func<bool> condition, TimeSpan timeout, CancellationToken ct)
    {
        var elapsed = Stopwatch.StartNew();
        while (!condition())
        {
            if (elapsed.Elapsed > timeout)
            {
                return false;
            }

            await Task.Delay(20, ct);
        }

        return true;
    }

    private static MediaSourceDescriptor BuildSource(string mediaPath) =>
        new(
            mediaPath,
            new MediaProbeSnapshot(
                "mov,mp4,m4a,3gp,3g2,mj2",
                "QuickTime / MOV",
                ClipSeconds,
                new FileInfo(mediaPath).Length,
                [new MediaAudioStream(0, "aac", 2, 44100, ClipSeconds)],
                [new MediaVideoStream(1, "h264", Width, Height, FrameRate, ClipSeconds)]));

    private sealed class Session : IDisposable
    {
        public Session(string runtimePath)
        {
            Backend = new LibVlcCompositedPlaybackBackend(runtimePath);
            Backend.TryAttachFrameSink(Sink);
        }

        public LibVlcCompositedPlaybackBackend Backend { get; }

        public FrameIndexSink Sink { get; } = new();

        public async Task PlayUntilFramesAdvanceAsync(CancellationToken ct)
        {
            await Backend.PlayAsync(ct);
            int before = Sink.FrameCount;
            Assert.True(
                await WaitUntilAsync(() => Sink.FrameCount >= before + 6, FrameTimeout, ct),
                "Playback did not deliver frames.");
        }

        public async Task PlayToEndAsync(CancellationToken ct)
        {
            await PlayUntilFramesAdvanceAsync(ct);
            await Backend.SeekAsync(TimeSpan.FromSeconds(ClipSeconds - 1), ct);
            var elapsed = Stopwatch.StartNew();
            while ((await Backend.GetSnapshotAsync(ct)).IsPlaying)
            {
                Assert.True(elapsed.Elapsed < FrameTimeout, "Playback did not reach the end of the media.");
                await Task.Delay(20, ct);
            }
        }

        public async Task CheckPausedOnAsync(double seconds, List<string> failures, CancellationToken ct)
        {
            int expected = (int)(seconds * FrameRate);
            bool OnTarget() => Math.Abs(Sink.FrameIndex - expected) <= FrameTolerance;

            bool shown = await WaitUntilAsync(OnTarget, FrameTimeout, ct);

            // A lost pause passes through the target while still playing, so the picture must also hold.
            await Task.Delay(400, ct);
            PlaybackSnapshot snapshot = await Backend.GetSnapshotAsync(ct);
            if (!shown || !OnTarget() || snapshot.IsPlaying)
            {
                failures.Add(
                    $"seek {seconds} s: expected frame {expected}, showing {Sink.FrameIndex}, " +
                    $"position {snapshot.Position.TotalSeconds:F2} s, playing {snapshot.IsPlaying}");
            }
        }

        public void Dispose() => Backend.Dispose();
    }

    private sealed class FrameIndexSink : IPlaybackFrameSink
    {
        private volatile int frameIndex = -1;
        private int frameCount;

        public int FrameIndex => frameIndex;

        public int FrameCount => Volatile.Read(ref frameCount);

        public TimeSpan? PresentationTime { get; private set; }

        // Redisplays of a paused picture are left out.
        private readonly List<int> shownFrames = [];

        public IReadOnlyList<int> ShownFrames()
        {
            lock (shownFrames)
            {
                return [.. shownFrames];
            }
        }

        public void OnVideoFormatChanged(VideoFrameDescriptor format)
        {
        }

        public void OnVideoFrameArrived(VideoFrame frame)
        {
            int blockWidth = frame.Format.Width / FrameIndexBits;
            int row = frame.Format.Height / 2 * frame.Format.Stride;
            int index = 0;
            for (int bit = 0; bit < FrameIndexBits; bit++)
            {
                if (frame.Data[row + (((bit * blockWidth) + (blockWidth / 2)) * 4)] > 127)
                {
                    index |= 1 << bit;
                }
            }

            PresentationTime = frame.PresentationTime;
            frameIndex = index;
            lock (shownFrames)
            {
                if (shownFrames.Count == 0 || shownFrames[^1] != index)
                {
                    shownFrames.Add(index);
                }
            }

            Interlocked.Increment(ref frameCount);
        }

        public void OnVideoSurfaceCleared()
        {
        }
    }

    public sealed class ClipFixture : IAsyncLifetime
    {
        private string? directory;

        public string? SkipReason { get; private set; }

        public string? RuntimePath { get; private set; }

        public string? MediaPath { get; private set; }

        public string? NoBFramesMediaPath { get; private set; }

        public async ValueTask InitializeAsync()
        {
            if (Environment.GetEnvironmentVariable("TRACKDUB_PLAYBACK_INTEGRATION") != "1")
            {
                SkipReason = "Set TRACKDUB_PLAYBACK_INTEGRATION=1 to run native playback tests.";
                return;
            }

            RuntimePath = Environment.GetEnvironmentVariable("TRACKDUB_LIBVLC_RUNTIME_PATH")
                ?? new LibVlcRuntimeLocator().ResolveRuntimePath();
            if (RuntimePath is null)
            {
                SkipReason = "LibVLC runtime not found; set TRACKDUB_LIBVLC_RUNTIME_PATH.";
                return;
            }

            directory = Directory.CreateTempSubdirectory("trackdub-libvlc-seek-").FullName;
            MediaPath = Path.Join(directory, "frame-index.mp4");
            NoBFramesMediaPath = Path.Join(directory, "frame-index-no-b-frames.mp4");


            // Some paused-seek races only show with one of the two decode orders.
            await CreateClipAsync(MediaPath, []);
            if (SkipReason is null)
            {
                await CreateClipAsync(NoBFramesMediaPath, ["-bf", "0"]);
            }
        }

        private async Task CreateClipAsync(string path, string[] encoderArguments)
        {
            var start = new ProcessStartInfo(
                Environment.GetEnvironmentVariable("TRACKDUB_FFMPEG_PATH") ?? "ffmpeg")
            {
                RedirectStandardError = true,
            };
            int blockWidth = PaintWidth / FrameIndexBits;
            int keyFrameInterval = KeyFrameIntervalSeconds * FrameRate;
            foreach (string argument in (string[])
            [
                "-v", "error",
                "-f", "lavfi", "-i", $"testsrc2=s={Width}x{Height}:r={FrameRate}:d={ClipSeconds},noise=alls=12:allf=t",
                "-f", "lavfi", "-i", $"color=c=black:s={PaintWidth}x{PaintHeight}:r={FrameRate}:d={ClipSeconds}",
                "-f", "lavfi", "-i", "anullsrc=r=44100:cl=stereo",
                "-filter_complex",
                $"[1]format=gray,geq=lum='255*mod(floor(N/pow(2,floor(X/{blockWidth}))),2)'," +
                $"scale={Width}:{IndexStripHeight}:flags=neighbor,format=yuv420p[index];" +
                $"[0][index]overlay=0:{(Height - IndexStripHeight) / 2},format=yuv420p[video]",
                "-map", "[video]", "-map", "2:a",
                "-c:v", "libx264", "-preset", "veryfast", "-b:v", "15M",
                "-g", $"{keyFrameInterval}", "-keyint_min", $"{keyFrameInterval}", "-sc_threshold", "0",
                "-c:a", "aac",
                "-shortest",
                .. encoderArguments,
                path,
            ])
            {
                start.ArgumentList.Add(argument);
            }

            System.Diagnostics.Process process;
            try
            {
                process = System.Diagnostics.Process.Start(start)!;
            }
            catch (System.ComponentModel.Win32Exception)
            {
                SkipReason = "ffmpeg not found; set TRACKDUB_FFMPEG_PATH.";
                return;
            }

            using (process)
            {
                string error = await process.StandardError.ReadToEndAsync();
                await process.WaitForExitAsync();
                if (process.ExitCode != 0)
                {
                    throw new InvalidOperationException($"ffmpeg failed to generate the test clip: {error}");
                }
            }
        }

        public ValueTask DisposeAsync()
        {
            if (directory is not null)
            {
                Directory.Delete(directory, recursive: true);
            }

            return ValueTask.CompletedTask;
        }
    }
}
