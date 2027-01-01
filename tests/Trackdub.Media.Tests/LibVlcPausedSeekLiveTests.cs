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
    private const int SmallWidth = 640;
    private const int SmallHeight = 360;
    private const int PaintWidth = 320;
    private const int PaintHeight = 36;
    private const int FrameRate = 24;
    private const int ClipSeconds = 30;
    private const int KeyFrameIntervalSeconds = 10;
    private const int LateStartSeconds = 2;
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
    public async Task Paused_seek_after_pausing_about_a_second_from_the_end_shows_target_frame()
    {
        CancellationToken ct = TestContext.Current.CancellationToken;
        List<string> failures = [];
        double[] secondsLeft = [1.0, 1.1];
        const int attemptsEach = 8;

        // Only some attempts catch LibVLC at the end of its input, and a small clip catches it more often.
        foreach (double left in secondsLeft)
        {
            for (int attempt = 0; attempt < attemptsEach; attempt++)
            {
                using Session session = await OpenSessionAsync(ct, bFrames: false, small: true);
                await session.PlayUntilFramesAdvanceAsync(ct);
                await session.Backend.PauseAsync(ct);
                await session.Backend.SeekAsync(TimeSpan.FromSeconds(ClipSeconds - left), ct);
                await Task.Delay(800, ct);

                await session.Backend.SeekAsync(TimeSpan.FromSeconds(12), ct);
                await session.CheckPausedOnAsync(12, failures, ct);
            }
        }

        Assert.True(failures.Count == 0, Describe(failures, secondsLeft.Length * attemptsEach));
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
    public async Task Seek_after_preview_frame_rewind_on_reused_session_shows_target_frame()
    {
        CancellationToken ct = TestContext.Current.CancellationToken;
        using Session session = await OpenSessionAsync(ct, bFrames: false);
        List<string> failures = [];

        foreach (double seconds in TargetSeconds)
        {
            await session.Backend.SeekAsync(TimeSpan.FromSeconds(seconds), ct);
            // PreparePreviewFrameAsync awaits its rewind seek to completion (frame 0 or RewindPictureTimeout),
            // so this verifies repeated rewind-and-seek on a reused session without B-frames. Overlapping an
            // unsettled previous seek is covered by Seek_after_a_cancelled_paused_seek_lets_that_picture_arrive_first.
            await session.Backend.PreparePreviewFrameAsync(ct);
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
            // Record the history boundary before the slow seek starts, so its picture
            // cannot arrive ahead of the boundary and be excluded from the check below.
            int framesBefore = session.Sink.ShownFrames().Count;
            using var superseded = CancellationTokenSource.CreateLinkedTokenSource(ct);
            Task slowSeek = session.Backend.SeekAsync(TimeSpan.FromSeconds(SlowSeekSeconds), superseded.Token);

            // Far sooner than the slow seek, which decodes from a key frame well before it, can show its picture.
            await Task.Delay(50, ct);
            await superseded.CancelAsync();
            await Assert.ThrowsAnyAsync<OperationCanceledException>(() => slowSeek);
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

    // With B-frames the decoder holds the last frames until the end of the stream, which a paused seek never reaches.
    [Theory]
    [InlineData(true, 715)]
    [InlineData(false, 718)]
    public async Task Paused_seek_to_the_end_shows_a_picture_from_the_end(bool bFrames, int earliestFrame)
    {
        CancellationToken ct = TestContext.Current.CancellationToken;
        const int lastFrame = (ClipSeconds * FrameRate) - 1;
        List<string> failures = [];
        int attempts = 0;

        foreach (double seconds in new[] { ClipSeconds - (1d / FrameRate), ClipSeconds })
        {
            foreach (string from in new[] { "a fresh open", "mid-clip", "the end of playback" })
            {
                for (int repeat = 0; repeat < 2; repeat++)
                {
                    using Session session = await OpenSessionAsync(ct, bFrames);
                    await session.Backend.PreparePreviewFrameAsync(ct);
                    if (from == "mid-clip")
                    {
                        await session.Backend.SeekAsync(TimeSpan.FromSeconds(12), ct);
                    }
                    else if (from == "the end of playback")
                    {
                        await session.PlayToEndAsync(ct);
                    }

                    await session.Backend.SeekAsync(TimeSpan.FromSeconds(seconds), ct);
                    attempts++;

                    int shown = session.Sink.FrameIndex;
                    PlaybackSnapshot snapshot = await session.Backend.GetSnapshotAsync(ct);
                    TimeSpan clamped = TimeSpan.FromSeconds(ClipSeconds - (1.5 / FrameRate));
                    if (shown < earliestFrame || shown > lastFrame || snapshot.IsPlaying ||
                        Math.Abs((snapshot.Position - clamped).TotalMilliseconds) > 1)
                    {
                        failures.Add(
                            $"seek {seconds:F3} s from {from}: showing {shown}, position {snapshot.Position}, " +
                            $"playing {snapshot.IsPlaying}");
                    }
                }
            }
        }

        Assert.True(failures.Count == 0, Describe(failures, attempts));
    }

    [Fact]
    public async Task Paused_seek_to_the_current_position_returns_promptly()
    {
        CancellationToken ct = TestContext.Current.CancellationToken;
        using Session session = await OpenSessionAsync(ct);
        await session.Backend.PreparePreviewFrameAsync(ct);
        await session.Backend.SeekAsync(TimeSpan.FromSeconds(12), ct);

        // The target picture is byte-identical to the one on screen. The seek must settle on
        // the identical callbacks that follow its picture, not wait out the picture timeout.
        var elapsed = Stopwatch.StartNew();
        await session.Backend.SeekAsync(TimeSpan.FromSeconds(12), ct);
        elapsed.Stop();

        List<string> failures = [];
        await session.CheckPausedOnAsync(12, failures, ct);
        Assert.True(failures.Count == 0, Describe(failures, 1));
        Assert.True(elapsed.Elapsed < TimeSpan.FromSeconds(1),
            $"Identical paused seek took {elapsed.Elapsed.TotalSeconds:F1} s.");
        Assert.Equal(TimeSpan.FromSeconds(12), session.Sink.PresentationTime);
        Assert.Equal(TimeSpan.FromSeconds(12), (await session.Backend.GetSnapshotAsync(ct)).Position);
    }

    private static string Describe(List<string> failures, int attempts) =>
        $"{failures.Count} of {attempts} seeks failed:{Environment.NewLine}{string.Join(Environment.NewLine, failures)}";

    [Fact]
    public async Task Paused_seek_reaches_past_the_duration_of_a_late_starting_video_track()
    {
        CancellationToken ct = TestContext.Current.CancellationToken;
        using Session session = await OpenSessionAsync(ct, lateStart: true);
        await session.PlayUntilFramesAdvanceAsync(ct);
        await session.Backend.PauseAsync(ct);

        const double seconds = 31;
        await session.Backend.SeekAsync(TimeSpan.FromSeconds(seconds), ct);

        int expected = (int)((seconds - LateStartSeconds) * FrameRate);
        Assert.InRange(session.Sink.FrameIndex, expected - FrameTolerance, expected + FrameTolerance);
    }

    private async Task<Session> OpenSessionAsync(
        CancellationToken ct,
        bool bFrames = true,
        bool small = false,
        bool lateStart = false)
    {
        Assert.SkipWhen(clip.SkipReason is not null, clip.SkipReason ?? string.Empty);

        var session = new Session(clip.RuntimePath!);
        try
        {
            MediaSourceDescriptor source = lateStart
                ? BuildSource(clip.LateStartMediaPath!, Width, Height, LateStartSeconds)
                : small
                    ? BuildSource(clip.SmallMediaPath!, SmallWidth, SmallHeight)
                    : BuildSource(bFrames ? clip.MediaPath! : clip.NoBFramesMediaPath!, Width, Height);
            await session.Backend.OpenAsync(source, ct);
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

    // The track's duration leaves out the late start, as ffprobe's does; its end does not.
    private static MediaSourceDescriptor BuildSource(string mediaPath, int width, int height, int lateStartSeconds = 0) =>
        new(
            mediaPath,
            new MediaProbeSnapshot(
                "mov,mp4,m4a,3gp,3g2,mj2",
                "QuickTime / MOV",
                ClipSeconds + lateStartSeconds,
                new FileInfo(mediaPath).Length,
                [new MediaAudioStream(0, "aac", 2, 44100, ClipSeconds)],
                [
                    new MediaVideoStream(1, "h264", width, height, FrameRate, ClipSeconds)
                    {
                        EndSeconds = ClipSeconds + lateStartSeconds,
                    },
                ]));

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

        public int FrameIndex
        {
            get
            {
                lock (shownFrames)
                {
                    return frameIndex;
                }
            }
        }

        public int FrameCount => Volatile.Read(ref frameCount);

        private TimeSpan? presentationTime;

        public TimeSpan? PresentationTime
        {
            get
            {
                lock (shownFrames)
                {
                    return presentationTime;
                }
            }
        }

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

            lock (shownFrames)
            {
                presentationTime = frame.PresentationTime;
                frameIndex = index;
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

        public string? SmallMediaPath { get; private set; }

        public string? LateStartMediaPath { get; private set; }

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

            SmallMediaPath = Path.Join(directory, "frame-index-small.mp4");

            // Some paused-seek races only show with one of the two decode orders.
            await CreateClipAsync(MediaPath, Width, Height, []);
            if (SkipReason is null)
            {
                await CreateClipAsync(NoBFramesMediaPath, Width, Height, ["-bf", "0"]);
                await CreateClipAsync(SmallMediaPath, SmallWidth, SmallHeight, ["-bf", "0"]);
                LateStartMediaPath = Path.Join(directory, "frame-index-late-video.mp4");
                await RunFfmpegAsync(
                [
                    "-v", "error",
                    "-itsoffset", $"{LateStartSeconds}", "-i", NoBFramesMediaPath,
                    "-f", "lavfi", "-i", "anullsrc=r=44100:cl=stereo",
                    "-map", "0:v", "-map", "1:a",
                    "-c:v", "copy", "-c:a", "aac",
                    "-t", $"{ClipSeconds + LateStartSeconds}",
                    LateStartMediaPath,
                ]);
            }
        }

        private Task CreateClipAsync(string path, int width, int height, string[] encoderArguments)
        {
            int blockWidth = PaintWidth / FrameIndexBits;
            int keyFrameInterval = KeyFrameIntervalSeconds * FrameRate;
            return RunFfmpegAsync(
            [
                "-v", "error",
                "-f", "lavfi", "-i", $"testsrc2=s={width}x{height}:r={FrameRate}:d={ClipSeconds},noise=alls=12:allf=t",
                "-f", "lavfi", "-i", $"color=c=black:s={PaintWidth}x{PaintHeight}:r={FrameRate}:d={ClipSeconds}",
                "-f", "lavfi", "-i", "anullsrc=r=44100:cl=stereo",
                "-filter_complex",
                $"[1]format=gray,geq=lum='255*mod(floor(N/pow(2,floor(X/{blockWidth}))),2)'," +
                $"scale={width}:{height / 5}:flags=neighbor,format=yuv420p[index];" +
                $"[0][index]overlay=0:{(height - (height / 5)) / 2},format=yuv420p[video]",
                "-map", "[video]", "-map", "2:a",
                "-c:v", "libx264", "-preset", "veryfast", "-b:v", "15M",
                "-g", $"{keyFrameInterval}", "-keyint_min", $"{keyFrameInterval}", "-sc_threshold", "0",
                "-c:a", "aac",
                "-shortest",
                .. encoderArguments,
                path,
            ]);
        }

        private async Task RunFfmpegAsync(string[] arguments)
        {
            var start = new ProcessStartInfo(
                Environment.GetEnvironmentVariable("TRACKDUB_FFMPEG_PATH") ?? "ffmpeg")
            {
                RedirectStandardError = true,
            };
            foreach (string argument in arguments)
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
