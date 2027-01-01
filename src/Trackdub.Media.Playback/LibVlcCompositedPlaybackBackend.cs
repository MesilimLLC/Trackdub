using System.Diagnostics;
using System.Runtime.InteropServices;
using Trackdub.Domain.Media;
using LibVLCSharp.Shared;
using VlcMedia = LibVLCSharp.Shared.Media;

namespace Trackdub.Media.Playback;

/// <summary>
/// LibVLC-backed playback backend that copies decoded video frames into an app-owned frame sink
/// so Avalonia can compose overlays inside its own visual tree.
/// </summary>
public sealed class LibVlcCompositedPlaybackBackend :
    IPlaybackBackend,
    IPlaybackRateBackend,
    IPlaybackVolumeBackend,
    IPlaybackFrameSinkAwareBackend,
    IPlaybackPreviewFrameBackend,
    IDisposable
{
    private const string PixelFormat = "RV32";

    private static readonly TimeSpan PauseSettleDelay = TimeSpan.FromMilliseconds(200);
    private static readonly TimeSpan PausedSeekPictureTimeout = TimeSpan.FromSeconds(2);
    private static readonly TimeSpan RewindPictureTimeout = TimeSpan.FromMilliseconds(500);
    private static readonly TimeSpan EndOfStreamMargin = TimeSpan.FromSeconds(2);
    private static readonly TimeSpan StateChangeTimeout = TimeSpan.FromSeconds(5);

    private readonly string runtimePath;
    private readonly MediaPlayer.LibVLCVideoLockCb lockCallback;
    private readonly MediaPlayer.LibVLCVideoUnlockCb unlockCallback;
    private readonly MediaPlayer.LibVLCVideoDisplayCb displayCallback;
    private readonly object frameGate = new();

    private LibVLC? libVlc;
    private MediaPlayer? mediaPlayer;
    private VlcMedia? currentMedia;
    private IPlaybackFrameSink? frameSink;
    private string? warningMessage;
    private IntPtr frameBuffer = IntPtr.Zero;
    private int frameWidth;
    private int frameHeight;
    private int frameStride;
    private long displayedFrameCount;
    private long pausedTimestamp;
    private long framesAtPlay = -1;
    private byte[]? latestPicture;
    private PausedSeek? pausedSeek;
    private TimeSpan videoEnd;
    private TimeSpan frameDuration;
    private bool isLoaded;

    public LibVlcCompositedPlaybackBackend(string runtimePath)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(runtimePath);
        this.runtimePath = runtimePath;
        lockCallback = LockVideo;
        unlockCallback = UnlockVideo;
        displayCallback = DisplayVideo;
    }

    public bool TryAttachFrameSink(IPlaybackFrameSink sink)
    {
        ArgumentNullException.ThrowIfNull(sink);
        frameSink = sink;
        if (frameWidth > 0 && frameHeight > 0 && frameStride > 0)
        {
            sink.OnVideoFormatChanged(new VideoFrameDescriptor(frameWidth, frameHeight, frameStride, PixelFormat));
        }

        return true;
    }

    public async Task OpenAsync(MediaSourceDescriptor source, CancellationToken ct)
    {
        ArgumentNullException.ThrowIfNull(source);
        ArgumentException.ThrowIfNullOrWhiteSpace(source.SourcePath);

        ReleaseMediaResources();
        warningMessage = null;

        if (!File.Exists(source.SourcePath))
        {
            warningMessage = $"Source file not found: {source.SourcePath}";
            isLoaded = false;
            return;
        }

        if (source.Probe.VideoStreams.Count == 0)
        {
            warningMessage = "Composited playback requires a probed video stream.";
            isLoaded = false;
            return;
        }

        MediaVideoStream? primaryVideo = source.Probe.VideoStreams.FirstOrDefault();
        frameWidth = primaryVideo?.Width ?? 0;
        frameHeight = primaryVideo?.Height ?? 0;
        // A track that starts late, or has a variable rate, can end after its duration.
        videoEnd = TimeSpan.FromSeconds(Math.Max(0, primaryVideo?.EndSeconds ?? primaryVideo?.DurationSeconds ?? 0));
        frameDuration = TimeSpan.FromSeconds(1 / (primaryVideo?.FrameRate is > 0 and var rate ? rate : 24));

        try
        {
            Core.Initialize(runtimePath);
            libVlc = new LibVLC();
            mediaPlayer = new MediaPlayer(libVlc);
            currentMedia = new VlcMedia(libVlc, source.SourcePath, FromType.FromPath);
            MediaParsedStatus parseResult = await currentMedia.Parse(MediaParseOptions.ParseLocal).ConfigureAwait(false);

            if (parseResult != MediaParsedStatus.Done)
            {
                warningMessage = "VLC failed to parse the media file.";
                isLoaded = false;
                ReleaseMediaResources();
                return;
            }

            TryRefreshFrameDimensionsFromParsedMedia();
            if (frameWidth <= 0 || frameHeight <= 0)
            {
                warningMessage = "Composited playback requires a video stream with known dimensions.";
                isLoaded = false;
                ReleaseMediaResources();
                return;
            }

            frameStride = checked(frameWidth * 4);
            frameBuffer = Marshal.AllocHGlobal(checked(frameStride * frameHeight));
            mediaPlayer.SetVideoFormat(PixelFormat, (uint)frameWidth, (uint)frameHeight, (uint)frameStride);
            mediaPlayer.SetVideoCallbacks(lockCallback, unlockCallback, displayCallback);

            mediaPlayer.Media = currentMedia;
            frameSink?.OnVideoFormatChanged(new VideoFrameDescriptor(frameWidth, frameHeight, frameStride, PixelFormat));
            isLoaded = true;
            warningMessage = null;
        }
        catch (Exception ex)
        {
            warningMessage = $"LibVLC compositor initialization failed: {ex.Message}";
            isLoaded = false;
            ReleaseMediaResources();
        }
    }

    public async Task PreparePreviewFrameAsync(CancellationToken ct)
    {
        if (!isLoaded || mediaPlayer is not { } player)
        {
            return;
        }

        await Task.Run(
            async () =>
            {
                if (await StartPausedAsync(player, ct).ConfigureAwait(false))
                {
                    await SeekAsync(TimeSpan.Zero, ct).ConfigureAwait(false);
                }
            },
            ct).ConfigureAwait(false);
    }

    public Task PlayAsync(CancellationToken ct)
    {
        if (mediaPlayer is { } player)
        {
            pausedTimestamp = 0;
            Play(player);
        }

        return Task.CompletedTask;
    }

    public Task PauseAsync(CancellationToken ct) =>
        mediaPlayer is { } player ? PauseAndWaitAsync(player, ct) : Task.CompletedTask;

    public async Task SeekAsync(TimeSpan position, CancellationToken ct)
    {
        if (!isLoaded || mediaPlayer is not { } player)
        {
            return;
        }

        if (IsAtEndOfStream(player) &&
            !await Task.Run(() => StartPausedAsync(player, ct), ct).ConfigureAwait(false))
        {
            return;
        }

        // LibVLC reports Paused while the decoder is still finishing earlier frames. Those use up the single
        // picture it may decode for a paused seek, so a seek issued before they drain never shows.
        TimeSpan unsettled = PauseSettleDelay - Stopwatch.GetElapsedTime(pausedTimestamp);
        if (unsettled > TimeSpan.Zero)
        {
            await Task.Delay(unsettled, ct).ConfigureAwait(false);
            if (!ReferenceEquals(player, mediaPlayer))
            {
                return;
            }
        }

        // A seek while paused lets the decoder output one picture. Seek again before that picture is out and it
        // takes the new seek's turn, leaving the earlier target on screen or the start after a rewind. The
        // previous seek can still be waiting for its picture, because its caller cancelled it.
        if (!await WaitForPlayerAsync(player, () => Volatile.Read(ref pausedSeek) is not { IsSettled: false }, ct)
                .ConfigureAwait(false))
        {
            return;
        }

        if (player.State != VLCState.Paused)
        {
            player.Time = (long)position.TotalMilliseconds;
            return;
        }

        await SeekPausedAsync(player, ClampToLastPicture(player, position), ct).ConfigureAwait(false);
    }

    // A paused seek past the last frame shows nothing. With B-frames LibVLC cannot show the last few frames while
    // paused, because only the end of the stream releases them from the decoder, so this lands just short of them.
    private TimeSpan ClampToLastPicture(MediaPlayer player, TimeSpan position)
    {
        // The video stream, because the container's length can include longer audio.
        TimeSpan end = videoEnd > TimeSpan.Zero ? videoEnd : TimeSpan.FromMilliseconds(player.Length);
        TimeSpan last = end - (frameDuration * 1.5);
        return last > TimeSpan.Zero && position > last ? last : position;
    }

    private async Task SeekPausedAsync(MediaPlayer player, TimeSpan position, CancellationToken ct)
    {
        PausedSeek? previous = Volatile.Read(ref pausedSeek);
        var seek = new PausedSeek(
            position,
            previous?.Target,
            TimeSpan.FromMilliseconds(Math.Max(0, player.Time)),
            Volatile.Read(ref latestPicture),
            // The first frame is a key frame and shows quickly, and a clip that opens on black often rewinds to
            // an identical picture.
            position == TimeSpan.Zero ? RewindPictureTimeout : PausedSeekPictureTimeout);
        Volatile.Write(ref pausedSeek, seek);
        player.Time = (long)position.TotalMilliseconds;

        bool Done() => seek.IsSettled || !ReferenceEquals(Volatile.Read(ref pausedSeek), seek);
        if (!await WaitForPlayerAsync(player, () => Done() || seek.Elapsed >= seek.Timeout / 2, ct)
                .ConfigureAwait(false) ||
            Done())
        {
            return;
        }

        // LibVLC can drop a paused seek. Asking once more for the same position costs nothing if it did not.
        player.Time = (long)position.TotalMilliseconds;
        await WaitForPlayerAsync(player, Done, ct).ConfigureAwait(false);
    }

    private void Play(MediaPlayer player)
    {
        long framesBefore = Interlocked.Read(ref displayedFrameCount);
        Volatile.Write(ref pausedSeek, null);
        if (player.Play())
        {
            framesAtPlay = framesBefore;
        }
    }

    // Once LibVLC has read to the end, only a new input shows other frames: an ended player decodes nothing, and a
    // player paused within the last moments keeps its video decoder draining and ignores every later seek.
    // LibVLC reads ahead, so it can reach the end while the player is still more than a second short of it.
    private static bool IsAtEndOfStream(MediaPlayer player) =>
        player.State == VLCState.Ended ||
        (player.State == VLCState.Paused &&
         player.Length > 0 &&
         player.Length - player.Time < EndOfStreamMargin.TotalMilliseconds);

    private bool HasShownPictureSincePlay() => Interlocked.Read(ref displayedFrameCount) != framesAtPlay;

    // Pausing before the first picture leaves the player stuck without one. LibVLC reports Playing before that
    // picture, and can still report idle right after Play().
    private bool IsStarting(MediaPlayer player) => player.State switch
    {
        VLCState.Opening or VLCState.Buffering => true,
        VLCState.Playing or VLCState.NothingSpecial or VLCState.Stopped => !HasShownPictureSincePlay(),
        _ => false,
    };

    /// <summary>
    /// Leaves the player paused with a running video decoder, the state in which a seek updates the picture.
    /// Returns false if the media was released meanwhile.
    /// </summary>
    private async Task<bool> StartPausedAsync(MediaPlayer player, CancellationToken ct)
    {
        bool restarting = IsAtEndOfStream(player);
        bool wasMuted = player.Mute;
        if (restarting)
        {
            // Otherwise the opening of the media is audible until the pause lands.
            player.Mute = true;
            player.Stop();
        }

        Play(player);

        // Neither wait is cancellable, so that a cancelled start still ends up paused. A player resumed at the
        // last frame goes straight to Ended.
        if (!await WaitForPlayerAsync(
                player,
                () => player.State is VLCState.Error or VLCState.Ended ||
                      (player.State == VLCState.Playing && HasShownPictureSincePlay()),
                CancellationToken.None).ConfigureAwait(false) ||
            !await PauseAndWaitAsync(player, CancellationToken.None).ConfigureAwait(false))
        {
            return false;
        }

        if (restarting)
        {
            player.Mute = wasMuted;
        }

        ct.ThrowIfCancellationRequested();
        return true;
    }

    private async Task<bool> PauseAndWaitAsync(MediaPlayer player, CancellationToken ct)
    {
        if (!await WaitForPlayerAsync(player, () => !IsStarting(player), ct).ConfigureAwait(false))
        {
            return false;
        }

        if (player.State is not (VLCState.Playing or VLCState.Paused))
        {
            return true;
        }

        // Not Pause(): it toggles on the reported state, so it resumes a player whose Play() is still pending.
        player.SetPause(true);
        if (!await WaitForPlayerAsync(player, () => player.State != VLCState.Playing, ct).ConfigureAwait(false))
        {
            return false;
        }

        pausedTimestamp = Stopwatch.GetTimestamp();
        return true;
    }

    /// <summary>
    /// Polls until <paramref name="reached"/> holds or <see cref="StateChangeTimeout"/> elapses.
    /// Returns false if the media was released, after which <paramref name="player"/> must not be touched.
    /// </summary>
    private async Task<bool> WaitForPlayerAsync(MediaPlayer player, Func<bool> reached, CancellationToken ct)
    {
        long started = Stopwatch.GetTimestamp();
        while (ReferenceEquals(player, mediaPlayer))
        {
            if (reached() || Stopwatch.GetElapsedTime(started) >= StateChangeTimeout)
            {
                return true;
            }

            await Task.Delay(10, ct).ConfigureAwait(false);
        }

        return false;
    }

    public Task<PlaybackSnapshot> GetSnapshotAsync(CancellationToken ct)
    {
        if (!isLoaded || mediaPlayer is null)
        {
            return Task.FromResult(PlaybackSnapshot.Empty with { WarningMessage = warningMessage });
        }

        // Time reports a paused seek's target at once, before its picture is on screen. Only a
        // seek whose picture arrived may claim its target; one that timed out unshown keeps
        // reporting where the picture actually is, so callers can retry instead of accepting it.
        PausedSeek? seek = Volatile.Read(ref pausedSeek);
        TimeSpan position = seek is { } paused
            ? paused.IsShown ? paused.Target : paused.PreviousTarget ?? paused.PreviousPosition
            : TimeSpan.FromMilliseconds(mediaPlayer.Time);
        string? snapshotWarning = seek is { IsSettled: true, IsShown: false }
            ? "A paused seek did not show its picture; the position may be stale."
            : warningMessage;

        return Task.FromResult(new PlaybackSnapshot(
            IsLoaded: true,
            IsPlaying: mediaPlayer.IsPlaying,
            Position: position,
            Duration: TimeSpan.FromMilliseconds(mediaPlayer.Length),
            PlaybackRate: mediaPlayer.Rate,
            WarningMessage: snapshotWarning));
    }

    public Task SetPlaybackRateAsync(double playbackRate, CancellationToken ct)
    {
        if (mediaPlayer is not null)
        {
            mediaPlayer.SetRate((float)playbackRate);
        }

        return Task.CompletedTask;
    }

    public Task SetVolumeAsync(double volume, CancellationToken ct)
    {
        if (mediaPlayer is not null)
        {
            mediaPlayer.Volume = (int)(Math.Clamp(volume, 0d, 1d) * 100d);
        }

        return Task.CompletedTask;
    }

    public void Dispose() => ReleaseMediaResources();

    private IntPtr LockVideo(IntPtr opaque, IntPtr planes)
    {
        lock (frameGate)
        {
            if (frameBuffer != IntPtr.Zero)
            {
                Marshal.WriteIntPtr(planes, frameBuffer);
            }
        }

        return IntPtr.Zero;
    }

    private void UnlockVideo(IntPtr opaque, IntPtr picture, IntPtr planes)
    {
    }

    private void TryRefreshFrameDimensionsFromParsedMedia()
    {
        if (currentMedia is null)
        {
            return;
        }

        foreach (MediaTrack track in currentMedia.Tracks)
        {
            if (track.TrackType != TrackType.Video)
            {
                continue;
            }

            uint width = track.Data.Video.Width;
            uint height = track.Data.Video.Height;
            if (width > 0 && height > 0)
            {
                frameWidth = (int)width;
                frameHeight = (int)height;
                return;
            }
        }
    }

    private void DisplayVideo(IntPtr opaque, IntPtr picture)
    {
        Interlocked.Increment(ref displayedFrameCount);
        byte[] managedFrame;
        lock (frameGate)
        {
            if (frameBuffer == IntPtr.Zero || frameStride <= 0 || frameHeight <= 0)
            {
                return;
            }

            managedFrame = new byte[checked(frameStride * frameHeight)];
            Marshal.Copy(frameBuffer, managedFrame, 0, managedFrame.Length);
        }

        Volatile.Write(ref latestPicture, managedFrame);

        PausedSeek? seek = Volatile.Read(ref pausedSeek);
        bool settles = seek?.Matches(managedFrame) ?? false;

        frameSink?.OnVideoFrameArrived(new VideoFrame(
            new VideoFrameDescriptor(frameWidth, frameHeight, frameStride, PixelFormat),
            managedFrame)
        {
            PresentationTime = seek is null ? null : settles || seek.IsShown ? seek.Target : seek.PreviousTarget,
        });

        if (settles)
        {
            seek!.Publish();
        }
    }

    private void ReleaseMediaResources()
    {
        try
        {
            mediaPlayer?.Stop();
        }
        catch
        {
            // Ignore teardown errors from native player.
        }

        mediaPlayer?.Dispose();
        mediaPlayer = null;
        currentMedia?.Dispose();
        currentMedia = null;
        framesAtPlay = -1;
        latestPicture = null;
        pausedSeek = null;
        libVlc?.Dispose();
        libVlc = null;

        lock (frameGate)
        {
            if (frameBuffer != IntPtr.Zero)
            {
                Marshal.FreeHGlobal(frameBuffer);
                frameBuffer = IntPtr.Zero;
            }
        }

        frameWidth = 0;
        frameHeight = 0;
        frameStride = 0;
        isLoaded = false;
        frameSink?.OnVideoSurfaceCleared();
    }

    /// <summary>
    /// A seek issued while paused, and whether its picture has arrived.
    /// </summary>
    internal sealed class PausedSeek(
        TimeSpan target,
        TimeSpan? previousTarget,
        TimeSpan previousPosition,
        byte[]? pictureBefore,
        TimeSpan timeout)
    {
        private readonly long started = Stopwatch.GetTimestamp();
        private volatile bool shown;
        private int identicalPictures;

        public TimeSpan Target => target;

        public TimeSpan? PreviousTarget => previousTarget;

        public TimeSpan PreviousPosition => previousPosition;

        public TimeSpan Timeout => timeout;

        public TimeSpan Elapsed => Stopwatch.GetElapsedTime(started);

        /// <summary>True once this seek's picture has reached the sink. Only this may claim the target position.</summary>
        public bool IsShown => shown;

        // Wait completion, also reached by timeout when no picture ever arrives. A seek that
        // settled this way without being shown did not land, so snapshots must not report its
        // target; callers waiting to issue the next seek still need this signal.
        public bool IsSettled => shown || Elapsed >= timeout;

        // Callbacks arrive on the video thread. A different picture is this seek's. An identical
        // one may only be LibVLC redisplaying the paused picture, so it takes a second identical
        // callback: a seek onto still or black content produces those continuously once its
        // picture is out, while a seek whose decode is still pending produces none (measured
        // against LibVLC 3 callbacks around paused seeks).
        public bool Matches(byte[] picture)
        {
            if (shown)
            {
                return false;
            }

            if (pictureBefore is null || !picture.AsSpan().SequenceEqual(pictureBefore))
            {
                return true;
            }

            return ++identicalPictures > 1;
        }

        // Called after the picture reaches the sink, so a returning seek finds it there.
        public void Publish() => shown = true;
    }
}
