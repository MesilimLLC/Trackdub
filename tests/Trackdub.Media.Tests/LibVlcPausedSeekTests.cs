using Trackdub.Media.Playback;
using PausedSeek = Trackdub.Media.Playback.LibVlcCompositedPlaybackBackend.PausedSeek;

namespace Trackdub.Media.Tests;

public sealed class LibVlcPausedSeekTests
{
    private static readonly byte[] PictureBefore = [1, 2, 3, 4];
    private static readonly byte[] DifferentPicture = [5, 6, 7, 8];

    private static PausedSeek CreateSeek(TimeSpan? timeout = null) => new(
        target: TimeSpan.FromSeconds(12),
        previousTarget: TimeSpan.FromSeconds(3),
        previousPosition: TimeSpan.FromSeconds(3),
        pictureBefore: PictureBefore,
        timeout: timeout ?? TimeSpan.FromSeconds(2));

    [Fact]
    public void Different_picture_matches_immediately()
    {
        PausedSeek seek = CreateSeek();

        Assert.True(seek.Matches(DifferentPicture));
        Assert.False(seek.IsShown, "not shown until published to the sink");

        seek.Publish();

        Assert.True(seek.IsShown);
        Assert.True(seek.IsSettled);
        Assert.False(seek.Matches(DifferentPicture), "a shown seek matches nothing further");
    }

    [Fact]
    public void First_picture_matches_when_nothing_was_shown_before()
    {
        PausedSeek seek = new(
            target: TimeSpan.FromSeconds(12),
            previousTarget: null,
            previousPosition: TimeSpan.Zero,
            pictureBefore: null,
            timeout: TimeSpan.FromSeconds(2));

        Assert.True(seek.Matches(PictureBefore));
    }

    [Fact]
    public void Identical_picture_matches_on_second_callback()
    {
        PausedSeek seek = CreateSeek();

        // The first identical callback may be LibVLC redisplaying the paused picture.
        Assert.False(seek.Matches(PictureBefore));
        Assert.False(seek.IsShown);

        // Once the seek's own picture is out, identical callbacks keep arriving; the
        // second one settles promptly instead of waiting out the timeout.
        Assert.True(seek.Matches(PictureBefore));

        seek.Publish();

        Assert.True(seek.IsShown);
        Assert.True(seek.IsSettled);
    }

    [Fact]
    public async Task Timed_out_seek_is_settled_but_not_shown()
    {
        PausedSeek seek = CreateSeek(timeout: TimeSpan.FromMilliseconds(50));

        await Task.Delay(150, TestContext.Current.CancellationToken);

        Assert.True(seek.IsSettled, "waiters must be released at the timeout");
        Assert.False(seek.IsShown, "a seek whose picture never arrived must not claim its target");
    }
}
