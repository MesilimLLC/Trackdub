using Trackdub.Contracts;
using Trackdub.Domain.Media;

namespace Trackdub.TestDoubles;

public sealed class FakeMediaProbe : IMediaProbe
{
    private readonly List<string> calls = [];

    public IReadOnlyList<string> Calls => calls;

    public MediaProbeSnapshot Snapshot { get; set; } = new(
        "mp4",
        "MP4",
        DurationSeconds: 1d,
        BitRate: null,
        AudioStreams:
        [
            new MediaAudioStream(0, "aac", Channels: 2, SampleRate: 48000, DurationSeconds: 1d)
        ],
        VideoStreams:
        [
            new MediaVideoStream(1, "h264", Width: 64, Height: 64, FrameRate: 24d, DurationSeconds: 1d)
        ],
        SubtitleStreams: []);

    /// <summary>Snapshots for specific paths; other paths return <see cref="Snapshot"/>.</summary>
    public Dictionary<string, MediaProbeSnapshot> SnapshotsByPath { get; } = new(StringComparer.Ordinal);

    public bool HasVideoFrames { get; set; } = true;

    public List<(string SourcePath, double FromSeconds, double ToSeconds)> FrameChecks { get; } = [];

    public Task<bool> HasVideoFramesBetweenAsync(string sourcePath, double fromSeconds, double toSeconds, CancellationToken cancellationToken)
    {
        FrameChecks.Add((sourcePath, fromSeconds, toSeconds));
        return Task.FromResult(HasVideoFrames);
    }

    public Task<MediaProbeSnapshot> ProbeAsync(string sourcePath, CancellationToken cancellationToken)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(sourcePath);
        cancellationToken.ThrowIfCancellationRequested();
        calls.Add(sourcePath);
        return Task.FromResult(SnapshotsByPath.GetValueOrDefault(sourcePath, Snapshot));
    }
}
