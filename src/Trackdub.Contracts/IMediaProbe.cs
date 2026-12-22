using Trackdub.Domain.Media;

namespace Trackdub.Contracts;

public interface IMediaProbe
{
    Task<MediaProbeSnapshot> ProbeAsync(string sourcePath, CancellationToken cancellationToken);

    /// <summary>
    /// Whether the first video track starts a new frame between two times, measured from the start of the file.
    /// Returns true when that cannot be determined.
    /// </summary>
    Task<bool> HasVideoFramesBetweenAsync(string sourcePath, double fromSeconds, double toSeconds, CancellationToken cancellationToken) =>
        Task.FromResult(true);
}
