namespace Trackdub.Domain.Media;

public sealed record MediaProbeSnapshot(
    string FormatName,
    string? FormatLongName,
    double DurationSeconds,
    long? BitRate,
    IReadOnlyList<MediaAudioStream> AudioStreams,
    IReadOnlyList<MediaVideoStream> VideoStreams,
    IReadOnlyList<MediaSubtitleStream>? SubtitleStreams = null);

/// <param name="EndSeconds">When the track ends, measured from the start of the file; null when the container does not say.</param>
public sealed record MediaAudioStream(
    int Index,
    string CodecName,
    int Channels,
    int SampleRate,
    double DurationSeconds,
    double? EndSeconds = null);

/// <param name="EndSeconds">When the track ends, measured from the start of the file; null when the container does not say.</param>
public sealed record MediaVideoStream(
    int Index,
    string CodecName,
    int Width,
    int Height,
    double FrameRate,
    double DurationSeconds,
    string? PixelFormat = null,
    string? ColorSpace = null,
    string? ColorTransfer = null,
    string? ColorPrimaries = null,
    double? EndSeconds = null);

public sealed record MediaSubtitleStream(
    int Index,
    string CodecName,
    string? Language);
