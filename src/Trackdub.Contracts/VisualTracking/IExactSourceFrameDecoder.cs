using Trackdub.Domain.VisualTracking;

namespace Trackdub.Contracts.VisualTracking;

/// <summary>Decodes one exact original video PTS, with the reviewed source fingerprint and geometry verified.</summary>
public interface IExactSourceFrameDecoder
{
    Task<SourceRgbaFrame> DecodeFrameAsync(string sourcePath, VisualSourceKey source, long framePts, CancellationToken cancellationToken);
}
