using Trackdub.Domain.VisualTracking;

namespace Trackdub.Contracts.VisualTracking;

/// <summary>A verified PNG frame exported from the exact original source timeline.</summary>
public sealed record ExactSourceFrameFile(
    long SourcePts, string Path, string Sha256, int Width, int Height);

/// <summary>One source verification/probe scope shared by multi-frame decode and export.
/// The session must be completed before any map publication.</summary>
public interface IExactSourceFrameSession : IAsyncDisposable
{
    Task<IReadOnlyList<long>> EnumerateFramePtsAsync(CancellationToken cancellationToken);

    IAsyncEnumerable<SourceRgbaFrame> DecodeFramesAsync(
        IReadOnlyList<long> framePts, CancellationToken cancellationToken);

    Task<IReadOnlyList<ExactSourceFrameFile>> ExportFramesAsync(
        IReadOnlyList<long> framePts, string destinationDirectory, CancellationToken cancellationToken);

    Task CompleteAsync(CancellationToken cancellationToken);
}

/// <summary>Decodes one exact original video PTS, with the reviewed source fingerprint and geometry verified.</summary>
public interface IExactSourceFrameDecoder
{
    Task<SourceRgbaFrame> DecodeFrameAsync(string sourcePath, VisualSourceKey source, long framePts, CancellationToken cancellationToken);

    Task<IExactSourceFrameSession> OpenSessionAsync(
        string sourcePath, VisualSourceKey source, CancellationToken cancellationToken);
}
