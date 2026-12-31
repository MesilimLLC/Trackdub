using Trackdub.Domain.VisualTracking;

namespace Trackdub.Contracts.VisualTracking;

/// <summary>A verified PNG frame exported from the exact original source timeline.</summary>
public sealed record ExactSourceFrameFile(
    long SourcePts, string Path, string Sha256, int Width, int Height);

/// <summary>Shared per-request bounds for exact frame decode. Callers split larger unions
/// within one verified session instead of weakening the decoder's memory bounds.</summary>
public static class ExactSourceFrameLimits
{
    public const int MaxFramesPerRequest = 10_000;
    public const long MaxDecodedBytesPerRequest = 4L * 1024 * 1024 * 1024;

    public static int MaxFramesFor(VisualSourceKey source)
    {
        ArgumentNullException.ThrowIfNull(source);
        Int128 frameBytes = (Int128)source.Width * source.Height * 4;
        if (frameBytes <= 0)
        {
            throw new ArgumentOutOfRangeException(nameof(source), "Frame geometry must be positive.");
        }
        long byteBound = frameBytes > MaxDecodedBytesPerRequest
            ? 0
            : MaxDecodedBytesPerRequest / (long)frameBytes;
        if (byteBound == 0)
        {
            throw new InvalidDataException("One decoded source frame exceeds the documented byte bound.");
        }
        return (int)Math.Min((long)MaxFramesPerRequest, byteBound);
    }
}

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
