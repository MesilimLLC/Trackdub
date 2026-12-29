namespace Trackdub.Contracts.Pipeline;

public interface IVideoFrameExtractor
{
    /// <summary>
    /// Extracts video frames between the given timestamps as raw RGBA binary files.
    /// Output files are named frame_000001.rgba ... and each contains exactly
    /// <see cref="FrameExtractionResult.FrameWidth"/> × <see cref="FrameExtractionResult.FrameHeight"/> × 4 bytes.
    /// </summary>
    Task<FrameExtractionResult> ExtractTurnFramesAsync(
        string videoPath,
        double startSeconds,
        double endSeconds,
        string outputDirectory,
        CancellationToken cancellationToken);
}

/// <summary>Explicit fixed-rate decoding for temporal models trained at a specified frame rate.</summary>
public interface IFixedRateVideoFrameExtractor : IVideoFrameExtractor
{
    Task<FrameExtractionResult> ExtractTurnFramesAtRateAsync(
        string videoPath, double startSeconds, double endSeconds, string outputDirectory,
        int frameRate, CancellationToken cancellationToken);
}
/// <summary>Bounded first-frame decoding using the same seek and rate filter as turn extraction.</summary>
public interface IFixedRateFirstFrameExtractor : IFixedRateVideoFrameExtractor
{
    Task<FrameExtractionResult> ExtractFirstFrameAtRateAsync(
        string videoPath, double startSeconds, double endSeconds, string outputDirectory,
        int frameRate, CancellationToken cancellationToken);
}

public interface IVideoFrameAssembler
{
    /// <summary>
    /// Assembles raw RGBA binary frames from a directory into a video file.
    /// Frame files must be named frame_000001.rgba, frame_000002.rgba, etc.
    /// </summary>
    Task AssembleFramesAsync(
        string framesDirectory,
        string outputVideoPath,
        int width,
        int height,
        double frameRate,
        CancellationToken cancellationToken);
}

public sealed record FrameExtractionResult(
    string FramesDirectory,
    int FrameWidth,
    int FrameHeight,
    int FrameCount,
    double FrameRate);
