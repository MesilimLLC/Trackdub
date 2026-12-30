using System.Collections.Immutable;
using Trackdub.Contracts.Pipeline;
using Trackdub.Contracts.VisualTracking;
using Trackdub.Domain.VisualTracking;
using Trackdub.Inference.Runtime.ModelManifest;

namespace Trackdub.Inference.Onnx.FaceAnalysis;

/// <summary>Reuses the approved BlazeFace detector and weighted NMS on caller-decoded source frames.
/// Model acquisition is deliberately outside this API. No video or speaker edits.</summary>
public sealed class PinnedSourceFaceCandidateDetector(
    BenchmarkModelPathResolver resolver, BundledModelManifestRegistry registry,
    IVideoFrameExtractor extractor) : ISourceFaceCandidateDetector
{
    /// <summary>Opt in for panoramic material where letterboxing makes faces too small.</summary>
    public bool ScanWideFrames { get; init; }

    private const int MaximumFrames = 10000;

    public async Task<SourceFaceCandidates> DetectAsync(VisualSourceKey source,
        IAsyncEnumerable<SourceRgbaFrame> frames, CancellationToken cancellationToken)
    {
        ArgumentNullException.ThrowIfNull(source);
        ArgumentNullException.ThrowIfNull(frames);
        new VisualMap(source, [], [], [], []).Validate();
        if (source.Rotation != 0 || source.SarNumerator != source.SarDenominator)
        {
            throw new NotSupportedException("Source-frame detection requires verified unrotated square-pixel display geometry.");
        }
        cancellationToken.ThrowIfCancellationRequested();
        string path = FaceAnalysisModelPaths.RequirePinnedCompanion(registry,
            FaceAnalysisModelPaths.DetectorModelId, FaceAnalysisModelPaths.DetectorFileName,
            FaceAnalysisModelPaths.ResolveDetector(resolver));
        if (!registry.TryResolve(FaceAnalysisModelPaths.DetectorModelId, out var resolved) || resolved is null ||
            !resolved.Entry.DownloadFileHashes.TryGetValue(FaceAnalysisModelPaths.DetectorFileName, out string? detectorHash))
        {
            throw new InvalidOperationException("Pinned face detector manifest entry is unavailable.");
        }
        string version = $"{FaceAnalysisModelPaths.DetectorEngineFamily}:{detectorHash}:weighted-nms-v1";
        bool tiled = ScanWideFrames && source.Width >= 2L * source.Height;
        if (tiled)
        {
            version += ":wide-squares-v1";
        }
        var detector = new BlazeFaceOnnxFaceDetector(extractor, () => path, null);
        return await DetectFramesAsync(source, version, frames,
            (pixels, ct) => detector.DetectCandidatesCoreAsync(pixels, path, ct, strictOutput: true),
            cancellationToken).ConfigureAwait(false);
    }

    internal async Task<SourceFaceCandidates> DetectFramesAsync(VisualSourceKey source, string version,
        IAsyncEnumerable<SourceRgbaFrame> frames,
        Func<TurnFrame, CancellationToken, Task<IReadOnlyList<FaceDetectionResult>>> detectCandidates,
        CancellationToken cancellationToken)
    {
        bool tiled = ScanWideFrames && source.Width >= 2L * source.Height;
        var result = ImmutableArray.CreateBuilder<VisualFaceFrame>();
        long? previousPts = null;
        await foreach (var frame in frames.WithCancellation(cancellationToken).ConfigureAwait(false))
        {
            if (result.Count >= MaximumFrames || frame.Pts <= previousPts ||
                frame.Pts < source.OriginPts || (Int128)frame.Pts - source.OriginPts >= source.DurationPts ||
                frame.Width != source.Width || frame.Height != source.Height ||
                (long)frame.Width * frame.Height > 16_777_216 || frame.Pixels is null)
            {
                throw new InvalidDataException("Invalid or unbounded source-frame sequence.");
            }
            var pixels = new TurnFrame(frame.Pixels, frame.Width, frame.Height);
            if (!pixels.HasValidPixels)
            {
                throw new InvalidDataException("Decoded source-frame pixels are invalid.");
            }

            // Use the strict core method, not the preview API that converts a failed inference into no candidates.
            var observations = tiled
                ? await ScanAsync(frame, detectCandidates, cancellationToken).ConfigureAwait(false)
                : Normalize(frame, await detectCandidates(pixels, cancellationToken).ConfigureAwait(false));
            result.Add(new(frame.Pts, observations));
            previousPts = frame.Pts;
        }
        if (result.Count == 0)
        {
            throw new InvalidDataException("No source frames were supplied.");
        }
        return new(source, version, result.ToImmutable());
    }

    internal static int[] WindowStarts(int width, int height)
    {
        int span = width - height;
        int steps = (int)Math.Ceiling(span / (.65 * height));
        if (steps is < 1 or > 31)
        {
            throw new NotSupportedException("Wide-frame scanning supports up to 32 windows.");
        }
        return [.. Enumerable.Range(0, steps + 1).Select(i => (int)((long)i * span / steps)).Distinct()];
    }

    private static async Task<ImmutableArray<VisualObservation>> ScanAsync(SourceRgbaFrame frame,
        Func<TurnFrame, CancellationToken, Task<IReadOnlyList<FaceDetectionResult>>> detectCandidates,
        CancellationToken cancellationToken)
    {
        int side = frame.Height;
        byte[] pixels = new byte[checked(side * side * 4)];
        List<VisualObservation> all = [];
        foreach (int start in WindowStarts(frame.Width, side))
        {
            cancellationToken.ThrowIfCancellationRequested();
            for (int y = 0; y < side; y++)
            {
                Buffer.BlockCopy(frame.Pixels, ((y * frame.Width) + start) * 4, pixels, y * side * 4, side * 4);
            }
            var candidates = await detectCandidates(new TurnFrame(pixels, side, side), cancellationToken)
                .ConfigureAwait(false);
            var tile = new SourceRgbaFrame(frame.Pts, side, side, pixels);
            foreach (var face in Normalize(tile, candidates))
            {
                all.Add(ToDisplay(face, start, side, frame.Width));
            }
        }
        return SuppressDuplicates(all);
    }

    internal static VisualObservation ToDisplay(VisualObservation face, int start, int side, int width)
    {
        double x = Math.Clamp((start + (face.X * side)) / width, 0, 1);
        return face with { X = x, Width = Math.Min(1 - x, face.Width * side / width) };
    }

    internal static ImmutableArray<VisualObservation> SuppressDuplicates(IEnumerable<VisualObservation> candidates)
    {
        var kept = ImmutableArray.CreateBuilder<VisualObservation>();
        var ranked = candidates.Where(f => f.Width * f.Height > 0).OrderByDescending(f => f.Confidence);
        // Evaluate lazily so every candidate is compared against the current retained set.
        foreach (var face in ranked.Where(f => !kept.Any(other => Overlap(f, other) > .4)))
        {
            kept.Add(face);
        }
        return kept.ToImmutable();
    }

    private static double Overlap(VisualObservation a, VisualObservation b)
    {
        double width = Math.Max(0, Math.Min(a.X + a.Width, b.X + b.Width) - Math.Max(a.X, b.X));
        double height = Math.Max(0, Math.Min(a.Y + a.Height, b.Y + b.Height) - Math.Max(a.Y, b.Y));
        double area = width * height;
        double union = (a.Width * a.Height) + (b.Width * b.Height) - area;
        return union > 0 ? area / union : 0;
    }

    internal static ImmutableArray<VisualObservation> Normalize(SourceRgbaFrame frame,
        IReadOnlyList<FaceDetectionResult> candidates)
    {
        var observations = ImmutableArray.CreateBuilder<VisualObservation>();
        foreach (var candidate in candidates)
        {
            if (!candidate.FaceFound || candidate.PrimaryFace is not { } face ||
                !(candidate.Confidence >= 0 && candidate.Confidence <= 1) ||
                !double.IsFinite(face.X) || !double.IsFinite(face.Y) ||
                !double.IsFinite(face.Width) || !double.IsFinite(face.Height) ||
                !double.IsFinite(face.X + face.Width) || !double.IsFinite(face.Y + face.Height) ||
                face.Width <= 0 || face.Height <= 0)
            {
                throw new InvalidDataException("Face detector returned an invalid candidate.");
            }
            double left = Math.Clamp(face.X / frame.Width, 0, 1);
            double top = Math.Clamp(face.Y / frame.Height, 0, 1);
            double right = Math.Clamp((face.X + face.Width) / frame.Width, 0, 1);
            double bottom = Math.Clamp((face.Y + face.Height) / frame.Height, 0, 1);
            if (right > left && bottom > top)
            {
                observations.Add(new(frame.Pts, left, top, right - left, bottom - top, candidate.Confidence));
            }
        }
        return observations.ToImmutable();
    }
}
