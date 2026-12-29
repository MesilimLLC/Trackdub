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
        var detector = new BlazeFaceOnnxFaceDetector(extractor, () => path, null);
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
            var candidates = await detector.DetectCandidatesCoreAsync(pixels, path, cancellationToken, strictOutput: true).ConfigureAwait(false);
            result.Add(new(frame.Pts, Normalize(frame, candidates)));
            previousPts = frame.Pts;
        }
        if (result.Count == 0)
        {
            throw new InvalidDataException("No source frames were supplied.");
        }
        return new(source, version, result.ToImmutable());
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
