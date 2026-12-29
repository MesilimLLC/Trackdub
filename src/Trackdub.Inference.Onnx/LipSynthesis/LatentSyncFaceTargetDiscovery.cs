using System.Diagnostics;
using System.Security.Cryptography;
using Trackdub.Contracts.Pipeline;
using Trackdub.Domain.LipSynthesis;
using Trackdub.Inference.Onnx.FaceAnalysis;
using Trackdub.Inference.Runtime.ModelManifest;

namespace Trackdub.Inference.Onnx.LipSynthesis;

/// <summary>Local preview of pinned detector candidates; does not allocate a synthesis session,
/// infer speaker identity, or change the release gate.</summary>
public sealed class LatentSyncFaceTargetDiscovery : ILipSynthesisFaceTargetDiscovery
{
    private readonly IVideoFrameExtractor extractor;
    private readonly Func<TurnFrame, CancellationToken, Task<IReadOnlyList<FaceDetectionResult>>> detect;

    public LatentSyncFaceTargetDiscovery(IVideoFrameExtractor extractor, BenchmarkModelPathResolver resolver,
        BundledModelManifestRegistry registry)
        : this(extractor, async (frame, cancellationToken) =>
        {
            cancellationToken.ThrowIfCancellationRequested();
            string path = FaceAnalysisModelPaths.RequirePinnedCompanion(registry,
                FaceAnalysisModelPaths.DetectorModelId, FaceAnalysisModelPaths.DetectorFileName,
                FaceAnalysisModelPaths.ResolveDetector(resolver));
            var detector = new BlazeFaceOnnxFaceDetector(extractor, () => path, null);
            return await detector.DetectCandidatesAsync(frame, cancellationToken).ConfigureAwait(false);
        })
    {
        ArgumentNullException.ThrowIfNull(resolver);
        ArgumentNullException.ThrowIfNull(registry);
    }

    internal LatentSyncFaceTargetDiscovery(IVideoFrameExtractor extractor,
        Func<TurnFrame, CancellationToken, Task<IReadOnlyList<FaceDetectionResult>>> detect)
    {
        this.extractor = extractor ?? throw new ArgumentNullException(nameof(extractor));
        this.detect = detect ?? throw new ArgumentNullException(nameof(detect));
    }

    public async Task<LipSynthesisFaceTargetDiscoveryResult> DiscoverAsync(FaceAnalysisRequest request,
        CancellationToken cancellationToken)
    {
        ArgumentNullException.ThrowIfNull(request);
        cancellationToken.ThrowIfCancellationRequested();
        if (extractor is not IFixedRateFirstFrameExtractor firstFrame)
            return new(null, "A bounded fixed-rate first-frame decoder is unavailable.");
        if (request.Start < TimeSpan.Zero || request.End <= request.Start ||
            (request.End - request.Start).TotalSeconds > LatentSyncTemporalTurnRunner.MaxFrames /
                (double)LatentSyncTemporalTurnRunner.FrameRate || string.IsNullOrWhiteSpace(request.VideoPath))
            return new(null, "Invalid or unbounded repair turn.");
        string directory = Path.Join(Path.GetTempPath(), $"trackdub-face-target-{Guid.NewGuid():N}");
        Directory.CreateDirectory(directory);
        try
        {
            FrameExtractionResult result = await firstFrame.ExtractFirstFrameAtRateAsync(request.VideoPath,
                request.Start.TotalSeconds, request.End.TotalSeconds, directory,
                LatentSyncTemporalTurnRunner.FrameRate, cancellationToken).ConfigureAwait(false);
            if (result.FrameCount != 1 || !LatentSyncTemporalTurnRunner.IsFixedFrameRate(result.FrameRate) ||
                result.FrameWidth <= 0 || result.FrameHeight <= 0 ||
                (long)result.FrameWidth * result.FrameHeight > 16_777_216)
                return new(null, "The bounded first-frame decoder returned invalid metadata.");

            // Only consume the owned scratch directory, never a path supplied by the decoder.
            string path = Path.Join(directory, "frame_000001.rgba");
            long bytes = (long)result.FrameWidth * result.FrameHeight * 4;
            if (!File.Exists(path) || new FileInfo(path).Length != bytes)
                return new(null, "Decoded first-frame pixels do not match the expected dimensions.");
            byte[] rgba = await File.ReadAllBytesAsync(path, cancellationToken).ConfigureAwait(false);
            var frame = new TurnFrame(rgba, result.FrameWidth, result.FrameHeight);
            if (!frame.HasValidPixels)
                return new(null, "Decoded first-frame pixels are invalid.");
            var candidates = await detect(frame, cancellationToken).ConfigureAwait(false);
            cancellationToken.ThrowIfCancellationRequested();
            return BuildResult(frame, candidates);
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException or InvalidOperationException or InvalidDataException or NotSupportedException)
        {
            return new(null, "First-frame decode or approved face detector failed.");
        }
        finally
        {
            try { Directory.Delete(directory, recursive: true); }
            catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
            {
                Trace.TraceWarning("Private face-target staging cleanup failed: {0} (0x{1:X8}).",
                    ex.GetType().Name, ex.HResult);
            }
        }
    }

    internal static LipSynthesisFaceTargetDiscoveryResult BuildResult(TurnFrame frame,
        IReadOnlyList<FaceDetectionResult> candidates)
    {
        if (!frame.HasValidPixels)
            return new(null, "Decoded first-frame pixels are invalid.");
        string hash = Convert.ToHexString(SHA256.HashData(frame.Rgba));
        var list = new List<LipSynthesisFaceTargetCandidate>();
        foreach (var candidate in candidates)
        {
            if (!candidate.FaceFound || candidate.PrimaryFace is not { } box ||
                !LatentSyncTemporalFaceTrack.ValidRegion(box) || !double.IsFinite(candidate.Confidence) ||
                candidate.Confidence is < 0 or > 1)
                return new(null, "Detector returned invalid face candidates.");
            double left = Math.Clamp(box.X / frame.Width, 0, 1);
            double top = Math.Clamp(box.Y / frame.Height, 0, 1);
            double right = Math.Clamp((box.X + box.Width) / frame.Width, 0, 1);
            double bottom = Math.Clamp((box.Y + box.Height) / frame.Height, 0, 1);
            if (right <= left || bottom <= top)
                continue;
            var normalized = new FaceRegion(left, top, right - left, bottom - top);
            // Every rival is checked by the same initial-match rule as actual repair.
            // A low-confidence or cropped candidate remains visible but cannot be selected.
            LipSynthesisFaceAnchor? anchor = null;
            if (box.X >= 0 && box.Y >= 0 && box.X + box.Width <= frame.Width &&
                box.Y + box.Height <= frame.Height &&
                LatentSyncApprovedFaceTrack.TryMatch(box, candidates, .55, out var matched) &&
                ReferenceEquals(matched, candidate))
                anchor = new(normalized.X, normalized.Y, normalized.Width, normalized.Height, hash);
            list.Add(new(normalized, candidate.Confidence, anchor));
        }
        return new(new(frame.Width, frame.Height, frame.Rgba, hash, list.AsReadOnly()),
            list.Any(x => x.SelectableAnchor is not null) ? null : "No unambiguous selectable face on this frame.");
    }
}
