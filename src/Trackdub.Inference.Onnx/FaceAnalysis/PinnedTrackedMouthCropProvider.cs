using System.Collections.Immutable;
using System.Runtime.CompilerServices;
using Trackdub.Contracts.Pipeline;
using Trackdub.Contracts.VisualTracking;
using Trackdub.Domain.LipSynthesis;
using Trackdub.Domain.VisualTracking;
using Trackdub.Inference.Runtime.ModelManifest;

namespace Trackdub.Inference.Onnx.FaceAnalysis;

public sealed class PinnedTrackedMouthCropProvider(
    BenchmarkModelPathResolver resolver, BundledModelManifestRegistry registry,
    IFaceDetector faceDetector, IVideoFrameExtractor extractor) : ITrackedMouthCropProvider
{
    public const string Recipe = "mouth-gray-u8-96-25fps-v1";
    private const int Size = 96;
    private const int Rate = 25;
    private const int MaxFrames = 2500;

    public Task<TrackedMouthCropBatch> ExtractAsync(VisualMap map, Guid trackId, VisualInterval range,
        IAsyncEnumerable<SourceRgbaFrame> frames, CancellationToken cancellationToken)
    {
        ArgumentNullException.ThrowIfNull(map);
        ArgumentNullException.ThrowIfNull(frames);
        map.Validate();
        var track = RequireTrack(map, trackId);
        var shot = map.Shots.Single(s => s.Id == track.ShotId);
        var source = map.Source;
        if (!shot.Range.Contains(range))
        {
            throw new ArgumentException("Mouth crop span must be inside one track shot.");
        }
        long divisor = (long)source.TimeBaseNumerator * Rate;
        if (source.Rotation != 0 || source.SarNumerator != source.SarDenominator ||
            divisor <= 0 || source.TimeBaseDenominator % divisor != 0)
        {
            throw new NotSupportedException("Mouth crops require verified square-pixel, unrotated, exact 25 fps source-grid frames.");
        }
        long step = source.TimeBaseDenominator / divisor;
        long length = range.End - range.Start;
        if (step <= 0 ||
            ((Int128)range.Start - source.OriginPts) % step != 0 || length % step != 0 || length / step > MaxFrames)
        {
            throw new NotSupportedException("Mouth crop span is not on the bounded exact source grid.");
        }
        var cells = ImmutableArray.CreateBuilder<VisualMappedFrame>(checked((int)(length / step)));
        for (long pts = range.Start; pts < range.End; pts = checked(pts + step))
        {
            cells.Add(new(new(pts, checked(pts + step)), pts));
        }
        return ExtractCoreAsync(map, track, cells.MoveToImmutable(), null, frames, cancellationToken);
    }

    public Task<TrackedMouthCropBatch> ExtractMappedAsync(VisualMap map, Guid trackId, VisualFrameGridPlan plan,
        IAsyncEnumerable<SourceRgbaFrame> frames, CancellationToken cancellationToken)
    {
        ArgumentNullException.ThrowIfNull(map);
        ArgumentNullException.ThrowIfNull(plan);
        ArgumentNullException.ThrowIfNull(frames);
        map.Validate();
        var track = RequireTrack(map, trackId);
        plan.Validate(map.Source, map.Shots.Single(s => s.Id == track.ShotId));
        if (map.Source.Rotation != 0 || map.Source.SarNumerator != map.Source.SarDenominator ||
            plan.FrameRate != Rate || plan.Cells.Length > MaxFrames)
        {
            throw new NotSupportedException("Mapped mouth crops require a bounded, square-pixel, unrotated 25 fps target grid.");
        }
        return ExtractCoreAsync(map, track, plan.Cells, plan, frames, cancellationToken);
    }

    private static VisualTrack RequireTrack(VisualMap map, Guid trackId) =>
        map.Tracks.SingleOrDefault(t => t.Id == trackId)
            ?? throw new ArgumentException("Unknown visual track.", nameof(trackId));

    private async Task<TrackedMouthCropBatch> ExtractCoreAsync(VisualMap map, VisualTrack track,
        ImmutableArray<VisualMappedFrame> cells, VisualFrameGridPlan? plan,
        IAsyncEnumerable<SourceRgbaFrame> frames, CancellationToken cancellationToken)
    {
        var source = map.Source;
        cancellationToken.ThrowIfCancellationRequested();
        string model = FaceAnalysisModelPaths.RequirePinnedCompanion(registry,
            FaceAnalysisModelPaths.LandmarkModelId, FaceAnalysisModelPaths.LandmarkFileName,
            FaceAnalysisModelPaths.ResolveLandmarks(resolver));
        if (!registry.TryResolve(FaceAnalysisModelPaths.LandmarkModelId, out var resolved) || resolved is null ||
            !resolved.Entry.DownloadFileHashes.TryGetValue(FaceAnalysisModelPaths.LandmarkFileName, out string? modelHash))
        {
            throw new InvalidOperationException("Pinned landmark model manifest entry is unavailable.");
        }
        string version = $"{FaceAnalysisModelPaths.LandmarkEngineFamily}:{modelHash}:mouth-crop-v1";
        var landmarks = new MediaPipeFaceLandmarkProvider(faceDetector, extractor, () => model, null);
        var observations = track.Observations.ToDictionary(o => o.Pts);
        var others = map.Tracks.Where(t => t.Id != track.Id && t.ShotId == track.ShotId)
            .SelectMany(t => t.Observations).ToLookup(o => o.Pts);
        var result = ImmutableArray.CreateBuilder<TrackedMouthCrop>();
        await foreach (var (mapping, frame) in ReadMappedFramesAsync(cells, frames, cancellationToken).ConfigureAwait(false))
        {
            VisualInterval cell = mapping.TargetRange;
            if (frame is null)
            {
                result.Add(new(cell, TrackedMouthCropStatus.MissingSourceFrame, null));
                continue;
            }
            if (frame.Width != source.Width || frame.Height != source.Height || frame.Pixels is null)
            {
                throw new InvalidDataException("Mouth crop source frames are geometrically incompatible.");
            }
            var pixels = new TurnFrame(frame.Pixels, frame.Width, frame.Height);
            if (!pixels.HasValidPixels || (long)frame.Width * frame.Height > 16_777_216)
            {
                throw new InvalidDataException("Invalid decoded mouth crop pixels.");
            }
            if (!observations.TryGetValue(frame.Pts, out var face) || face.Confidence < .5)
            {
                result.Add(new(cell, TrackedMouthCropStatus.MissingObservation, null, frame.Pts));
            }
            else
            {
                var region = ToPixels(face, frame.Width, frame.Height);
                FaceLandmarkResult mesh;
                try
                {
                    mesh = await landmarks.DetectFrameCoreAsync(pixels, region, 0, model, cancellationToken).ConfigureAwait(false);
                }
                catch (Exception ex) when (ex is not OperationCanceledException)
                {
                    System.Diagnostics.Trace.TraceWarning($"Mouth crop landmark detection failed at PTS {frame.Pts}: {ex.Message}");
                    result.Add(new(cell, TrackedMouthCropStatus.UnusableLandmarks, null, frame.Pts));
                    continue;
                }

                var crop = Crop(pixels, cell, region, mesh, others[frame.Pts]
                    .Select(o => ToPixels(o, frame.Width, frame.Height)).ToArray());
                result.Add(crop with { SourceObservationPts = frame.Pts });
            }
        }
        return new(source, track.Id, version, Recipe, result.ToImmutable(), plan);
    }

    internal static async IAsyncEnumerable<(VisualMappedFrame Mapping, SourceRgbaFrame? Frame)> ReadMappedFramesAsync(
        ImmutableArray<VisualMappedFrame> cells, IAsyncEnumerable<SourceRgbaFrame> frames,
        [EnumeratorCancellation] CancellationToken cancellationToken = default)
    {
        await using var decoded = frames.GetAsyncEnumerator(cancellationToken);
        foreach (var cell in cells)
        {
            cancellationToken.ThrowIfCancellationRequested();
            if (cell.SourcePts is null)
            {
                yield return (cell, null);
                continue;
            }
            if (!await decoded.MoveNextAsync().ConfigureAwait(false) || decoded.Current.Pts != cell.SourcePts.Value)
            {
                throw new InvalidDataException("Mouth crop source frames are missing, shifted or not the planned original PTS.");
            }
            yield return (cell, decoded.Current);
        }
        if (await decoded.MoveNextAsync().ConfigureAwait(false))
        {
            throw new InvalidDataException("Unexpected extra decoded mouth crop frame.");
        }
    }

    private static FaceRegion ToPixels(VisualObservation o, int width, int height) =>
        new(o.X * width, o.Y * height, o.Width * width, o.Height * height);

    internal static TrackedMouthCrop Crop(TurnFrame frame, VisualInterval range, FaceRegion face,
        FaceLandmarkResult mesh, IReadOnlyList<FaceRegion> others)
    {
        TrackedMouthCrop Gap(TrackedMouthCropStatus reason) => new(range, reason, null);
        if (!mesh.LandmarksFound || !mesh.IsStable || mesh.MouthOccluded ||
            mesh.LandmarkPoints is not { Count: >= 292 } points)
        {
            return Gap(TrackedMouthCropStatus.UnusableLandmarks);
        }
        var left = points[FaceMeshTopology.MouthCornerLeft];
        var right = points[FaceMeshTopology.MouthCornerRight];
        if (left.X > right.X) (left, right) = (right, left);
        bool Inside((float X, float Y) p) => p.X >= face.X && p.X <= face.X + face.Width &&
            p.Y >= face.Y && p.Y <= face.Y + face.Height;
        if (!Inside(left) || !Inside(right))
        {
            return Gap(TrackedMouthCropStatus.UnsafeCrop);
        }

        double dx = right.X - left.X, dy = right.Y - left.Y;
        double width = Math.Sqrt((dx * dx) + (dy * dy));
        double side = width * 2.2;
        double angle = Math.Atan2(dy, dx);
        if (double.IsNaN(side) || side < 16 || Math.Abs(angle) > Math.PI / 4)
        {
            return Gap(TrackedMouthCropStatus.UnsafeCrop);
        }
        double centerX = (left.X + right.X) / 2, centerY = (left.Y + right.Y) / 2;
        double cos = Math.Cos(angle), sin = Math.Sin(angle);
        double extent = side / 2 * (Math.Abs(cos) + Math.Abs(sin));
        if (centerX - extent < 0 || centerY - extent < 0 ||
            centerX + extent > frame.Width || centerY + extent > frame.Height)
        {
            return Gap(TrackedMouthCropStatus.UnsafeCrop);
        }
        if (others.Any(o => o.X < centerX + extent && o.X + o.Width > centerX - extent &&
            o.Y < centerY + extent && o.Y + o.Height > centerY - extent))
        {
            return Gap(TrackedMouthCropStatus.CompetingFace);
        }

        byte[] crop = new byte[Size * Size];
        Span<float> rgb = stackalloc float[3];
        for (int y = 0; y < Size; y++)
            for (int x = 0; x < Size; x++)
            {
                double localX = (((x + .5) / Size) - .5) * side, localY = (((y + .5) / Size) - .5) * side;
                frame.SampleRgb((float)(centerX + (localX * cos) - (localY * sin)),
                    (float)(centerY + (localX * sin) + (localY * cos)), rgb);
                crop[(y * Size) + x] = (byte)Math.Clamp(Math.Round((.299 * rgb[0]) + (.587 * rgb[1]) + (.114 * rgb[2])), 0, 255);
            }
        // MediaPipe inner upper and lower lip landmarks, from the same observed face as the crop.
        var upper = points[13];
        var lower = points[14];
        return new(range, TrackedMouthCropStatus.Ready, crop)
        {
            Aperture = Inside(upper) && Inside(lower)
                ? double.Hypot(upper.X - lower.X, upper.Y - lower.Y) / width
                : null
        };
    }
}
