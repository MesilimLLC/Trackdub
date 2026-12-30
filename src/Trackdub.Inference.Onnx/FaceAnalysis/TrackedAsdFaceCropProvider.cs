using System.Collections.Immutable;
using Trackdub.Contracts.VisualTracking;
using Trackdub.Domain.LipSynthesis;
using Trackdub.Domain.VisualTracking;

namespace Trackdub.Inference.Onnx.FaceAnalysis;

/// <summary>Full-face geometry recipe adapted from the 3D-Speaker TalkNet developer path.
/// The expanded crop's central 112/224 area is sampled directly, with neutral border pixels.
/// No landmark-driven mouth selection, new face detection, or image reuse is performed.</summary>
public sealed class TrackedAsdFaceCropProvider : ITrackedAsdFaceCropProvider
{
    public const string Recipe = "asd-face-gray-u8-112-25fps-central-v1";
    private const int Size = 112;
    private const int MaxFrames = 2500;
    private const int MaxTrackCells = 5000;
    private const byte Neutral = 110;

    public async Task<TrackedAsdFaceCropBatch> ExtractAsync(VisualMap map, Guid trackId,
        VisualFrameGridPlan plan, IAsyncEnumerable<SourceRgbaFrame> frames,
        CancellationToken cancellationToken) =>
        (await ExtractManyAsync(map, [trackId], plan, frames, cancellationToken).ConfigureAwait(false))[0];

    public async Task<ImmutableArray<TrackedAsdFaceCropBatch>> ExtractManyAsync(VisualMap map,
        IReadOnlyList<Guid> trackIds, VisualFrameGridPlan plan, IAsyncEnumerable<SourceRgbaFrame> frames,
        CancellationToken cancellationToken)
    {
        ArgumentNullException.ThrowIfNull(map);
        ArgumentNullException.ThrowIfNull(trackIds);
        ArgumentNullException.ThrowIfNull(plan);
        ArgumentNullException.ThrowIfNull(frames);
        map.Validate();
        if (trackIds.Count is < 1 or > 16 || trackIds.Distinct().Count() != trackIds.Count)
        {
            throw new ArgumentException("Expected a bounded set of distinct selected tracks.", nameof(trackIds));
        }
        var byId = map.Tracks.ToDictionary(t => t.Id);
        var selected = trackIds.Select(id => byId.TryGetValue(id, out var t) ? t :
            throw new ArgumentException("Unknown visual track.", nameof(trackIds))).ToArray();
        var shot = map.Shots.Single(s => s.Id == selected[0].ShotId);
        if (selected.Any(t => t.ShotId != shot.Id))
        {
            throw new ArgumentException("Selected tracks must be from the same shot.");
        }
        plan.Validate(map.Source, shot);
        var source = map.Source;
        if (plan.FrameRate != 25 || plan.Cells.Length > MaxFrames ||
            source.Rotation != 0 ||
            source.SarNumerator != source.SarDenominator)
        {
            throw new NotSupportedException("Active-speaker face conditioning requires unrotated, square-pixel, bounded 25 fps source-grid frames.");
        }
        if ((long)plan.Cells.Length * selected.Length > MaxTrackCells)
        {
            throw new NotSupportedException(
                $"The frame count multiplied by the selected track count must not exceed {MaxTrackCells}.");
        }
        var observations = selected.Select(t => t.Observations.ToDictionary(o => o.Pts)).ToArray();
        var all = map.Tracks.Where(t => t.ShotId == shot.Id)
            .SelectMany(t => t.Observations.Select(o => (t.Id, Observation: o))).ToLookup(x => x.Observation.Pts);
        var results = selected.Select(_ => ImmutableArray.CreateBuilder<TrackedAsdFaceCrop>(plan.Cells.Length)).ToArray();
        await foreach (var (cell, frame) in MappedSourceFrameReader.ReadAsync(plan.Cells, frames, cancellationToken)
            .ConfigureAwait(false))
        {
            if (frame is null)
            {
                foreach (var result in results)
                {
                    result.Add(new(cell.TargetRange, null, TrackedAsdFaceCropStatus.MissingSourceFrame, null));
                }
                continue;
            }
            if (frame.Width != source.Width || frame.Height != source.Height || frame.Pixels is null ||
                (long)frame.Width * frame.Height > 16_777_216)
            {
                throw new InvalidDataException("Invalid decoded active-speaker face geometry.");
            }
            var pixels = new TurnFrame(frame.Pixels, frame.Width, frame.Height);
            if (!pixels.HasValidPixels)
            {
                throw new InvalidDataException("Invalid decoded active-speaker face pixels.");
            }
            for (int i = 0; i < selected.Length; i++)
            {
                cancellationToken.ThrowIfCancellationRequested();
                if (!observations[i].TryGetValue(frame.Pts, out var o) || o.Confidence < .5)
                {
                    results[i].Add(new(cell.TargetRange, frame.Pts, TrackedAsdFaceCropStatus.MissingObservation, null));
                    continue;
                }
                Guid id = selected[i].Id;
                results[i].Add(Crop(pixels, cell.TargetRange, frame.Pts, ToRegion(o, frame.Width, frame.Height),
                    all[frame.Pts].Where(x => x.Id != id)
                        .Select(x => ToRegion(x.Observation, frame.Width, frame.Height)).ToArray()));
            }
        }
        return selected.Select((track, index) => new TrackedAsdFaceCropBatch(source, track.Id,
            track.ProviderVersion, Recipe, plan, results[index].MoveToImmutable())).ToImmutableArray();
    }

    private static FaceRegion ToRegion(VisualObservation o, int w, int h) =>
        new(o.X * w, o.Y * h, o.Width * w, o.Height * h);

    internal static TrackedAsdFaceCrop Crop(TurnFrame frame, VisualInterval range, long sourcePts,
        FaceRegion face, IReadOnlyList<FaceRegion> others)
    {
        TrackedAsdFaceCrop Gap(TrackedAsdFaceCropStatus status) => new(range, sourcePts, status, null);
        double bs = Math.Max(face.Width, face.Height) / 2;
        double cx = face.X + (face.Width / 2), cy = face.Y + (face.Height / 2);
        if (!double.IsFinite(bs) || bs < 8 || !double.IsFinite(cx) || !double.IsFinite(cy))
        {
            return Gap(TrackedAsdFaceCropStatus.UnsafeBounds);
        }
        // Original 224x224 framing, then its central 112x112. Round outer bounds once.
        double left = Math.Floor(cx - (1.4 * bs)), right = Math.Ceiling(cx + (1.4 * bs));
        double top = Math.Floor(cy - bs), bottom = Math.Ceiling(cy + (1.8 * bs));
        double width = (right - left) / 2, height = (bottom - top) / 2;
        double x0 = left + (width / 2), y0 = top + (height / 2);
        double x1 = x0 + width, y1 = y0 + height;
        double validWidth = Math.Max(0, Math.Min(x1, frame.Width) - Math.Max(x0, 0));
        double validHeight = Math.Max(0, Math.Min(y1, frame.Height) - Math.Max(y0, 0));
        // Don't promote a mostly out-of-frame crop or a tiny face as usable.
        double area = width * height;
        if (!double.IsFinite(area) || width < 16 || height < 16 || validWidth * validHeight < .75 * area)
        {
            return Gap(TrackedAsdFaceCropStatus.UnsafeBounds);
        }
        if (others.Any(o => o.X < x1 && o.X + o.Width > x0 && o.Y < y1 && o.Y + o.Height > y0))
        {
            return Gap(TrackedAsdFaceCropStatus.CompetingFace);
        }

        byte[] crop = new byte[Size * Size];
        Span<float> rgb = stackalloc float[3];
        for (int y = 0; y < Size; y++)
            for (int x = 0; x < Size; x++)
            {
                double sx = x0 + ((x + .5) * width / Size) - .5;
                double sy = y0 + ((y + .5) * height / Size) - .5;
                if (sx < 0 || sy < 0 || sx > frame.Width - 1 || sy > frame.Height - 1)
                {
                    crop[(y * Size) + x] = Neutral;
                    continue;
                }
                frame.SampleRgb((float)sx, (float)sy, rgb);
                crop[(y * Size) + x] = (byte)Math.Clamp(Math.Round((.299 * rgb[0]) + (.587 * rgb[1]) + (.114 * rgb[2])), 0, 255);
            }
        return new(range, sourcePts, TrackedAsdFaceCropStatus.Ready, crop);
    }
}
