using System.Buffers.Binary;
using System.Collections.Immutable;
using System.Security.Cryptography;

namespace Trackdub.Domain.VisualTracking;

public enum VisualFrameGridAnchor
{
    SourceOrigin,
    ShotStart,
    InferenceRange,
}

/// <summary>Output frame cell paired with the exact decoded source timestamp, or an explicit gap.</summary>
public sealed record VisualMappedFrame(
    VisualInterval TargetRange,
    long? SourcePts,
    bool IsPartialEdge = false,
    double? TimestampSeconds = null);

/// <summary>One canonical or inference grid cell. NominalRange is the un-clipped rational cell;
/// TargetRange is the actual in-range portion used for evidence and frame selection.</summary>
public sealed record VisualFrameGridCell(
    VisualInterval TargetRange,
    VisualInterval NominalRange,
    bool IsPartialEdge);

public sealed record VisualFrameGridPlan(VisualSourceKey Source, Guid ShotId, VisualInterval Range,
    int FrameRate, long MaximumSkewPts, string OriginalPtsSha256, ImmutableArray<VisualMappedFrame> Cells,
    VisualFrameGridAnchor Anchor = VisualFrameGridAnchor.SourceOrigin)
{
    private const int MaximumCells = 10000;
    private const double TimestampToleranceSeconds = 1e-9;

    public static VisualFrameGridPlan Build(VisualSourceKey source, VisualShot shot, VisualInterval range,
        int frameRate, long maximumSkewPts, IReadOnlyList<long> originalPts)
    {
        ArgumentNullException.ThrowIfNull(source);
        ArgumentNullException.ThrowIfNull(shot);
        ArgumentNullException.ThrowIfNull(originalPts);
        long step = ValidateGrid(source, shot, range, frameRate, maximumSkewPts);
        long? previous = null;
        using var hash = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        Span<byte> encoded = stackalloc byte[sizeof(long)];
        foreach (long pts in originalPts)
        {
            if ((previous.HasValue && pts <= previous.Value) || pts < source.OriginPts ||
                (Int128)pts - source.OriginPts >= source.DurationPts)
            {
                throw new ArgumentException("Decoded source PTS must be strictly ordered and inside the source.", nameof(originalPts));
            }
            previous = pts;
            BinaryPrimitives.WriteInt64LittleEndian(encoded, pts);
            hash.AppendData(encoded);
        }

        // Never borrow an original image outside this requested source window.
        var eligible = originalPts.Where(p => p >= range.Start && p < range.End).ToArray();
        var result = ImmutableArray.CreateBuilder<VisualMappedFrame>(checked((int)((range.End - range.Start) / step)));
        int upper = 0;
        long? lastSource = null;
        for (long target = range.Start; target < range.End; target = checked(target + step))
        {
            while (upper < eligible.Length && eligible[upper] < target)
            {
                upper++;
            }
            long? Best(long? current, int candidate)
            {
                if (candidate < 0 || candidate >= eligible.Length)
                {
                    return current;
                }
                long value = eligible[candidate];
                if ((lastSource.HasValue && value <= lastSource.Value) ||
                    Int128.Abs((Int128)value - target) > maximumSkewPts)
                {
                    return current;
                }
                // Equal skew chooses the earlier original frame deterministically.
                return current is null || Int128.Abs((Int128)value - target) < Int128.Abs((Int128)current.Value - target)
                    ? value : current;
            }

            long? chosen = Best(Best(null, upper - 1), upper);
            if (chosen.HasValue)
            {
                lastSource = chosen;
            }
            result.Add(new(new(target, checked(target + step)), chosen));
        }
        var plan = new VisualFrameGridPlan(source, shot.Id, range, frameRate, maximumSkewPts,
            Convert.ToHexString(hash.GetHashAndReset()).ToLowerInvariant(), result.MoveToImmutable());
        plan.Validate(source, shot);
        return plan;
    }

    /// <summary>Builds the canonical per-shot evidence grid. The grid phase is anchored at
    /// shot.Range.Start; only the requested range's first/last cells may be partial.</summary>
    public static VisualFrameGridPlan BuildShotLocal(VisualSourceKey source, VisualShot shot, VisualInterval range,
        int frameRate, long maximumSkewPts, IReadOnlyList<long> originalPts)
    {
        ValidateAnchoredRequest(source, shot, range, frameRate, maximumSkewPts);
        var geometry = CalculateShotLocalCells(source, shot, range, frameRate);
        return BuildAnchored(source, shot, range, frameRate, maximumSkewPts, originalPts,
            VisualFrameGridAnchor.ShotStart, geometry, inference: false);
    }

    /// <summary>Builds the rebased inference grid handed to SAM-Audio. Its first timestamp is
    /// exactly zero; its final cell may be short and uses the effective audio duration.</summary>
    public static VisualFrameGridPlan BuildInference(VisualSourceKey source, VisualShot shot,
        VisualInterval effectiveRange, int frameRate, long maximumSkewPts, IReadOnlyList<long> originalPts)
    {
        ValidateAnchoredRequest(source, shot, effectiveRange, frameRate, maximumSkewPts);
        var geometry = CalculateInferenceCells(source, shot, effectiveRange, frameRate);
        return BuildAnchored(source, shot, effectiveRange, frameRate, maximumSkewPts, originalPts,
            VisualFrameGridAnchor.InferenceRange, geometry, inference: true);
    }

    /// <summary>Calculates canonical cells using shot.Range.Start as the phase origin and clipping
    /// only the requested range's edges. This helper is shared by staging and proposal sampling.</summary>
    public static IReadOnlyList<VisualFrameGridCell> CalculateShotLocalCells(VisualSourceKey source,
        VisualShot shot, VisualInterval range, int frameRate)
    {
        long divisor = ValidateGeometry(source, shot, range, frameRate);
        long denominator = source.TimeBaseDenominator;
        long startOffset = range.Start - shot.Range.Start;
        Int128 firstIndex = ((Int128)startOffset * divisor) / denominator;
        // Cell ends are exclusive: skip the preceding cell when its rational end lands on the range start.
        if (FloorToLong((firstIndex + 1) * denominator, divisor) <= startOffset)
        {
            firstIndex++;
        }
        Int128 endIndex = (((Int128)(range.End - shot.Range.Start) * divisor) + denominator - 1) / denominator;
        long count = checked((long)(endIndex - firstIndex));
        if (count <= 0 || count > MaximumCells)
        {
            throw new ArgumentException("Frame grid is empty or exceeds the cell bound.");
        }

        var cells = ImmutableArray.CreateBuilder<VisualFrameGridCell>(checked((int)count));
        for (Int128 index = firstIndex; index < endIndex; index++)
        {
            long nominalStart = checked(shot.Range.Start + FloorToLong(index * denominator, divisor));
            long nominalEnd = checked(shot.Range.Start + FloorToLong((index + 1) * denominator, divisor));
            long targetStart = Math.Max(nominalStart, range.Start);
            long targetEnd = Math.Min(nominalEnd, range.End);
            bool partial = targetStart != nominalStart || targetEnd != nominalEnd;
            cells.Add(new(new(targetStart, targetEnd), new(nominalStart, nominalEnd), partial));
        }
        return cells.MoveToImmutable();
    }

    /// <summary>Splits a shot-local range into an exact requested number of equal rational
    /// cells. Every boundary is derived from source-clock integers, never a rounded fps.</summary>
    public static IReadOnlyList<VisualFrameGridCell> CalculateTargetCountCells(
        VisualSourceKey source, VisualShot shot, VisualInterval range, int frameCount)
    {
        ValidateSourceShotRange(source, shot, range);
        if (frameCount <= 0 || frameCount > MaximumCells)
        {
            throw new ArgumentOutOfRangeException(nameof(frameCount));
        }
        long length = range.End - range.Start;
        if (frameCount > length)
        {
            throw new ArgumentException("Target frame count exceeds the available source-clock ticks.",
                nameof(frameCount));
        }

        var cells = ImmutableArray.CreateBuilder<VisualFrameGridCell>(frameCount);
        for (int index = 0; index < frameCount; index++)
        {
            long start = checked(range.Start + FloorToLong((Int128)index * length, frameCount));
            long end = checked(range.Start + FloorToLong((Int128)(index + 1) * length, frameCount));
            cells.Add(new(new(start, end), new(start, end), false));
        }
        return cells.MoveToImmutable();
    }

    /// <summary>Calculates inference cells from the effective range start. Only the final cell
    /// may be partial, avoiding an extra cell caused by canonical-grid phase.</summary>
    public static IReadOnlyList<VisualFrameGridCell> CalculateInferenceCells(VisualSourceKey source,
        VisualShot shot, VisualInterval effectiveRange, int frameRate)
    {
        long divisor = ValidateGeometry(source, shot, effectiveRange, frameRate);
        long denominator = source.TimeBaseDenominator;
        Int128 count128 = (((Int128)(effectiveRange.End - effectiveRange.Start) * divisor) + denominator - 1) / denominator;
        long count = checked((long)count128);
        if (count <= 0 || count > MaximumCells)
        {
            throw new ArgumentException("Inference frame grid is empty or exceeds the cell bound.");
        }

        var cells = ImmutableArray.CreateBuilder<VisualFrameGridCell>(checked((int)count));
        for (long index = 0; index < count; index++)
        {
            long nominalStart = checked(effectiveRange.Start + FloorToLong((Int128)index * denominator, divisor));
            long nominalEnd = checked(effectiveRange.Start + FloorToLong((Int128)(index + 1) * denominator, divisor));
            long targetEnd = Math.Min(nominalEnd, effectiveRange.End);
            bool partial = targetEnd != nominalEnd;
            cells.Add(new(new(nominalStart, targetEnd), new(nominalStart, nominalEnd), partial));
        }
        return cells.MoveToImmutable();
    }

    public void Validate(VisualSourceKey expectedSource, VisualShot shot)
    {
        ArgumentNullException.ThrowIfNull(expectedSource);
        ArgumentNullException.ThrowIfNull(shot);
        if (Source != expectedSource || ShotId != shot.Id)
        {
            throw new ArgumentException("Resampling plan source or shot does not match.");
        }
        if (OriginalPtsSha256 is not { Length: 64 } || !OriginalPtsSha256.All(char.IsAsciiHexDigitLower) ||
            Cells.IsDefault)
        {
            throw new ArgumentException("Incomplete frame grid or original PTS provenance.");
        }

        if (Anchor == VisualFrameGridAnchor.SourceOrigin)
        {
            ValidateSourceOrigin(shot);
            return;
        }

        bool inference = Anchor == VisualFrameGridAnchor.InferenceRange;
        IReadOnlyList<VisualFrameGridCell> expected = Anchor switch
        {
            VisualFrameGridAnchor.ShotStart => CalculateShotLocalCells(Source, shot, Range, FrameRate),
            VisualFrameGridAnchor.InferenceRange => CalculateInferenceCells(Source, shot, Range, FrameRate),
            _ => throw new ArgumentException("Unknown frame grid anchor."),
        };
        ValidateAnchoredCells(expected, inference);
    }

    private static VisualFrameGridPlan BuildAnchored(VisualSourceKey source, VisualShot shot,
        VisualInterval range, int frameRate, long maximumSkewPts, IReadOnlyList<long> originalPts,
        VisualFrameGridAnchor anchor, IReadOnlyList<VisualFrameGridCell> geometry, bool inference)
    {
        string originalHash = HashAndValidateOriginalPts(source, originalPts);
        var cells = ImmutableArray.CreateBuilder<VisualMappedFrame>(geometry.Count);
        long? lastSource = null;
        for (int index = 0; index < geometry.Count; index++)
        {
            var cell = geometry[index];
            long? selected = SelectSourcePts(originalPts, cell.TargetRange, maximumSkewPts, lastSource);
            if (selected.HasValue)
            {
                lastSource = selected;
            }
            double? timestamp = inference ? index / (double)frameRate : null;
            cells.Add(new(cell.TargetRange, selected, cell.IsPartialEdge, timestamp));
        }

        var plan = new VisualFrameGridPlan(source, shot.Id, range, frameRate, maximumSkewPts,
            originalHash, cells.MoveToImmutable(), anchor);
        plan.Validate(source, shot);
        return plan;
    }

    private static long? SelectSourcePts(IReadOnlyList<long> originalPts, VisualInterval cell,
        long maximumSkewPts, long? lastSource)
    {
        if (cell.End <= cell.Start)
        {
            return null;
        }

        int index = LowerBound(originalPts, cell.Start);
        Int128 midpointTwice = (Int128)cell.Start + cell.End;
        Int128 allowedTwice = (Int128)maximumSkewPts * 2;
        long? best = null;
        Int128 bestDistance = default;
        for (; index < originalPts.Count && originalPts[index] < cell.End; index++)
        {
            long candidate = originalPts[index];
            if (lastSource.HasValue && candidate <= lastSource.Value)
            {
                continue;
            }
            Int128 distance = Int128.Abs(((Int128)candidate * 2) - midpointTwice);
            if (distance > allowedTwice)
            {
                continue;
            }
            if (best is null || distance < bestDistance ||
                (distance == bestDistance && candidate < best.Value))
            {
                best = candidate;
                bestDistance = distance;
            }
        }
        return best;
    }

    private static int LowerBound(IReadOnlyList<long> values, long target)
    {
        int low = 0;
        int high = values.Count;
        while (low < high)
        {
            int middle = low + ((high - low) / 2);
            if (values[middle] < target)
            {
                low = middle + 1;
            }
            else
            {
                high = middle;
            }
        }
        return low;
    }

    /// <summary>Hashes the once-enumerated original frame timeline for proposal evidence.
    /// The same canonical little-endian encoding is used by all grid plans.</summary>
    public static string HashOriginalPts(VisualSourceKey source, IReadOnlyList<long> originalPts)
        => HashAndValidateOriginalPts(source, originalPts);

    /// <summary>Parses inference-grid artifact provenance shared by upfront validation and
    /// runtime separation checks. Requires a non-empty producer, 64-char lowercase hex
    /// source-pts-sha256, non-negative frame-pts, and finite inference-timestamp.</summary>
    public static bool TryParseInferenceProvenance(
        string? producerVersion, out string sourcePtsSha256, out long framePts, out double inferenceTimestamp)
    {
        const string digestPrefix = "source-pts-sha256=";
        const string ptsPrefix = "frame-pts=";
        const string tsPrefix = "inference-timestamp=";
        sourcePtsSha256 = string.Empty;
        framePts = -1;
        inferenceTimestamp = double.NaN;
        if (string.IsNullOrWhiteSpace(producerVersion))
        {
            return false;
        }

        string[] tokens = producerVersion.Split(';');
        if (tokens.Length < 4 || string.IsNullOrWhiteSpace(tokens[0]))
        {
            return false;
        }

        bool hasDigest = false, hasPts = false, hasTs = false;
        for (int i = 1; i < tokens.Length; i++)
        {
            string token = tokens[i];
            if (token.StartsWith(digestPrefix, StringComparison.Ordinal))
            {
                if (hasDigest || token.Length != digestPrefix.Length + 64 ||
                    !token[digestPrefix.Length..].All(char.IsAsciiHexDigitLower))
                {
                    return false;
                }
                sourcePtsSha256 = token[digestPrefix.Length..];
                hasDigest = true;
            }
            else if (token.StartsWith(ptsPrefix, StringComparison.Ordinal))
            {
                if (hasPts || !long.TryParse(token.AsSpan(ptsPrefix.Length), System.Globalization.NumberStyles.None,
                        System.Globalization.CultureInfo.InvariantCulture, out long parsedPts))
                {
                    return false;
                }
                framePts = parsedPts;
                hasPts = true;
            }
            else if (token.StartsWith(tsPrefix, StringComparison.Ordinal))
            {
                if (hasTs || !double.TryParse(token.AsSpan(tsPrefix.Length), System.Globalization.NumberStyles.Float,
                        System.Globalization.CultureInfo.InvariantCulture, out double parsedTs) ||
                    !double.IsFinite(parsedTs))
                {
                    return false;
                }
                inferenceTimestamp = parsedTs;
                hasTs = true;
            }
        }
        return hasDigest && hasPts && hasTs;
    }

    internal static void ValidateOriginalPts(VisualSourceKey source, IReadOnlyList<long> originalPts)
    {
        ArgumentNullException.ThrowIfNull(source);
        ArgumentNullException.ThrowIfNull(originalPts);
        long? previous = null;
        foreach (long pts in originalPts)
        {
            ValidateOriginalPtsPoint(source, pts, previous, nameof(originalPts));
            previous = pts;
        }
    }

    private static string HashAndValidateOriginalPts(VisualSourceKey source, IReadOnlyList<long> originalPts)
    {
        ArgumentNullException.ThrowIfNull(originalPts);
        long? previous = null;
        using var hash = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        Span<byte> encoded = stackalloc byte[sizeof(long)];
        foreach (long pts in originalPts)
        {
            ValidateOriginalPtsPoint(source, pts, previous, nameof(originalPts));
            previous = pts;
            BinaryPrimitives.WriteInt64LittleEndian(encoded, pts);
            hash.AppendData(encoded);
        }
        return Convert.ToHexString(hash.GetHashAndReset()).ToLowerInvariant();
    }

    private static void ValidateOriginalPtsPoint(VisualSourceKey source, long pts, long? previous,
        string paramName)
    {
        if ((previous.HasValue && pts <= previous.Value) || pts < source.OriginPts ||
            (Int128)pts - source.OriginPts >= source.DurationPts)
        {
            throw new ArgumentException("Decoded source PTS must be strictly ordered and inside the source.", paramName);
        }
    }

    private static void ValidateSourceShotRange(VisualSourceKey source, VisualShot shot, VisualInterval range)
    {
        ArgumentNullException.ThrowIfNull(source);
        ArgumentNullException.ThrowIfNull(shot);
        new VisualMap(source, [shot], [], [], []).Validate();
        if (range.End <= range.Start || !shot.Range.Contains(range))
        {
            throw new ArgumentException("Shot-local resampling range is invalid.");
        }
    }

    private static long ValidateGeometry(VisualSourceKey source, VisualShot shot, VisualInterval range,
        int frameRate)
    {
        ValidateSourceShotRange(source, shot, range);
        if (frameRate <= 0)
        {
            throw new ArgumentException("Shot-local resampling frame rate is invalid.");
        }
        long divisor = checked((long)source.TimeBaseNumerator * frameRate);
        if (divisor <= 0 || source.TimeBaseDenominator < divisor)
        {
            throw new NotSupportedException("Source timebase cannot represent the requested frame grid.");
        }
        return divisor;
    }

    private static void ValidateAnchoredRequest(VisualSourceKey source, VisualShot shot, VisualInterval range,
        int frameRate, long maximumSkewPts)
    {
        long divisor = ValidateGeometry(source, shot, range, frameRate);
        if (maximumSkewPts < 0 || (Int128)maximumSkewPts * divisor * 2 > source.TimeBaseDenominator)
        {
            throw new ArgumentException("Resampling skew bound is invalid.");
        }
    }

    private static long FloorToLong(Int128 numerator, long denominator)
        => checked((long)(numerator / denominator));

    private void ValidateSourceOrigin(VisualShot shot)
    {
        long step = ValidateGrid(Source, shot, Range, FrameRate, MaximumSkewPts);
        if (Cells.Length != (Range.End - Range.Start) / step)
        {
            throw new ArgumentException("Incomplete frame grid or original PTS provenance.");
        }
        long? previous = null;
        for (int index = 0; index < Cells.Length; index++)
        {
            var cell = Cells[index];
            long target = checked(Range.Start + (index * step));
            if (cell.TargetRange != new VisualInterval(target, checked(target + step)) ||
                cell.IsPartialEdge || cell.TimestampSeconds is not null)
            {
                throw new ArgumentException("Resampling target grid is shifted or incomplete.");
            }
            if (cell.SourcePts is long sourcePts)
            {
                if (sourcePts < Range.Start || sourcePts >= Range.End ||
                    (previous.HasValue && sourcePts <= previous.Value) ||
                    Int128.Abs((Int128)sourcePts - target) > MaximumSkewPts)
                {
                    throw new ArgumentException("Mapped source frame is reused, out of range or too far from the target.");
                }
                previous = sourcePts;
            }
        }
    }

    private void ValidateAnchoredCells(IReadOnlyList<VisualFrameGridCell> expected, bool inference)
    {
        if (Cells.Length != expected.Count)
        {
            throw new ArgumentException("Incomplete frame grid.");
        }
        long? previous = null;
        for (int index = 0; index < Cells.Length; index++)
        {
            var cell = Cells[index];
            var geometry = expected[index];
            if (cell.TargetRange != geometry.TargetRange || cell.IsPartialEdge != geometry.IsPartialEdge)
            {
                throw new ArgumentException("Shot-local frame grid geometry is shifted or incomplete.");
            }
            if (inference)
            {
                double expectedTimestamp = index / (double)FrameRate;
                if (cell.TimestampSeconds is not double timestamp ||
                    Math.Abs(timestamp - expectedTimestamp) > TimestampToleranceSeconds)
                {
                    throw new ArgumentException("Inference frame timestamps must start at zero and follow the frame rate.");
                }
            }
            else if (cell.TimestampSeconds is not null)
            {
                throw new ArgumentException("Canonical frame grids do not carry inference timestamps.");
            }

            if (cell.SourcePts is long sourcePts)
            {
                Int128 midpointTwice = (Int128)geometry.TargetRange.Start + geometry.TargetRange.End;
                if (sourcePts < geometry.TargetRange.Start || sourcePts >= geometry.TargetRange.End ||
                    (previous.HasValue && sourcePts <= previous.Value) ||
                    Int128.Abs(((Int128)sourcePts * 2) - midpointTwice) > (Int128)MaximumSkewPts * 2)
                {
                    throw new ArgumentException("Mapped source frame is reused, out of range or too far from the cell midpoint.");
                }
                previous = sourcePts;
            }
            else if (inference && index == 0)
            {
                throw new InvalidDataException("The first inference cell requires a real source frame.");
            }
        }

        if (inference)
        {
            double duration = (double)(Range.End - Range.Start) * Source.TimeBaseNumerator /
                Source.TimeBaseDenominator;
            double lastTimestamp = (Cells.Length - 1) / (double)FrameRate;
            double step = 1d / FrameRate;
            if (lastTimestamp >= duration || lastTimestamp + step + TimestampToleranceSeconds < duration)
            {
                throw new ArgumentException("Inference timestamps do not cover the effective audio duration.");
            }
        }
    }

    private static long ValidateGrid(VisualSourceKey source, VisualShot shot, VisualInterval range,
        int frameRate, long maximumSkewPts)
    {
        new VisualMap(source, [shot], [], [], []).Validate();
        if (!shot.Range.Contains(range) || frameRate <= 0)
        {
            throw new ArgumentException("Resampling range or frame rate is invalid.");
        }
        long divisor = (long)source.TimeBaseNumerator * frameRate;
        if (divisor <= 0 || source.TimeBaseDenominator % divisor != 0)
        {
            throw new NotSupportedException("Source timebase cannot represent an exact requested frame grid.");
        }
        long step = source.TimeBaseDenominator / divisor;
        long length = range.End - range.Start;
        if (step <= 0 || ((Int128)range.Start - source.OriginPts) % step != 0 ||
            length % step != 0 || length / step > MaximumCells || maximumSkewPts < 0 || maximumSkewPts > step / 2)
        {
            throw new ArgumentException("Resampling grid, size or skew bound is invalid.");
        }
        return step;
    }
}
