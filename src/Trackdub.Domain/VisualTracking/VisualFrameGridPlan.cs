using System.Buffers.Binary;
using System.Collections.Immutable;
using System.Security.Cryptography;

namespace Trackdub.Domain.VisualTracking;

/// <summary>Output frame cell paired with the exact decoded source timestamp, or an explicit gap.</summary>
public sealed record VisualMappedFrame(VisualInterval TargetRange, long? SourcePts);

public sealed record VisualFrameGridPlan(VisualSourceKey Source, Guid ShotId, VisualInterval Range,
    int FrameRate, long MaximumSkewPts, string OriginalPtsSha256, ImmutableArray<VisualMappedFrame> Cells)
{
    private const int MaximumCells = 10000;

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

    public void Validate(VisualSourceKey expectedSource, VisualShot shot)
    {
        ArgumentNullException.ThrowIfNull(expectedSource);
        ArgumentNullException.ThrowIfNull(shot);
        if (Source != expectedSource || ShotId != shot.Id)
        {
            throw new ArgumentException("Resampling plan source or shot does not match.");
        }
        long step = ValidateGrid(Source, shot, Range, FrameRate, MaximumSkewPts);
        if (OriginalPtsSha256 is not { Length: 64 } || !OriginalPtsSha256.All(char.IsAsciiHexDigitLower) ||
            Cells.IsDefault || Cells.Length != (Range.End - Range.Start) / step)
        {
            throw new ArgumentException("Incomplete frame grid or original PTS provenance.");
        }
        long? previous = null;
        for (int index = 0; index < Cells.Length; index++)
        {
            var cell = Cells[index];
            long target = checked(Range.Start + (index * step));
            if (cell.TargetRange != new VisualInterval(target, checked(target + step)))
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
