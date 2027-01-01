namespace Trackdub.Domain.VisualTracking;

public enum RegionalAudioTrimMode
{
    Exact,
    InwardContained,
}

/// <summary>Exact reduced rational number using 64-bit integers so JSON receipts do not depend
/// on runtime Int128 serialization support.</summary>
public sealed record RationalValue(long Numerator, long Denominator)
{
    public static bool TryCreate(Int128 numerator, Int128 denominator, out RationalValue? value)
    {
        value = null;
        if (denominator == 0)
        {
            return false;
        }
        if (denominator < 0)
        {
            numerator = -numerator;
            denominator = -denominator;
        }
        if (numerator == 0)
        {
            value = new(0, 1);
            return true;
        }

        Int128 divisor = Gcd(Int128.Abs(numerator), denominator);
        Int128 reducedNum = numerator / divisor;
        Int128 reducedDen = denominator / divisor;
        if (reducedNum < long.MinValue || reducedNum > long.MaxValue ||
            reducedDen <= 0 || reducedDen > long.MaxValue)
        {
            return false;
        }

        value = new((long)reducedNum, (long)reducedDen);
        return true;
    }

    private static Int128 Gcd(Int128 a, Int128 b)
    {
        while (b != 0)
        {
            Int128 remainder = a % b;
            a = b;
            b = remainder;
        }
        return a;
    }
}

public sealed record RegionalSourceAudioFormat(
    int StreamIndex,
    int SampleRate,
    int Channels,
    long StartPts,
    int TimeBaseNumerator,
    int TimeBaseDenominator,
    long? DurationPts)
{
    public void Validate()
    {
        if (StreamIndex < 0)
        {
            throw new ArgumentOutOfRangeException(nameof(StreamIndex));
        }
        if (SampleRate is < 8000 or > 192000)
        {
            throw new ArgumentOutOfRangeException(nameof(SampleRate));
        }
        if (Channels is < 1 or > 64)
        {
            throw new ArgumentOutOfRangeException(nameof(Channels));
        }
        if (TimeBaseNumerator <= 0)
        {
            throw new ArgumentOutOfRangeException(nameof(TimeBaseNumerator));
        }
        if (TimeBaseDenominator <= 0)
        {
            throw new ArgumentOutOfRangeException(nameof(TimeBaseDenominator));
        }
        if (DurationPts is <= 0)
        {
            throw new ArgumentOutOfRangeException(nameof(DurationPts));
        }
    }
}

public sealed record RegionalAudioTrimPlan(
    VisualInterval RequestedRange,
    VisualInterval? EffectiveRange,
    string StartEdge,
    string EndEdge,
    long TrimmedStartPts,
    long TrimmedEndPts,
    long NativeStartSample,
    long NativeEndSample,
    long AudioStreamStartPts,
    long AudioStreamEndPts,
    long StartSample48Khz,
    long EndSample48Khz,
    int MaximumTrimPerEdgeMilliseconds,
    RationalValue AudioStartOffsetFromVideoOrigin,
    RegionalSourceAudioFormat AudioFormat,
    string? BlockedReason)
{
    public bool IsBlocked => BlockedReason is not null || EffectiveRange is null;
    public long SampleCount48Khz => EndSample48Khz - StartSample48Khz;
    public bool IsExact => !IsBlocked && TrimmedStartPts == 0 && TrimmedEndPts == 0;
}

/// <summary>Pure exact/inward-contained audio-trim planner over integer source clocks.
/// Uses checked Int128 arithmetic only; never rounds outward, rounds caps up to a PTS tick,
/// uses LCM jumps, or ignores audio stream start offsets.</summary>
public static class RegionalAudioTrim
{
    public const int TargetSampleRate = 48000;
    public const int MaxTrimMillisecondsLimit = 100;
    private const long MaxSearchDelta = 1_000_000;

    public const string EdgeExact = "Exact";
    public const string EdgeInwardContained = "InwardContained";
    public const string EdgeBlocked = "Blocked";

    public static RegionalAudioTrimPlan Plan(
        VisualSourceKey source,
        VisualInterval requestedRange,
        RegionalSourceAudioFormat audioFormat,
        RegionalAudioTrimMode mode,
        int maximumTrimPerEdgeMilliseconds = 20)
    {
        ArgumentNullException.ThrowIfNull(source);
        ArgumentNullException.ThrowIfNull(audioFormat);
        source.Validate();
        audioFormat.Validate();
        if (!Enum.IsDefined(mode))
        {
            throw new ArgumentOutOfRangeException(nameof(mode));
        }
        if (maximumTrimPerEdgeMilliseconds is < 0 or > MaxTrimMillisecondsLimit)
        {
            throw new ArgumentOutOfRangeException(nameof(maximumTrimPerEdgeMilliseconds),
                $"Maximum audio trim per edge must be between 0 and {MaxTrimMillisecondsLimit} ms.");
        }

        Int128 videoNum = source.TimeBaseNumerator;
        Int128 videoDen = source.TimeBaseDenominator;
        Int128 audioNum = audioFormat.TimeBaseNumerator;
        Int128 audioDen = audioFormat.TimeBaseDenominator;

        Int128 offsetNum = ((Int128)audioFormat.StartPts * audioNum * videoDen) -
            ((Int128)source.OriginPts * videoNum * audioDen);
        Int128 offsetDen = audioDen * videoDen;
        if (!RationalValue.TryCreate(offsetNum, offsetDen, out RationalValue? audioOffset) || audioOffset is null)
        {
            return Blocked(requestedRange, maximumTrimPerEdgeMilliseconds, new(0, 1), audioFormat,
                "Audio stream start offset cannot be represented as a 64-bit rational.");
        }

        var sourceBounds = new VisualInterval(source.OriginPts, checked(source.OriginPts + source.DurationPts));
        if (requestedRange.End <= requestedRange.Start || !sourceBounds.Contains(requestedRange))
        {
            return Blocked(requestedRange, maximumTrimPerEdgeMilliseconds, audioOffset, audioFormat,
                "Requested audio range is empty or outside the verified video source.");
        }

        Int128 audioStartDecodedNum = (Int128)audioFormat.StartPts * audioFormat.SampleRate * audioNum;
        if (audioStartDecodedNum % audioDen != 0)
        {
            return Blocked(requestedRange, maximumTrimPerEdgeMilliseconds, audioOffset, audioFormat,
                "Container audio start PTS does not convert to an exact decoded audio sample.");
        }
        Int128 audioStartDecoded = audioStartDecodedNum / audioDen;
        if (audioStartDecoded < long.MinValue || audioStartDecoded > long.MaxValue)
        {
            return Blocked(requestedRange, maximumTrimPerEdgeMilliseconds, audioOffset, audioFormat,
                "Decoded audio start PTS overflows 64-bit integer range.");
        }

        long? audioDurationSamples = null;
        if (audioFormat.DurationPts is long durationPts)
        {
            Int128 durNum = (Int128)durationPts * audioFormat.SampleRate * audioNum;
            if (durNum % audioDen != 0)
            {
                return Blocked(requestedRange, maximumTrimPerEdgeMilliseconds, audioOffset, audioFormat,
                    "Container audio duration does not convert to an exact decoded sample count.");
            }
            Int128 durSamples = durNum / audioDen;
            if (durSamples <= 0 || durSamples > long.MaxValue)
            {
                return Blocked(requestedRange, maximumTrimPerEdgeMilliseconds, audioOffset, audioFormat,
                    "Audio stream duration overflows 64-bit sample bounds.");
            }
            audioDurationSamples = (long)durSamples;
        }

        Int128 maxDelta128 = ((Int128)maximumTrimPerEdgeMilliseconds * videoDen) / (1000 * videoNum);
        if (maxDelta128 > MaxSearchDelta)
        {
            throw new NotSupportedException(
                "Video timebase requires an unsupported search window for the configured audio trim cap.");
        }
        long maxDelta = mode == RegionalAudioTrimMode.Exact ? 0 : (long)maxDelta128;

        bool foundStart = TryFindExactEdge(source, audioFormat, audioStartDecoded, requestedRange.Start,
            requestedRange.End, direction: +1, maxDelta, maximumTrimPerEdgeMilliseconds, out EdgeSample startSample);
        bool foundEnd = TryFindExactEdge(source, audioFormat, audioStartDecoded, requestedRange.End,
            requestedRange.Start, direction: -1, maxDelta, maximumTrimPerEdgeMilliseconds, out EdgeSample endSample);

        if (!foundStart || !foundEnd)
        {
            string startStatus = foundStart
                ? (startSample.Pts == requestedRange.Start ? EdgeExact : EdgeInwardContained)
                : EdgeBlocked;
            string endStatus = foundEnd
                ? (endSample.Pts == requestedRange.End ? EdgeExact : EdgeInwardContained)
                : EdgeBlocked;
            string reason = mode == RegionalAudioTrimMode.Exact
                ? "Requested range does not align to exact native and 48 kHz audio sample boundaries."
                : "No exact inward-contained audio boundary exists within the configured per-edge trim cap.";
            return new(requestedRange, null, startStatus, endStatus, 0, 0, 0, 0, 0, 0, 0, 0,
                maximumTrimPerEdgeMilliseconds, audioOffset, audioFormat, reason);
        }

        if (startSample.Pts >= endSample.Pts)
        {
            return Blocked(requestedRange, maximumTrimPerEdgeMilliseconds, audioOffset, audioFormat,
                "Inward audio trimming collapsed the requested range to a non-positive duration.");
        }

        long trimStart = checked(startSample.Pts - requestedRange.Start);
        long trimEnd = checked(requestedRange.End - endSample.Pts);
        if (!WithinRationalCap(trimStart, videoNum, videoDen, maximumTrimPerEdgeMilliseconds) ||
            !WithinRationalCap(trimEnd, videoNum, videoDen, maximumTrimPerEdgeMilliseconds))
        {
            return new(requestedRange, new(startSample.Pts, endSample.Pts),
                WithinRationalCap(trimStart, videoNum, videoDen, maximumTrimPerEdgeMilliseconds)
                    ? (trimStart == 0 ? EdgeExact : EdgeInwardContained)
                    : EdgeBlocked,
                WithinRationalCap(trimEnd, videoNum, videoDen, maximumTrimPerEdgeMilliseconds)
                    ? (trimEnd == 0 ? EdgeExact : EdgeInwardContained)
                    : EdgeBlocked,
                trimStart, trimEnd,
                startSample.NativeSample, endSample.NativeSample,
                startSample.DecodedPts, endSample.DecodedPts,
                startSample.Sample48Khz, endSample.Sample48Khz,
                maximumTrimPerEdgeMilliseconds, audioOffset, audioFormat,
                "Required inward audio trim exceeds the configured per-edge cap.");
        }

        if (audioDurationSamples.HasValue && endSample.NativeSample > audioDurationSamples.Value)
        {
            return Blocked(requestedRange, maximumTrimPerEdgeMilliseconds, audioOffset, audioFormat,
                "Effective audio range extends past the verified audio stream duration.");
        }

        long nativeCount = checked(endSample.NativeSample - startSample.NativeSample);
        long count48 = checked(endSample.Sample48Khz - startSample.Sample48Khz);
        if (nativeCount <= 0 || count48 <= 0 ||
            (Int128)count48 * audioFormat.SampleRate != (Int128)nativeCount * TargetSampleRate)
        {
            return Blocked(requestedRange, maximumTrimPerEdgeMilliseconds, audioOffset, audioFormat,
                "Native and 48 kHz sample counts disagree on the effective range.");
        }

        return new(
            requestedRange,
            new(startSample.Pts, endSample.Pts),
            trimStart == 0 ? EdgeExact : EdgeInwardContained,
            trimEnd == 0 ? EdgeExact : EdgeInwardContained,
            trimStart,
            trimEnd,
            startSample.NativeSample,
            endSample.NativeSample,
            startSample.DecodedPts,
            endSample.DecodedPts,
            startSample.Sample48Khz,
            endSample.Sample48Khz,
            maximumTrimPerEdgeMilliseconds,
            audioOffset,
            audioFormat,
            BlockedReason: null);
    }

    private static bool TryFindExactEdge(
        VisualSourceKey source,
        RegionalSourceAudioFormat audioFormat,
        Int128 audioStartDecoded,
        long anchorPts,
        long oppositeLimitPts,
        int direction,
        long maxDelta,
        int maxMs,
        out EdgeSample sample)
    {
        sample = default;
        Int128 videoNum = source.TimeBaseNumerator;
        Int128 videoDen = source.TimeBaseDenominator;
        long sourceStart = source.OriginPts;
        long sourceEnd = checked(source.OriginPts + source.DurationPts);

        for (long delta = 0; delta <= maxDelta; delta++)
        {
            if (!WithinRationalCap(delta, videoNum, videoDen, maxMs))
            {
                break;
            }
            long candidate = direction > 0 ? checked(anchorPts + delta) : checked(anchorPts - delta);
            if (direction > 0 ? candidate >= oppositeLimitPts : candidate <= oppositeLimitPts)
            {
                break;
            }
            if (candidate < sourceStart || candidate > sourceEnd)
            {
                break;
            }
            if (TryEvaluateExactPoint(source, audioFormat, audioStartDecoded, candidate, out sample))
            {
                return true;
            }
        }
        return false;
    }

    private static bool TryEvaluateExactPoint(
        VisualSourceKey source,
        RegionalSourceAudioFormat audioFormat,
        Int128 audioStartDecoded,
        long pts,
        out EdgeSample sample)
    {
        sample = default;
        Int128 videoNum = source.TimeBaseNumerator;
        Int128 videoDen = source.TimeBaseDenominator;
        Int128 audioNum = audioFormat.TimeBaseNumerator;
        Int128 audioDen = audioFormat.TimeBaseDenominator;

        Int128 sample48Num = (Int128)(pts - source.OriginPts) * videoNum * TargetSampleRate;
        if (sample48Num < 0 || sample48Num % videoDen != 0)
        {
            return false;
        }
        Int128 sample48 = sample48Num / videoDen;
        if (sample48 < 0 || sample48 > long.MaxValue)
        {
            return false;
        }

        Int128 nativeNum = (((Int128)pts * videoNum * audioDen) -
            ((Int128)audioFormat.StartPts * audioNum * videoDen)) * audioFormat.SampleRate;
        Int128 nativeDen = videoDen * audioDen;
        if (nativeNum < 0 || nativeNum % nativeDen != 0)
        {
            return false;
        }
        Int128 nativeSample = nativeNum / nativeDen;
        if (nativeSample < 0 || nativeSample > long.MaxValue)
        {
            return false;
        }

        Int128 decodedPts = audioStartDecoded + nativeSample;
        if (decodedPts < long.MinValue || decodedPts > long.MaxValue)
        {
            return false;
        }

        sample = new(pts, (long)nativeSample, (long)decodedPts, (long)sample48);
        return true;
    }

    private static bool WithinRationalCap(long trimPts, Int128 videoNum, Int128 videoDen, int maxMs)
        => trimPts >= 0 && ((Int128)trimPts * videoNum * 1000) <= ((Int128)maxMs * videoDen);

    private static RegionalAudioTrimPlan Blocked(
        VisualInterval requestedRange,
        int maxMs,
        RationalValue audioOffset,
        RegionalSourceAudioFormat audioFormat,
        string reason) =>
        new(requestedRange, null, EdgeBlocked, EdgeBlocked, 0, 0, 0, 0, 0, 0, 0, 0,
            maxMs, audioOffset, audioFormat, reason);

    private readonly record struct EdgeSample(long Pts, long NativeSample, long DecodedPts, long Sample48Khz);
}
