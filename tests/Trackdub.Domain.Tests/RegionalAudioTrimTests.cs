using Trackdub.Domain.VisualTracking;

namespace Trackdub.Domain.Tests;

public sealed class RegionalAudioTrimTests
{
    private readonly VisualSourceKey source1k = new(Guid.NewGuid(), Guid.NewGuid(), new string('a', 64),
        0, 1, 1000, 0, 10_000, 1920, 1080, 0, 1, 1, "test");

    [Fact]
    public void ExactModeAcceptsAligned48KhzRangeAndZeroOffset()
    {
        var audio = new RegionalSourceAudioFormat(1, 48000, 2, 0, 1, 48000, 480_000);

        var plan = RegionalAudioTrim.Plan(source1k, new(250, 750), audio, RegionalAudioTrimMode.Exact);

        Assert.False(plan.IsBlocked);
        Assert.True(plan.IsExact);
        Assert.Equal(new VisualInterval(250, 750), plan.EffectiveRange);
        Assert.Equal(RegionalAudioTrim.EdgeExact, plan.StartEdge);
        Assert.Equal(RegionalAudioTrim.EdgeExact, plan.EndEdge);
        Assert.Equal(12_000, plan.NativeStartSample);
        Assert.Equal(36_000, plan.NativeEndSample);
        Assert.Equal(12_000, plan.AudioStreamStartPts);
        Assert.Equal(36_000, plan.AudioStreamEndPts);
        Assert.Equal(12_000, plan.StartSample48Khz);
        Assert.Equal(36_000, plan.EndSample48Khz);
        Assert.Equal(new RationalValue(0, 1), plan.AudioStartOffsetFromVideoOrigin);
    }

    [Fact]
    public void InwardContainedTrims44100KhzToExactCommonTicksWithoutOutwardRounding()
    {
        // At 1/1000 video timebase and 44100 Hz audio, exact integer samples occur every 10 ms.
        var audio = new RegionalSourceAudioFormat(1, 44100, 2, 0, 1, 44100, 441_000);

        var exact = RegionalAudioTrim.Plan(source1k, new(103, 507), audio, RegionalAudioTrimMode.Exact);
        Assert.True(exact.IsBlocked);
        Assert.Null(exact.EffectiveRange);

        var inward = RegionalAudioTrim.Plan(source1k, new(103, 507), audio, RegionalAudioTrimMode.InwardContained, 20);
        Assert.False(inward.IsBlocked);
        Assert.Equal(new VisualInterval(110, 500), inward.EffectiveRange);
        Assert.Equal(RegionalAudioTrim.EdgeInwardContained, inward.StartEdge);
        Assert.Equal(RegionalAudioTrim.EdgeInwardContained, inward.EndEdge);
        Assert.Equal(7, inward.TrimmedStartPts);
        Assert.Equal(7, inward.TrimmedEndPts);
        Assert.Equal(4851, inward.NativeStartSample);
        Assert.Equal(22050, inward.NativeEndSample);
        Assert.Equal(5280, inward.StartSample48Khz);
        Assert.Equal(24000, inward.EndSample48Khz);
        Assert.Equal((Int128)inward.SampleCount48Khz * 44100,
            (Int128)(inward.NativeEndSample - inward.NativeStartSample) * 48000);
    }

    [Fact]
    public void DelayedAndNegativeAudioStartOffsetsProduceDistinctDecodedPtsAndExactOffsets()
    {
        // Container timebase 1/1000, 48 kHz audio:
        // Delayed +100 ms => start_pts=100, offset=+1/10 s, decoded start=4800.
        var delayed = new RegionalSourceAudioFormat(1, 48000, 1, 100, 1, 1000, 10_000);
        var delayedPlan = RegionalAudioTrim.Plan(source1k, new(200, 400), delayed, RegionalAudioTrimMode.Exact);
        Assert.False(delayedPlan.IsBlocked);
        Assert.Equal(new RationalValue(1, 10), delayedPlan.AudioStartOffsetFromVideoOrigin);
        Assert.Equal(4800, delayedPlan.NativeStartSample);
        Assert.Equal(14400, delayedPlan.NativeEndSample);
        Assert.Equal(9600, delayedPlan.AudioStreamStartPts);
        Assert.Equal(19200, delayedPlan.AudioStreamEndPts);
        Assert.Equal(9600, delayedPlan.SampleCount48Khz);

        // Negative -40 ms => start_pts=-40, offset=-1/25 s, decoded start=-1920.
        var negative = new RegionalSourceAudioFormat(1, 48000, 1, -40, 1, 1000, 10_000);
        var negativePlan = RegionalAudioTrim.Plan(source1k, new(60, 260), negative, RegionalAudioTrimMode.Exact);
        Assert.False(negativePlan.IsBlocked);
        Assert.Equal(new RationalValue(-1, 25), negativePlan.AudioStartOffsetFromVideoOrigin);
        Assert.Equal(4800, negativePlan.NativeStartSample);
        Assert.Equal(14400, negativePlan.NativeEndSample);
        Assert.Equal(2880, negativePlan.AudioStreamStartPts);
        Assert.Equal(12480, negativePlan.AudioStreamEndPts);
        Assert.Equal(9600, negativePlan.SampleCount48Khz);
    }

    [Fact]
    public void FractionalContainerToDecoderStartBlocksWithoutRounding()
    {
        // start_pts=1 at 1/90000 timebase with 48000 Hz => 48000/90000 = 8/15 sample (non-integer).
        var fractional = new RegionalSourceAudioFormat(1, 48000, 1, 1, 1, 90000, null);

        var plan = RegionalAudioTrim.Plan(source1k, new(100, 500), fractional, RegionalAudioTrimMode.InwardContained, 20);

        Assert.True(plan.IsBlocked);
        Assert.Null(plan.EffectiveRange);
        Assert.Equal(0, plan.TrimmedStartPts);
        Assert.Equal(0, plan.TrimmedEndPts);
        Assert.Contains("exact decoded audio sample", plan.BlockedReason, StringComparison.OrdinalIgnoreCase);
    }

    [Fact]
    public void Coarse1001Over30000TimebaseWith20MsCapHasZeroSearchWindowAndBlocksNonExactCuts()
    {
        // 1 tick = 33.366... ms > 20 ms cap => maxDelta = 0. No LCM jump or cap rounding-up.
        var ntsc = source1k with { TimeBaseNumerator = 1001, TimeBaseDenominator = 30000, DurationPts = 300 };
        var audio = new RegionalSourceAudioFormat(1, 48000, 2, 0, 1, 48000, null);

        // At 1001/30000 * 48000 = 1601.6 samples/tick: tick 0 and tick 5 are exact, tick 1 is not.
        var blocked = RegionalAudioTrim.Plan(ntsc, new(1, 10), audio, RegionalAudioTrimMode.InwardContained, 20);
        Assert.True(blocked.IsBlocked);
        Assert.Null(blocked.EffectiveRange);
        Assert.Equal(RegionalAudioTrim.EdgeBlocked, blocked.StartEdge);
        Assert.Equal(RegionalAudioTrim.EdgeExact, blocked.EndEdge);

        var exact = RegionalAudioTrim.Plan(ntsc, new(0, 5), audio, RegionalAudioTrimMode.InwardContained, 20);
        Assert.False(exact.IsBlocked);
        Assert.True(exact.IsExact);
        Assert.Equal(8008, exact.SampleCount48Khz);
    }

    [Fact]
    public void ExactRationalCapBoundaryRejectsNextTickBeyondCap()
    {
        // 1/1000 timebase, 44100 Hz audio => exact ticks every 10 ms.
        // Requested [103, 500): start needs 7 ms trim. Cap 6 ms blocks; cap 7 ms succeeds.
        var audio = new RegionalSourceAudioFormat(1, 44100, 2, 0, 1, 44100, null);

        var cap6 = RegionalAudioTrim.Plan(source1k, new(103, 500), audio, RegionalAudioTrimMode.InwardContained, 6);
        Assert.True(cap6.IsBlocked);
        Assert.Null(cap6.EffectiveRange);

        var cap7 = RegionalAudioTrim.Plan(source1k, new(103, 500), audio, RegionalAudioTrimMode.InwardContained, 7);
        Assert.False(cap7.IsBlocked);
        Assert.Equal(new VisualInterval(110, 500), cap7.EffectiveRange);
        Assert.Equal(7, cap7.TrimmedStartPts);
        Assert.Equal(0, cap7.TrimmedEndPts);
    }

    [Fact]
    public void ZeroCapPermitsOnlyAlreadyExactEdgesAndNonPositiveTrimBlocks()
    {
        var audio = new RegionalSourceAudioFormat(1, 44100, 2, 0, 1, 44100, null);

        var zeroCapBlocked = RegionalAudioTrim.Plan(source1k, new(101, 500), audio, RegionalAudioTrimMode.InwardContained, 0);
        Assert.True(zeroCapBlocked.IsBlocked);

        var collapsed = RegionalAudioTrim.Plan(source1k, new(102, 108), audio, RegionalAudioTrimMode.InwardContained, 20);
        Assert.True(collapsed.IsBlocked);
        Assert.Null(collapsed.EffectiveRange);
    }

    [Fact]
    public void ExclusiveSourceEndAndAudioDurationBoundsAreEnforced()
    {
        var audio = new RegionalSourceAudioFormat(1, 48000, 1, 0, 1, 48000, 24_000); // 500 ms

        var beyondAudio = RegionalAudioTrim.Plan(source1k, new(0, 600), audio, RegionalAudioTrimMode.Exact);
        Assert.True(beyondAudio.IsBlocked);

        var atSourceEnd = RegionalAudioTrim.Plan(source1k, new(0, 10_000),
            audio with { DurationPts = 480_000 }, RegionalAudioTrimMode.Exact);
        Assert.False(atSourceEnd.IsBlocked);

        var pastSourceEnd = RegionalAudioTrim.Plan(source1k, new(0, 10_001),
            audio with { DurationPts = null }, RegionalAudioTrimMode.Exact);
        Assert.True(pastSourceEnd.IsBlocked);
    }
}
