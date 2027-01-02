using Trackdub.Domain.VisualTracking;

namespace Trackdub.Contracts.SemanticPrompts;

public sealed record RegionalSourceAudioReceipt(
    int StreamIndex, int NativeSampleRate, int NativeChannels, long NativeStartSample, long NativeEndSample,
    long StartSample48Khz, long EndSample48Khz, double ConversionGain, string Sha256)
{
    public long SampleCount48Khz => EndSample48Khz - StartSample48Khz;
}

public sealed record RegionalAudioTrimReceipt(
    VisualInterval RequestedRange,
    VisualInterval? EffectiveRange,
    string StartEdge,
    string EndEdge,
    long TrimmedStartPts,
    long TrimmedEndPts,
    long AudioStreamStartPts,
    long AudioStreamEndPts,
    int MaximumTrimPerEdgeMilliseconds,
    RationalValue AudioStartOffsetFromVideoOrigin,
    RegionalSourceAudioFormat AudioFormat,
    string? BlockedReason,
    RegionalSourceAudioReceipt? Audio)
{
    public static RegionalAudioTrimReceipt FromPlan(RegionalAudioTrimPlan plan, RegionalSourceAudioReceipt? audio = null)
    {
        ArgumentNullException.ThrowIfNull(plan);
        return new(
            plan.RequestedRange,
            plan.EffectiveRange,
            plan.StartEdge,
            plan.EndEdge,
            plan.TrimmedStartPts,
            plan.TrimmedEndPts,
            plan.AudioStreamStartPts,
            plan.AudioStreamEndPts,
            plan.MaximumTrimPerEdgeMilliseconds,
            plan.AudioStartOffsetFromVideoOrigin,
            plan.AudioFormat,
            plan.BlockedReason,
            audio);
    }
}

/// <summary>Decodes an exact region from the original audio stream onto the SAM-Audio input clock.</summary>
public interface IRegionalSourceAudioDecoder
{
    Task<RegionalSourceAudioReceipt> DecodeRegionAsync(string sourcePath, VisualSourceKey source,
        VisualInterval range, string inputWavePath, CancellationToken cancellationToken);

    /// <summary>Decodes an exact or inward-contained trimmed region using pre-validated audio stream
    /// offsets and absolute decoded-audio PTS bounds.</summary>
    Task<RegionalSourceAudioReceipt> DecodeRegionAsync(string sourcePath, VisualSourceKey source,
        RegionalSourceAudioFormat audioFormat, RegionalAudioTrimPlan trimPlan, string inputWavePath,
        CancellationToken cancellationToken)
    {
        ArgumentNullException.ThrowIfNull(audioFormat);
        ArgumentNullException.ThrowIfNull(trimPlan);
        if (trimPlan.IsBlocked || trimPlan.EffectiveRange is not { } effective)
        {
            throw new InvalidOperationException(trimPlan.BlockedReason ?? "Audio trim plan is blocked.");
        }
        if (audioFormat != trimPlan.AudioFormat)
        {
            throw new ArgumentException("Audio format does not match the trim plan.", nameof(audioFormat));
        }
        if (audioFormat.StartPts == 0 &&
            audioFormat.TimeBaseNumerator == 1 &&
            audioFormat.TimeBaseDenominator == audioFormat.SampleRate)
        {
            return DecodeRegionAsync(sourcePath, source, effective, inputWavePath, cancellationToken);
        }
        throw new NotSupportedException("This decoder does not support offset-aware regional audio decoding.");
    }

    Task<string> VerifyRegionWaveAsync(string wavePath, long sampleCount48Khz, CancellationToken cancellationToken);

    /// <summary>Checks an isolated candidate at its native output sample clock, never an inferred alignment.</summary>
    Task<string> VerifyCandidateWaveAsync(string wavePath, int sampleRate, long sampleCount, CancellationToken cancellationToken) =>
        throw new NotSupportedException("This decoder does not verify native candidate clocks.");
}
