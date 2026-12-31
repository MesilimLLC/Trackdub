using Trackdub.Domain.VisualTracking;

namespace Trackdub.Contracts.SemanticPrompts;

public sealed record RegionalSourceAudioReceipt(
    int StreamIndex, int NativeSampleRate, int NativeChannels, long NativeStartSample, long NativeEndSample,
    long StartSample48Khz, long EndSample48Khz, double ConversionGain, string Sha256)
{
    public long SampleCount48Khz => EndSample48Khz - StartSample48Khz;
}

/// <summary>Decodes an exact region from the original audio stream onto the SAM-Audio input clock.</summary>
public interface IRegionalSourceAudioDecoder
{
    Task<RegionalSourceAudioReceipt> DecodeRegionAsync(string sourcePath, VisualSourceKey source,
        VisualInterval range, string inputWavePath, CancellationToken cancellationToken);

    Task<string> VerifyRegionWaveAsync(string wavePath, long sampleCount48Khz, CancellationToken cancellationToken);

    /// <summary>Checks an isolated candidate at its native output sample clock, never an inferred alignment.</summary>
    Task<string> VerifyCandidateWaveAsync(string wavePath, int sampleRate, long sampleCount, CancellationToken cancellationToken) =>
        throw new NotSupportedException("This decoder does not verify native candidate clocks.");
}
