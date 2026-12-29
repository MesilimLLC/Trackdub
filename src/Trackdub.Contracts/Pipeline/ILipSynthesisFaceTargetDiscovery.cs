using Trackdub.Domain.LipSynthesis;

namespace Trackdub.Contracts.Pipeline;

/// <summary>
/// Local discovery of face candidates on the exact first 25 fps repair frame.
/// A candidate is a location, not a speaker identity or permission to synthesize.
/// The caller must explicitly choose a candidate before supplying its anchor.
/// </summary>
public interface ILipSynthesisFaceTargetDiscovery
{
    Task<LipSynthesisFaceTargetDiscoveryResult> DiscoverAsync(FaceAnalysisRequest request,
        CancellationToken cancellationToken);
}

public sealed record LipSynthesisFaceTargetCandidate(
    FaceRegion NormalizedRegion, double Confidence, LipSynthesisFaceAnchor? SelectableAnchor);

public sealed record LipSynthesisFaceTargetFrame(
    int Width, int Height, ReadOnlyMemory<byte> Rgba, string FirstFrameSha256,
    IReadOnlyList<LipSynthesisFaceTargetCandidate> Candidates);

public sealed record LipSynthesisFaceTargetDiscoveryResult(
    LipSynthesisFaceTargetFrame? Frame, string? SkipReason);
