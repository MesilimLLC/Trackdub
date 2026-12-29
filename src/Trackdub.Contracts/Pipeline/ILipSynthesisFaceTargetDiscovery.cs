using Trackdub.Domain.LipSynthesis;
using Trackdub.Domain.Media;
using Trackdub.Domain.Speakers;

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

/// <summary>Explicitly approved anchor bound to a precise diarization turn.</summary>
public sealed record LipSynthesisApprovedTurn(Guid TurnId, Guid SpeakerId, double StartSeconds,
    double EndSeconds, LipSynthesisFaceAnchor Anchor);

/// <summary>Run-scoped user selection. Nothing here is a speaker identity prediction;
/// the same media revision and exact turn bounds must still be current at execution.</summary>
public sealed record LipSynthesisFaceSelection(Guid MediaAssetId, string SourceFingerprintSha256,
    IReadOnlyList<LipSynthesisApprovedTurn> Turns)
{
    /// <summary>A shared speech driver cannot safely identify which overlapping speaker to animate.</summary>
    public static bool CanApproveTurn(SpeakerTurn turn, IReadOnlyList<SpeakerTurn> currentTurns) =>
        !turn.HasOverlap && double.IsFinite(turn.StartSeconds) && double.IsFinite(turn.EndSeconds) &&
        turn.StartSeconds >= 0 && turn.EndSeconds > turn.StartSeconds &&
        !currentTurns.Any(other => other.Id != turn.Id && other.SpeakerId != turn.SpeakerId &&
            other.StartSeconds < turn.EndSeconds && turn.StartSeconds < other.EndSeconds);

    public IReadOnlyDictionary<Guid, LipSynthesisFaceAnchor> Resolve(MediaAsset source,
        IReadOnlyList<SpeakerTurn> currentTurns)
    {
        ArgumentNullException.ThrowIfNull(source);
        ArgumentNullException.ThrowIfNull(currentTurns);
        if (source.Id != MediaAssetId ||
            !string.Equals(source.FingerprintSha256, SourceFingerprintSha256, StringComparison.OrdinalIgnoreCase))
            throw new InvalidOperationException("The source changed. Select repair faces again.");

        var anchors = new Dictionary<Guid, LipSynthesisFaceAnchor>();
        foreach (LipSynthesisApprovedTurn approval in Turns)
        {
            var turn = currentTurns.FirstOrDefault(t => t.Id == approval.TurnId);
            if (turn is null || turn.SpeakerId != approval.SpeakerId ||
                !turn.StartSeconds.Equals(approval.StartSeconds) || !turn.EndSeconds.Equals(approval.EndSeconds) ||
                !anchors.TryAdd(approval.TurnId, approval.Anchor))
                throw new InvalidOperationException("The selected speaker turn changed. Select repair faces again.");
            if (!CanApproveTurn(turn, currentTurns))
                throw new InvalidOperationException("The selected turn overlaps another speaker or has invalid timing. Repair requires an isolated speech turn.");
        }
        return anchors;
    }
}
