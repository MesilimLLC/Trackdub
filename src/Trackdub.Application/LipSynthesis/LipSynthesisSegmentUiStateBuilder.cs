using Trackdub.Application.Transcripts;
using Trackdub.Contracts;
using Trackdub.Domain.LipSynthesis;
using Trackdub.Domain.Speakers;
using Trackdub.Domain.Transcript;

namespace Trackdub.Application.LipSynthesis;

public static class LipSynthesisSegmentUiStateBuilder
{
    public static IReadOnlyList<LipSynthesisSegmentUiState>? Build(
        TranscriptProjectState state,
        IArtifactStore artifactStore)
    {
        ArgumentNullException.ThrowIfNull(state);
        ArgumentNullException.ThrowIfNull(artifactStore);

        IReadOnlyList<TranscriptSegment> transcriptSegments = state.TranscriptSegments;
        IReadOnlyList<SpeakerTurn> speakerTurns = state.SpeakerTurns;
        if (transcriptSegments.Count == 0 || speakerTurns.Count == 0)
        {
            return null;
        }

        IReadOnlyDictionary<Guid, LipSynthesisCarryForwardSelection.TurnOutcome> outcomesByTurn =
            LipSynthesisCarryForwardSelection.Resolve(state, artifactStore).OutcomesByTurn;

        if (outcomesByTurn.Count == 0)
        {
            return null;
        }

        var results = new List<LipSynthesisSegmentUiState>();
        foreach (TranscriptSegment segment in transcriptSegments)
        {
            LipSynthesisCarryForwardSelection.TurnOutcome? selected = null;
            foreach (SpeakerTurn turn in speakerTurns)
            {
                if (!Overlaps(segment.StartSeconds, segment.EndSeconds, turn.StartSeconds, turn.EndSeconds))
                {
                    continue;
                }

                if (!outcomesByTurn.TryGetValue(turn.Id, out LipSynthesisCarryForwardSelection.TurnOutcome? outcome) ||
                    outcome is null)
                {
                    continue;
                }
                selected = selected is { } current
                    ? PickMoreInformative(current, outcome)
                    : outcome;
            }

            if (selected is null || selected.EffectiveStatus is LipSynthesisSegmentStatus.NotRun)
            {
                continue;
            }

            LipSynthesisSegment? source = selected.SourceSegment;
            results.Add(new LipSynthesisSegmentUiState(
                segment.SegmentIndex,
                selected.EffectiveStatus,
                source?.FaceConfidence,
                source?.SkipReason,
                source?.FailureReason,
                source?.ProviderId,
                source?.ModelId,
                source?.UsedExperimentalProvider ?? false));
        }

        return results.Count == 0 ? null : results;
    }

    private static bool Overlaps(double segStart, double segEnd, double turnStart, double turnEnd) =>
        segStart < turnEnd && turnStart < segEnd;

    private static LipSynthesisCarryForwardSelection.TurnOutcome PickMoreInformative(
        LipSynthesisCarryForwardSelection.TurnOutcome current,
        LipSynthesisCarryForwardSelection.TurnOutcome candidate)
    {
        int rankComparison = Rank(candidate.EffectiveStatus).CompareTo(Rank(current.EffectiveStatus));
        if (rankComparison != 0)
        {
            return rankComparison > 0 ? candidate : current;
        }

        DateTimeOffset currentTime = current.SourceSegment?.CreatedAtUtc ?? DateTimeOffset.MinValue;
        DateTimeOffset candidateTime = candidate.SourceSegment?.CreatedAtUtc ?? DateTimeOffset.MinValue;
        return candidateTime > currentTime ? candidate : current;
    }

    private static int Rank(LipSynthesisSegmentStatus status) =>
        status switch
        {
            LipSynthesisSegmentStatus.Synthesized => 100,
            LipSynthesisSegmentStatus.Failed => 80,
            LipSynthesisSegmentStatus.SkippedLowConfidence => 60,
            LipSynthesisSegmentStatus.SkippedNoFace => 50,
            LipSynthesisSegmentStatus.SkippedNonFrontal => 50,
            LipSynthesisSegmentStatus.SkippedOccluded => 50,
            LipSynthesisSegmentStatus.SkippedUnstableCrop => 50,
            LipSynthesisSegmentStatus.SkippedLicenseGate => 40,
            LipSynthesisSegmentStatus.SkippedExperimentalGate => 40,
            LipSynthesisSegmentStatus.SkippedRuntimeUnavailable => 40,
            LipSynthesisSegmentStatus.SkippedTargetNotSelected => 10,
            _ => 0
        };
}
