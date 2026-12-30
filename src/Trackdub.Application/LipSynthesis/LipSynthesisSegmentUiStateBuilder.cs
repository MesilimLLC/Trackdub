using Trackdub.Application.Transcripts;
using Trackdub.Domain.LipSynthesis;
using Trackdub.Domain.Speakers;
using Trackdub.Domain.Transcript;

namespace Trackdub.Application.LipSynthesis;

public static class LipSynthesisSegmentUiStateBuilder
{
    public static IReadOnlyList<LipSynthesisSegmentUiState>? Build(
        IReadOnlyList<LipSynthesisSegment> segments,
        IReadOnlyList<TranscriptSegment> transcriptSegments,
        IReadOnlyList<SpeakerTurn> speakerTurns)
    {
        if (segments.Count == 0 || transcriptSegments.Count == 0 || speakerTurns.Count == 0)
        {
            return null;
        }

        // A targeted rerun writes SkippedTargetNotSelected rows for turns whose earlier
        // Synthesized take is still carried forward in export. Keep a successful repair
        // (newest if several exist) visible over later non-synthesized rows; when the turn
        // has never synthesized, show the latest outcome instead of ranking stale history.
        Dictionary<Guid, LipSynthesisSegment> lipByTurnId = segments
            .GroupBy(static segment => segment.SegmentId)
            .ToDictionary(
                static group => group.Key,
                static group => SelectSegment(group));

        var results = new List<LipSynthesisSegmentUiState>();
        foreach (TranscriptSegment segment in transcriptSegments)
        {
            LipSynthesisSegment? selected = null;
            foreach (SpeakerTurn turn in speakerTurns)
            {
                if (!Overlaps(segment.StartSeconds, segment.EndSeconds, turn.StartSeconds, turn.EndSeconds))
                {
                    continue;
                }

                if (!lipByTurnId.TryGetValue(turn.Id, out LipSynthesisSegment? candidate))
                {
                    continue;
                }

                selected = selected is null ? candidate : PickMoreInformative(selected, candidate);
            }

            if (selected is null || selected.Status is LipSynthesisSegmentStatus.NotRun)
            {
                continue;
            }

            results.Add(new LipSynthesisSegmentUiState(
                segment.SegmentIndex,
                selected.Status,
                selected.FaceConfidence,
                selected.SkipReason,
                selected.FailureReason,
                selected.ProviderId,
                selected.ModelId,
                selected.UsedExperimentalProvider));
        }

        return results.Count == 0 ? null : results;
    }

    private static bool Overlaps(double segStart, double segEnd, double turnStart, double turnEnd) =>
        segStart < turnEnd && turnStart < segEnd;

    private static LipSynthesisSegment SelectSegment(IEnumerable<LipSynthesisSegment> history)
    {
        LipSynthesisSegment[] rows = [.. history];
        // Only SkippedTargetNotSelected is transparent carry-forward history. Any other newer
        // outcome (failure, no face, etc.) stops carry-forward in export, so keep it visible.
        LipSynthesisSegment? latestMeaningful = rows
            .Where(static segment => segment.Status != LipSynthesisSegmentStatus.SkippedTargetNotSelected)
            .OrderByDescending(static segment => segment.CreatedAtUtc)
            .FirstOrDefault();
        return latestMeaningful ?? rows.OrderByDescending(static segment => segment.CreatedAtUtc).First();
    }

    private static LipSynthesisSegment PickMoreInformative(LipSynthesisSegment current, LipSynthesisSegment candidate)
    {
        int rankComparison = Rank(candidate.Status).CompareTo(Rank(current.Status));
        if (rankComparison != 0)
        {
            return rankComparison > 0 ? candidate : current;
        }

        return candidate.CreatedAtUtc > current.CreatedAtUtc ? candidate : current;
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
