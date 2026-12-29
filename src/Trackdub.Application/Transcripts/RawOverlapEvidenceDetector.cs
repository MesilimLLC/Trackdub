using Trackdub.Domain.Speakers;

namespace Trackdub.Application.Transcripts;

/// <summary>
/// Preserves raw diarization flags and explicit distinct-ID turn intersections,
/// without treating padding, project speaker count, or either signal as gold.
/// Existing overlap rescue routing remains unchanged.
/// </summary>
public sealed class RawOverlapEvidenceDetector
{
    public IReadOnlyList<RawOverlapEvidence> Detect(IReadOnlyList<SpeakerTurn> turns)
    {
        ArgumentNullException.ThrowIfNull(turns);
        if (turns.Count == 0)
        {
            return [];
        }

        Guid projectId = turns[0].ProjectId;
        var seen = new HashSet<Guid>();
        var events = new List<Boundary>(checked(turns.Count * 2));
        foreach (SpeakerTurn turn in turns)
        {
            if (projectId == Guid.Empty || turn.ProjectId != projectId || turn.Id == Guid.Empty ||
                turn.SpeakerId == Guid.Empty || !seen.Add(turn.Id) ||
                !double.IsFinite(turn.StartSeconds) || !double.IsFinite(turn.EndSeconds) ||
                turn.StartSeconds < 0 || turn.EndSeconds <= turn.StartSeconds)
            {
                throw new ArgumentException("Overlap evidence requires unique, valid turns from one project.", nameof(turns));
            }

            events.Add(new(turn.StartSeconds, turn, true));
            events.Add(new(turn.EndSeconds, turn, false));
        }

        var active = new Dictionary<Guid, SpeakerTurn>();
        var speakerCounts = new Dictionary<Guid, int>();
        var flagged = new HashSet<Guid>();
        var result = new List<RawOverlapEvidence>();
        double previous = 0;
        foreach (var group in events.OrderBy(e => e.Time).GroupBy(e => e.Time))
        {
            double current = group.Key;
            if (current > previous && (flagged.Count > 0 || speakerCounts.Count > 1))
            {
                result.Add(new(previous, current, speakerCounts.Keys.Order().ToArray(),
                    active.Keys.Order().ToArray(), flagged.Order().ToArray()));
            }

            // All boundaries at one timestamp are applied atomically: touching turns
            // do not overlap. Counts are by distinct IDs, not duplicate turn rows.
            foreach (Boundary e in group.Where(e => !e.Starts))
            {
                active.Remove(e.Turn.Id);
                flagged.Remove(e.Turn.Id);
                int count = speakerCounts[e.Turn.SpeakerId] - 1;
                if (count == 0)
                {
                    speakerCounts.Remove(e.Turn.SpeakerId);
                }
                else
                {
                    speakerCounts[e.Turn.SpeakerId] = count;
                }
            }

            foreach (Boundary e in group.Where(e => e.Starts))
            {
                active.Add(e.Turn.Id, e.Turn);
                speakerCounts[e.Turn.SpeakerId] = speakerCounts.GetValueOrDefault(e.Turn.SpeakerId) + 1;
                if (e.Turn.HasOverlap)
                {
                    flagged.Add(e.Turn.Id);
                }
            }

            previous = current;
        }

        return result;
    }

    private readonly record struct Boundary(double Time, SpeakerTurn Turn, bool Starts);
}
