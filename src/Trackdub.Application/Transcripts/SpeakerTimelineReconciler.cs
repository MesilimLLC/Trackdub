using Trackdub.Application.Projects;
using Trackdub.Contracts.Pipeline;
using Trackdub.Domain.Artifacts;
using Trackdub.Domain.Speakers;
using Trackdub.Domain.Transcript;
using Trackdub.Domain.Tts;

namespace Trackdub.Application.Transcripts;

/// <summary>What the project already held about its speakers before a diarization run replaces the turns.</summary>
internal sealed record PriorDiarization(
    Guid ProjectId,
    Guid? MediaAssetId,
    bool SourceAvailable,
    IReadOnlyList<SpeakerTurn> Turns,
    IReadOnlyList<TranscriptSegment> Segments,
    IReadOnlyList<ProjectArtifact> Artifacts,
    IReadOnlyList<VoiceAssignment> VoiceAssignments)
{
    public static PriorDiarization From(TranscriptProjectState state) => new(
        state.ProjectState.Project.Id,
        state.ProjectState.MediaAsset?.Id,
        state.ProjectState.SourceStatus == SourceMediaStatus.Available,
        state.SpeakerTurns,
        state.TranscriptSegments,
        state.ProjectState.Artifacts,
        state.VoiceAssignments);
}

internal static class SpeakerTimelineReconciler
{
    // Only a complete, isolated replay on the same asset proves continuity here. Overlap flags are part of the replay:
    // a flag that appears or disappears is a different result, while turns that intersect are never matched.
    // Cluster keys group the new run but never identify an old speaker.
    internal static Dictionary<string, ProjectSpeaker> Match(
        PriorDiarization? previous,
        IReadOnlyList<ProjectSpeaker> activeSpeakers,
        IReadOnlyList<DiarizedSpeakerTurn> current)
    {
        var matches = new Dictionary<string, ProjectSpeaker>(StringComparer.OrdinalIgnoreCase);
        if (previous is not { SourceAvailable: true, MediaAssetId: Guid mediaAssetId } || previous.Turns.Count == 0)
        {
            return matches;
        }

        Guid projectId = previous.ProjectId;
        Guid? run = previous.Turns[0].StageRunId;
        if (run is null || run == Guid.Empty ||
            previous.Turns.Any(t => t.ProjectId != projectId || t.StageRunId != run) ||
            !previous.Artifacts.Any(a => a.ProjectId == projectId && a.MediaAssetId == mediaAssetId &&
                a.Kind == ArtifactKind.DiarizationResult && a.StageRunId == run))
        {
            return matches;
        }
        var speakers = activeSpeakers.Where(s => s.ProjectId == projectId).ToDictionary(s => s.Id);
        var prior = previous.Turns.OrderBy(t => t.StartSeconds).ToArray();
        var incoming = current.OrderBy(t => t.StartSeconds).ToArray();
        var oldConflicts = Conflicts(prior.Select(t => (t.StartSeconds, t.EndSeconds, t.SpeakerId)));
        var newConflicts = Conflicts(incoming.Select(t => (t.StartSeconds, t.EndSeconds, t.NormalizedSpeakerKey)),
            StringComparer.OrdinalIgnoreCase);
        ExcludeConflictingEdits(previous.Segments, prior, oldConflicts);

        var byFirstStart = prior.GroupBy(t => t.SpeakerId)
            .Where(group => !oldConflicts.Contains(group.Key))
            .GroupBy(group => group.First().StartSeconds)
            .Where(bucket => bucket.Count() == 1)
            .ToDictionary(bucket => bucket.Key, bucket => bucket.Single());

        foreach (var group in incoming.GroupBy(t => t.NormalizedSpeakerKey, StringComparer.OrdinalIgnoreCase))
        {
            if (newConflicts.Contains(group.Key) ||
                group.Key.Equals("speaker-unknown", StringComparison.OrdinalIgnoreCase) ||
                !byFirstStart.TryGetValue(group.First().StartSeconds, out var candidate) ||
                !speakers.TryGetValue(candidate.Key, out ProjectSpeaker? speaker))
            {
                continue;
            }

            if (group.Select(t => (t.StartSeconds, t.EndSeconds, t.HasOverlap))
                .SequenceEqual(candidate.Select(t => (t.StartSeconds, t.EndSeconds, t.HasOverlap))))
            {
                matches.Add(group.Key, speaker);
            }
        }

        return matches;
    }

    private static void ExcludeConflictingEdits(
        IReadOnlyList<TranscriptSegment> segments, SpeakerTurn[] prior, HashSet<Guid> conflicts)
    {
        int cursor = 0;
        foreach (var segment in segments.Where(s => s.SpeakerAssignmentOrigin == SpeakerAssignmentOrigin.Manual ||
                     (s.SpeakerAssignmentOrigin == SpeakerAssignmentOrigin.Unknown && s.SpeakerId.HasValue))
                 .OrderBy(s => s.StartSeconds))
        {
            while (cursor < prior.Length && prior[cursor].EndSeconds <= segment.StartSeconds)
            {
                cursor++;
            }

            for (int i = cursor; i < prior.Length && prior[i].StartSeconds < segment.EndSeconds; i++)
            {
                if (prior[i].EndSeconds > segment.StartSeconds && prior[i].SpeakerId != segment.SpeakerId)
                {
                    conflicts.Add(prior[i].SpeakerId);
                }
            }
        }
    }

    // Sorted half-open spans intersect if a previous span is still active or the next starts too soon.
    private static HashSet<T> Conflicts<T>(
        IEnumerable<(double Start, double End, T Key)> ordered, IEqualityComparer<T>? comparer = null)
    {
        var conflicts = new HashSet<T>(comparer);
        double latestEnd = double.NegativeInfinity;
        T latestKey = default!;
        foreach (var span in ordered)
        {
            if (span.Start < latestEnd)
            {
                conflicts.Add(latestKey);
                conflicts.Add(span.Key);
            }

            if (span.End > latestEnd)
            {
                latestEnd = span.End;
                latestKey = span.Key;
            }
        }

        return conflicts;
    }
}
