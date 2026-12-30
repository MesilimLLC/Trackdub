using Trackdub.Application.Transcripts;
using Trackdub.Contracts;
using Trackdub.Contracts.Projects;
using Trackdub.Domain;
using Trackdub.Domain.Artifacts;
using Trackdub.Domain.LipSynthesis;
using Trackdub.Domain.Speakers;
using Trackdub.Domain.StageRuns;

namespace Trackdub.Application.LipSynthesis;

internal static class LipSynthesisCarryForwardSelection
{
    internal sealed record TurnOutcome(
        LipSynthesisSegmentStatus EffectiveStatus,
        LipSynthesisSegment? SourceSegment,
        ProjectArtifact? SelectedTake);

    internal sealed record Result(
        IReadOnlyDictionary<Guid, ProjectArtifact> SelectedTakesByTurn,
        IReadOnlyDictionary<Guid, TurnOutcome> OutcomesByTurn);

    public static Result Resolve(
        TranscriptProjectState state,
        IArtifactStore artifactStore)
    {
        ArgumentNullException.ThrowIfNull(state);
        ArgumentNullException.ThrowIfNull(artifactStore);

        Guid projectId = state.ProjectState.Project.Id;
        Guid? mediaAssetId = state.ProjectState.MediaAsset?.Id;

        StageRunRecord[] lipSynthesisRuns = state.StageRuns
            .Where(run => run.ProjectId == projectId)
            .Where(run => string.Equals(run.StageName, StageNames.LipSynthesis, StringComparison.OrdinalIgnoreCase))
            .ToArray();

        StageRunRecord[] orderedRuns = lipSynthesisRuns
            .Where(run => run.Status is not StageRunStatus.Running)
            .OrderByDescending(run => run.CompletedAtUtc ?? run.StartedAtUtc)
            .ThenByDescending(run => run.Id)
            .ToArray();

        var orderedRunIds = new HashSet<Guid>(orderedRuns.Select(static run => run.Id));
        Dictionary<Guid, SpeakerTurn> turnsById = state.SpeakerTurns
            .Where(turn => turn.ProjectId == projectId)
            .ToDictionary(turn => turn.Id);

        Dictionary<(Guid StageRunId, Guid SegmentId), LipSynthesisSegment> segmentsByRunAndTurn = new();
        var runsWithSegmentRows = new HashSet<Guid>();
        foreach (LipSynthesisSegment segment in state.LipSynthesisSegments ?? [])
        {
            if (segment.StageRunId is not Guid stageRunId ||
                !orderedRunIds.Contains(stageRunId) ||
                !turnsById.ContainsKey(segment.SegmentId))
            {
                continue;
            }

            runsWithSegmentRows.Add(stageRunId);
            var key = (stageRunId, segment.SegmentId);
            if (!segmentsByRunAndTurn.TryGetValue(key, out LipSynthesisSegment? existing) ||
                segment.CreatedAtUtc >= existing.CreatedAtUtc)
            {
                segmentsByRunAndTurn[key] = segment;
            }
        }

        var takesByRunAndTurn = new Dictionary<(Guid StageRunId, Guid SegmentId), ProjectArtifact>();
        foreach (ProjectArtifact artifact in state.ProjectState.Artifacts)
        {
            if (artifact.Kind != ArtifactKind.LipSynthesisTake ||
                artifact.ProjectId != projectId ||
                (mediaAssetId is Guid currentMediaAssetId && artifact.MediaAssetId != currentMediaAssetId) ||
                !TryParseTurnSegmentId(artifact.Provenance, out Guid segmentId) ||
                !turnsById.ContainsKey(segmentId) ||
                !artifactStore.Exists(artifact.RelativePath))
            {
                continue;
            }

            var key = (artifact.StageRunId ?? Guid.Empty, segmentId);
            if (!takesByRunAndTurn.TryGetValue(key, out ProjectArtifact? existing) ||
                IsPreferredTake(artifact, existing))
            {
                takesByRunAndTurn[key] = artifact;
            }
        }

        var selectedTakesByTurn = new Dictionary<Guid, ProjectArtifact>();
        var outcomesByTurn = new Dictionary<Guid, TurnOutcome>();

        if (lipSynthesisRuns.Length == 0)
        {
            foreach (KeyValuePair<(Guid StageRunId, Guid SegmentId), ProjectArtifact> candidate in takesByRunAndTurn)
            {
                Guid segmentId = candidate.Key.SegmentId;
                if (!selectedTakesByTurn.TryGetValue(segmentId, out ProjectArtifact? existing) ||
                    IsPreferredTake(candidate.Value, existing))
                {
                    selectedTakesByTurn[segmentId] = candidate.Value;
                }
            }

            foreach (KeyValuePair<Guid, ProjectArtifact> selected in selectedTakesByTurn)
            {
                outcomesByTurn[selected.Key] = new TurnOutcome(
                    LipSynthesisSegmentStatus.Synthesized,
                    SourceSegment: null,
                    selected.Value);
            }

            return new Result(selectedTakesByTurn, outcomesByTurn);
        }

        foreach (SpeakerTurn turn in turnsById.Values)
        {
            ProjectArtifact? selectedTake = null;
            LipSynthesisSegment? blockingSegment = null;
            LipSynthesisSegment? synthesizedSegment = null;
            LipSynthesisSegment? latestSkippedTargetNotSelected = null;

            foreach (StageRunRecord run in orderedRuns)
            {
                var key = (run.Id, turn.Id);
                if (segmentsByRunAndTurn.TryGetValue(key, out LipSynthesisSegment? segment) && segment is not null)
                {
                    if (segment.Status == LipSynthesisSegmentStatus.Synthesized)
                    {
                        synthesizedSegment = segment;
                        if (run.Status is StageRunStatus.Completed or StageRunStatus.PartiallyCompleted &&
                            takesByRunAndTurn.TryGetValue(key, out ProjectArtifact? synthesizedTake))
                        {
                            selectedTake = synthesizedTake;
                            break;
                        }

                        if (run.Status is StageRunStatus.Completed or StageRunStatus.PartiallyCompleted)
                        {
                            break;
                        }

                        continue;
                    }

                    if (segment.Status == LipSynthesisSegmentStatus.SkippedTargetNotSelected)
                    {
                        latestSkippedTargetNotSelected = segment;
                        continue;
                    }

                    blockingSegment = segment;
                    break;
                }

                bool isQualifyingRun = run.Status is StageRunStatus.Completed or StageRunStatus.PartiallyCompleted;
                if (isQualifyingRun && takesByRunAndTurn.TryGetValue(key, out ProjectArtifact? unrecordedTake))
                {
                    selectedTake = unrecordedTake;
                    break;
                }

                if (runsWithSegmentRows.Contains(run.Id))
                {
                    if (isQualifyingRun)
                    {
                        break;
                    }

                    continue;
                }

                if (isQualifyingRun)
                {
                    continue;
                }

                break;
            }

            if (selectedTake is not null)
            {
                selectedTakesByTurn[turn.Id] = selectedTake;
                outcomesByTurn[turn.Id] = new TurnOutcome(
                    LipSynthesisSegmentStatus.Synthesized,
                    synthesizedSegment,
                    selectedTake);
            }
            else if (blockingSegment is not null)
            {
                outcomesByTurn[turn.Id] = new TurnOutcome(
                    blockingSegment.Status,
                    blockingSegment,
                    SelectedTake: null);
            }
            else if (latestSkippedTargetNotSelected is not null)
            {
                outcomesByTurn[turn.Id] = new TurnOutcome(
                    LipSynthesisSegmentStatus.SkippedTargetNotSelected,
                    latestSkippedTargetNotSelected,
                    SelectedTake: null);
            }
        }

        return new Result(selectedTakesByTurn, outcomesByTurn);
    }

    private static bool IsPreferredTake(ProjectArtifact candidate, ProjectArtifact existing)
    {
        int createdAtComparison = candidate.CreatedAtUtc.CompareTo(existing.CreatedAtUtc);
        if (createdAtComparison != 0)
        {
            return createdAtComparison > 0;
        }

        return candidate.Id.CompareTo(existing.Id) > 0;
    }

    private static bool TryParseTurnSegmentId(string? provenance, out Guid segmentId)
    {
        segmentId = Guid.Empty;
        if (string.IsNullOrWhiteSpace(provenance))
        {
            return false;
        }

        const string prefix = "lipsynthesis:turn:";
        if (!provenance.StartsWith(prefix, StringComparison.OrdinalIgnoreCase))
        {
            return false;
        }

        return Guid.TryParse(provenance[prefix.Length..], out segmentId) && segmentId != Guid.Empty;
    }
}