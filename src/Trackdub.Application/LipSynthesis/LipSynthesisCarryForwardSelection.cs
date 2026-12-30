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

    private sealed record SelectionContext(
        StageRunRecord[] LipSynthesisRuns,
        StageRunRecord[] OrderedRuns,
        Dictionary<Guid, SpeakerTurn> TurnsById,
        Dictionary<(Guid StageRunId, Guid SegmentId), LipSynthesisSegment> SegmentsByRunAndTurn,
        HashSet<Guid> RunsWithSegmentRows,
        Dictionary<(Guid StageRunId, Guid SegmentId), ProjectArtifact> TakesByRunAndTurn);

    private enum RunWalkDecision
    {
        Continue,
        Stop,
    }

    private sealed class TurnResolutionScratch
    {
        public ProjectArtifact? SelectedTake { get; set; }

        public LipSynthesisSegment? BlockingSegment { get; set; }

        public LipSynthesisSegment? SynthesizedSegment { get; set; }

        public LipSynthesisSegment? LatestSkippedTargetNotSelected { get; set; }
    }

    public static Result Resolve(
        TranscriptProjectState state,
        IArtifactStore artifactStore)
    {
        ArgumentNullException.ThrowIfNull(state);
        ArgumentNullException.ThrowIfNull(artifactStore);

        SelectionContext context = BuildSelectionContext(state, artifactStore);
        return context.LipSynthesisRuns.Length == 0
            ? ResolveLegacyWithoutStageRuns(context)
            : ResolveUsingStageRuns(context);
    }

    private static SelectionContext BuildSelectionContext(
        TranscriptProjectState state,
        IArtifactStore artifactStore)
    {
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

        IndexSegmentsByRunAndTurn(
            state.LipSynthesisSegments ?? [],
            orderedRunIds,
            turnsById,
            out Dictionary<(Guid StageRunId, Guid SegmentId), LipSynthesisSegment> segmentsByRunAndTurn,
            out HashSet<Guid> runsWithSegmentRows);

        Dictionary<(Guid StageRunId, Guid SegmentId), ProjectArtifact> takesByRunAndTurn =
            IndexTakesByRunAndTurn(state.ProjectState.Artifacts, projectId, mediaAssetId, turnsById, artifactStore);

        return new SelectionContext(
            lipSynthesisRuns,
            orderedRuns,
            turnsById,
            segmentsByRunAndTurn,
            runsWithSegmentRows,
            takesByRunAndTurn);
    }

    private static void IndexSegmentsByRunAndTurn(
        IEnumerable<LipSynthesisSegment> rawSegments,
        HashSet<Guid> orderedRunIds,
        Dictionary<Guid, SpeakerTurn> turnsById,
        out Dictionary<(Guid StageRunId, Guid SegmentId), LipSynthesisSegment> segmentsByRunAndTurn,
        out HashSet<Guid> runsWithSegmentRows)
    {
        segmentsByRunAndTurn = new Dictionary<(Guid StageRunId, Guid SegmentId), LipSynthesisSegment>();
        runsWithSegmentRows = new HashSet<Guid>();
        foreach (LipSynthesisSegment segment in rawSegments)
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
    }

    private static Dictionary<(Guid StageRunId, Guid SegmentId), ProjectArtifact> IndexTakesByRunAndTurn(
        IEnumerable<ProjectArtifact> artifacts,
        Guid projectId,
        Guid? mediaAssetId,
        Dictionary<Guid, SpeakerTurn> turnsById,
        IArtifactStore artifactStore)
    {
        var takesByRunAndTurn = new Dictionary<(Guid StageRunId, Guid SegmentId), ProjectArtifact>();
        foreach (ProjectArtifact artifact in artifacts)
        {
            if (!IsEligibleTakeArtifact(artifact, projectId, mediaAssetId, turnsById, artifactStore, out Guid segmentId))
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

        return takesByRunAndTurn;
    }

    private static bool IsEligibleTakeArtifact(
        ProjectArtifact artifact,
        Guid projectId,
        Guid? mediaAssetId,
        Dictionary<Guid, SpeakerTurn> turnsById,
        IArtifactStore artifactStore,
        out Guid segmentId)
    {
        segmentId = Guid.Empty;
        return artifact.Kind == ArtifactKind.LipSynthesisTake &&
            artifact.ProjectId == projectId &&
            (mediaAssetId is not Guid currentMediaAssetId || artifact.MediaAssetId == currentMediaAssetId) &&
            TryParseTurnSegmentId(artifact.Provenance, out segmentId) &&
            turnsById.ContainsKey(segmentId) &&
            artifactStore.Exists(artifact.RelativePath);
    }

    private static Result ResolveLegacyWithoutStageRuns(SelectionContext context)
    {
        var selectedTakesByTurn = new Dictionary<Guid, ProjectArtifact>();
        foreach (KeyValuePair<(Guid StageRunId, Guid SegmentId), ProjectArtifact> candidate in context.TakesByRunAndTurn)
        {
            Guid segmentId = candidate.Key.SegmentId;
            if (!selectedTakesByTurn.TryGetValue(segmentId, out ProjectArtifact? existing) ||
                IsPreferredTake(candidate.Value, existing))
            {
                selectedTakesByTurn[segmentId] = candidate.Value;
            }
        }

        var outcomesByTurn = new Dictionary<Guid, TurnOutcome>();
        foreach (KeyValuePair<Guid, ProjectArtifact> selected in selectedTakesByTurn)
        {
            outcomesByTurn[selected.Key] = new TurnOutcome(
                LipSynthesisSegmentStatus.Synthesized,
                SourceSegment: null,
                selected.Value);
        }

        return new Result(selectedTakesByTurn, outcomesByTurn);
    }

    private static Result ResolveUsingStageRuns(SelectionContext context)
    {
        var selectedTakesByTurn = new Dictionary<Guid, ProjectArtifact>();
        var outcomesByTurn = new Dictionary<Guid, TurnOutcome>();

        foreach (SpeakerTurn turn in context.TurnsById.Values)
        {
            TurnResolutionScratch scratch = ResolveTurn(context, turn);
            ApplyTurnResolution(turn.Id, scratch, selectedTakesByTurn, outcomesByTurn);
        }

        return new Result(selectedTakesByTurn, outcomesByTurn);
    }

    private static TurnResolutionScratch ResolveTurn(SelectionContext context, SpeakerTurn turn)
    {
        var scratch = new TurnResolutionScratch();
        foreach (StageRunRecord run in context.OrderedRuns)
        {
            var key = (run.Id, turn.Id);
            RunWalkDecision decision = context.SegmentsByRunAndTurn.TryGetValue(key, out LipSynthesisSegment? segment) &&
                segment is not null
                    ? ApplySegmentRow(run, key, segment, context.TakesByRunAndTurn, scratch)
                    : ApplyRunWithoutSegmentRow(run, key, context.RunsWithSegmentRows, context.TakesByRunAndTurn, scratch);

            if (decision == RunWalkDecision.Stop)
            {
                break;
            }
        }

        return scratch;
    }

    private static RunWalkDecision ApplySegmentRow(
        StageRunRecord run,
        (Guid StageRunId, Guid SegmentId) key,
        LipSynthesisSegment segment,
        Dictionary<(Guid StageRunId, Guid SegmentId), ProjectArtifact> takesByRunAndTurn,
        TurnResolutionScratch scratch)
    {
        if (segment.Status == LipSynthesisSegmentStatus.Synthesized)
        {
            return ApplySynthesizedSegmentRow(run, key, segment, takesByRunAndTurn, scratch);
        }

        if (segment.Status == LipSynthesisSegmentStatus.SkippedTargetNotSelected)
        {
            if (scratch.LatestSkippedTargetNotSelected is null ||
                segment.CreatedAtUtc > scratch.LatestSkippedTargetNotSelected.CreatedAtUtc)
            {
                scratch.LatestSkippedTargetNotSelected = segment;
            }

            return RunWalkDecision.Continue;
        }

        scratch.BlockingSegment = segment;
        return RunWalkDecision.Stop;
    }

    private static RunWalkDecision ApplySynthesizedSegmentRow(
        StageRunRecord run,
        (Guid StageRunId, Guid SegmentId) key,
        LipSynthesisSegment segment,
        Dictionary<(Guid StageRunId, Guid SegmentId), ProjectArtifact> takesByRunAndTurn,
        TurnResolutionScratch scratch)
    {
        bool isQualifyingRun = IsQualifyingRun(run);
        if (isQualifyingRun && takesByRunAndTurn.TryGetValue(key, out ProjectArtifact? synthesizedTake))
        {
            scratch.SynthesizedSegment = segment;
            scratch.SelectedTake = synthesizedTake;
            return RunWalkDecision.Stop;
        }

        return isQualifyingRun ? RunWalkDecision.Stop : RunWalkDecision.Continue;
    }

    private static RunWalkDecision ApplyRunWithoutSegmentRow(
        StageRunRecord run,
        (Guid StageRunId, Guid SegmentId) key,
        HashSet<Guid> runsWithSegmentRows,
        Dictionary<(Guid StageRunId, Guid SegmentId), ProjectArtifact> takesByRunAndTurn,
        TurnResolutionScratch scratch)
    {
        bool isQualifyingRun = IsQualifyingRun(run);
        if (isQualifyingRun && takesByRunAndTurn.TryGetValue(key, out ProjectArtifact? unrecordedTake))
        {
            scratch.SelectedTake = unrecordedTake;
            return RunWalkDecision.Stop;
        }

        if (runsWithSegmentRows.Contains(run.Id))
        {
            return isQualifyingRun ? RunWalkDecision.Stop : RunWalkDecision.Continue;
        }

        return isQualifyingRun ? RunWalkDecision.Continue : RunWalkDecision.Stop;
    }

    private static void ApplyTurnResolution(
        Guid turnId,
        TurnResolutionScratch scratch,
        Dictionary<Guid, ProjectArtifact> selectedTakesByTurn,
        Dictionary<Guid, TurnOutcome> outcomesByTurn)
    {
        if (scratch.SelectedTake is not null)
        {
            selectedTakesByTurn[turnId] = scratch.SelectedTake;
            outcomesByTurn[turnId] = new TurnOutcome(
                LipSynthesisSegmentStatus.Synthesized,
                scratch.SynthesizedSegment,
                scratch.SelectedTake);
            return;
        }

        if (scratch.BlockingSegment is not null)
        {
            outcomesByTurn[turnId] = new TurnOutcome(
                scratch.BlockingSegment.Status,
                scratch.BlockingSegment,
                SelectedTake: null);
            return;
        }

        if (scratch.LatestSkippedTargetNotSelected is not null)
        {
            outcomesByTurn[turnId] = new TurnOutcome(
                LipSynthesisSegmentStatus.SkippedTargetNotSelected,
                scratch.LatestSkippedTargetNotSelected,
                SelectedTake: null);
        }
    }

    private static bool IsQualifyingRun(StageRunRecord run) =>
        run.Status is StageRunStatus.Completed or StageRunStatus.PartiallyCompleted;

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
