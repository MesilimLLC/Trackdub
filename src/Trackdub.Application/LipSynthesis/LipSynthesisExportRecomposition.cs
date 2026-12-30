using Trackdub.Contracts;
using Trackdub.Contracts.Pipeline;
using Trackdub.Contracts.Projects;
using Trackdub.Domain;
using Trackdub.Domain.Artifacts;
using Trackdub.Domain.LipSynthesis;
using Trackdub.Domain.Speakers;
using Trackdub.Domain.StageRuns;

namespace Trackdub.Application.LipSynthesis;

internal static class LipSynthesisExportRecomposition
{
    public static ResolvedVideoRecompositionPlan? TryBuildResolvedPlan(
        TranscriptProjectState state,
        IArtifactStore artifactStore,
        string sourceVideoPath)
    {
        ArgumentNullException.ThrowIfNull(state);
        ArgumentNullException.ThrowIfNull(artifactStore);
        ArgumentException.ThrowIfNullOrWhiteSpace(sourceVideoPath);

        VideoRecompositionPlan? plan = TryBuildPlan(state, artifactStore);
        if (plan is null || plan.PatchedTurns.Count == 0)
        {
            return null;
        }

        var resolvedTurns = new List<ResolvedRecomposedTurn>(plan.PatchedTurns.Count);
        foreach (RecomposedTurn turn in plan.PatchedTurns)
        {
            string absoluteClipPath = artifactStore.GetPath(turn.PatchedClipRelativePath);
            if (!File.Exists(absoluteClipPath))
            {
                return null;
            }

            resolvedTurns.Add(new ResolvedRecomposedTurn(
                turn.Start,
                turn.End,
                absoluteClipPath));
        }

        return new ResolvedVideoRecompositionPlan(sourceVideoPath, resolvedTurns);
    }

    public static VideoRecompositionPlan? TryBuildPlan(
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

        // Existing take files grouped by producing run and turn. Missing files are excluded so
        // they never get selected, but a matching segment row still records what the run did.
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

        var selectedTakesBySegment = new Dictionary<Guid, ProjectArtifact>();
        if (lipSynthesisRuns.Length == 0)
        {
            // Legacy projects may hold takes without any recorded lip-synthesis stage runs.
            foreach (KeyValuePair<(Guid StageRunId, Guid SegmentId), ProjectArtifact> candidate in takesByRunAndTurn)
            {
                Guid segmentId = candidate.Key.SegmentId;
                if (!selectedTakesBySegment.TryGetValue(segmentId, out ProjectArtifact? existing) ||
                    IsPreferredTake(candidate.Value, existing))
                {
                    selectedTakesBySegment[segmentId] = candidate.Value;
                }
            }
        }
        else
        {
            // Walk runs newest to oldest per turn. Only SkippedTargetNotSelected permits carrying
            // an earlier take forward; every other newer outcome stops carry-forward.
            foreach (SpeakerTurn turn in turnsById.Values)
            {
                foreach (StageRunRecord run in orderedRuns)
                {
                    var key = (run.Id, turn.Id);
                    if (segmentsByRunAndTurn.TryGetValue(key, out LipSynthesisSegment? segment))
                    {
                        if (segment.Status == LipSynthesisSegmentStatus.Synthesized)
                        {
                            if (run.Status is StageRunStatus.Completed or StageRunStatus.PartiallyCompleted &&
                                takesByRunAndTurn.TryGetValue(key, out ProjectArtifact? synthesizedTake))
                            {
                                selectedTakesBySegment[turn.Id] = synthesizedTake;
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
                            continue;
                        }

                        break;
                    }

                    bool isQualifyingRun = run.Status is StageRunStatus.Completed or StageRunStatus.PartiallyCompleted;
                    if (isQualifyingRun && takesByRunAndTurn.TryGetValue(key, out ProjectArtifact? unrecordedTake))
                    {
                        // Historical artifacts may predate persisted per-turn outcome rows.
                        selectedTakesBySegment[turn.Id] = unrecordedTake;
                        break;
                    }

                    if (runsWithSegmentRows.Contains(run.Id))
                    {
                        break;
                    }

                    if (isQualifyingRun)
                    {
                        // Legacy completed/partial run without persisted per-turn outcomes.
                        continue;
                    }

                    break;
                }
            }
        }

        var patchedTurns = new List<RecomposedTurn>(selectedTakesBySegment.Count);
        foreach (KeyValuePair<Guid, ProjectArtifact> selected in selectedTakesBySegment)
        {
            SpeakerTurn speakerTurn = turnsById[selected.Key];
            patchedTurns.Add(new RecomposedTurn(
                selected.Key,
                TimeSpan.FromSeconds(speakerTurn.StartSeconds),
                TimeSpan.FromSeconds(speakerTurn.EndSeconds),
                selected.Value.RelativePath));
        }

        if (patchedTurns.Count == 0)
        {
            return null;
        }

        patchedTurns.Sort(static (left, right) =>
        {
            int startComparison = left.Start.CompareTo(right.Start);
            if (startComparison != 0)
            {
                return startComparison;
            }

            int endComparison = left.End.CompareTo(right.End);
            return endComparison != 0
                ? endComparison
                : left.SegmentId.CompareTo(right.SegmentId);
        });
        return new VideoRecompositionPlan(
            state.ProjectState.MediaAsset?.SourceFileName ?? "source.mp4",
            patchedTurns);
    }

    public static string? BuildExportCompositingWarning(
        TranscriptProjectState state,
        IArtifactStore artifactStore)
    {
        bool hasLipSynthesisArtifacts = state.ProjectState.Artifacts
            .Any(artifact => artifact.Kind == ArtifactKind.LipSynthesisTake);
        if (!hasLipSynthesisArtifacts)
        {
            return null;
        }

        if (TryBuildPlan(state, artifactStore) is { PatchedTurns.Count: > 0 })
        {
            return null;
        }

        return "Lip-synthesis repaired clips could not be composited into export video; output uses the original source footage.";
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
