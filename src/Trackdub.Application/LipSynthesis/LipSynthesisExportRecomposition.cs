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

        StageRunRecord[] qualifyingRuns = state.StageRuns
            .Where(run => run.ProjectId == projectId)
            .Where(run => string.Equals(run.StageName, StageNames.LipSynthesis, StringComparison.OrdinalIgnoreCase))
            .Where(run => run.Status is StageRunStatus.Completed or StageRunStatus.PartiallyCompleted)
            .OrderByDescending(run => run.CompletedAtUtc ?? run.StartedAtUtc)
            .ToArray();

        var runRankById = new Dictionary<Guid, int>(qualifyingRuns.Length);
        for (int i = 0; i < qualifyingRuns.Length; i++)
        {
            runRankById[qualifyingRuns[i].Id] = i;
        }

        Dictionary<Guid, SpeakerTurn> turnsById = state.SpeakerTurns
            .Where(turn => turn.ProjectId == projectId)
            .ToDictionary(turn => turn.Id);

        // Latest completed/partially completed run wins per turn. A targeted rerun records
        // skipped turns as SkippedTargetNotSelected without writing a new take, so fall back
        // to the most recent earlier qualifying take for any turn the latest run did not synthesize.
        var selectedTakesBySegment = new Dictionary<Guid, (ProjectArtifact Artifact, int RunRank)>();
        foreach (ProjectArtifact artifact in state.ProjectState.Artifacts)
        {
            if (artifact.Kind != ArtifactKind.LipSynthesisTake ||
                artifact.ProjectId != projectId ||
                (mediaAssetId is Guid currentMediaAssetId && artifact.MediaAssetId != currentMediaAssetId))
            {
                continue;
            }

            int runRank;
            if (qualifyingRuns.Length > 0)
            {
                if (artifact.StageRunId is not Guid stageRunId ||
                    !runRankById.TryGetValue(stageRunId, out runRank))
                {
                    continue;
                }
            }
            else
            {
                // Legacy projects may hold takes without a recorded completing stage run.
                runRank = int.MaxValue;
            }

            if (!TryParseTurnSegmentId(artifact.Provenance, out Guid segmentId) ||
                !turnsById.ContainsKey(segmentId))
            {
                continue;
            }

            if (!selectedTakesBySegment.TryGetValue(
                    segmentId,
                    out (ProjectArtifact Artifact, int RunRank) existing) ||
                IsPreferredTake(artifact, runRank, existing.Artifact, existing.RunRank))
            {
                selectedTakesBySegment[segmentId] = (artifact, runRank);
            }
        }

        var patchedTurns = new List<RecomposedTurn>();
        foreach (KeyValuePair<Guid, (ProjectArtifact Artifact, int RunRank)> selected in selectedTakesBySegment)
        {
            ProjectArtifact artifact = selected.Value.Artifact;
            if (!artifactStore.Exists(artifact.RelativePath))
            {
                continue;
            }

            SpeakerTurn speakerTurn = turnsById[selected.Key];
            patchedTurns.Add(new RecomposedTurn(
                selected.Key,
                TimeSpan.FromSeconds(speakerTurn.StartSeconds),
                TimeSpan.FromSeconds(speakerTurn.EndSeconds),
                artifact.RelativePath));
        }

        if (patchedTurns.Count == 0)
        {
            return null;
        }

        patchedTurns.Sort(static (left, right) => left.Start.CompareTo(right.Start));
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

    private static bool IsPreferredTake(
        ProjectArtifact candidate,
        int candidateRunRank,
        ProjectArtifact existing,
        int existingRunRank)
    {
        if (candidateRunRank != existingRunRank)
        {
            return candidateRunRank < existingRunRank;
        }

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
