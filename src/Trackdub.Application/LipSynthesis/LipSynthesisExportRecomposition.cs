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

        StageRunRecord[] qualifyingRuns = lipSynthesisRuns
            .Where(run => run.Status is StageRunStatus.Completed or StageRunStatus.PartiallyCompleted)
            .OrderByDescending(run => run.CompletedAtUtc ?? run.StartedAtUtc)
            .ThenByDescending(run => run.Id)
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
        var selectedTakesBySegment = new Dictionary<Guid, RankedTake>();
        foreach (ProjectArtifact artifact in state.ProjectState.Artifacts)
        {
            if (artifact.Kind != ArtifactKind.LipSynthesisTake ||
                artifact.ProjectId != projectId ||
                (mediaAssetId is Guid currentMediaAssetId && artifact.MediaAssetId != currentMediaAssetId))
            {
                continue;
            }

            int runRank;
            if (lipSynthesisRuns.Length > 0)
            {
                if (artifact.StageRunId is not Guid stageRunId ||
                    !runRankById.TryGetValue(stageRunId, out runRank))
                {
                    continue;
                }
            }
            else
            {
                // Legacy projects may hold takes without any recorded lip-synthesis stage runs.
                runRank = int.MaxValue;
            }

            if (!TryParseTurnSegmentId(artifact.Provenance, out Guid segmentId) ||
                !turnsById.ContainsKey(segmentId) ||
                !artifactStore.Exists(artifact.RelativePath))
            {
                continue;
            }

            var candidate = new RankedTake(artifact, runRank);
            if (!selectedTakesBySegment.TryGetValue(segmentId, out RankedTake existing) ||
                IsPreferredTake(candidate, existing))
            {
                selectedTakesBySegment[segmentId] = candidate;
            }
        }

        var patchedTurns = new List<RecomposedTurn>(selectedTakesBySegment.Count);
        foreach (KeyValuePair<Guid, RankedTake> selected in selectedTakesBySegment)
        {
            SpeakerTurn speakerTurn = turnsById[selected.Key];
            patchedTurns.Add(new RecomposedTurn(
                selected.Key,
                TimeSpan.FromSeconds(speakerTurn.StartSeconds),
                TimeSpan.FromSeconds(speakerTurn.EndSeconds),
                selected.Value.Artifact.RelativePath));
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

    private static bool IsPreferredTake(RankedTake candidate, RankedTake existing)
    {
        if (candidate.RunRank != existing.RunRank)
        {
            return candidate.RunRank < existing.RunRank;
        }

        int createdAtComparison = candidate.Artifact.CreatedAtUtc.CompareTo(existing.Artifact.CreatedAtUtc);
        if (createdAtComparison != 0)
        {
            return createdAtComparison > 0;
        }

        return candidate.Artifact.Id.CompareTo(existing.Artifact.Id) > 0;
    }

    private readonly record struct RankedTake(ProjectArtifact Artifact, int RunRank);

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
