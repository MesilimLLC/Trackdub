using Trackdub.Application.Transcripts;
using Trackdub.Contracts;
using Trackdub.Contracts.Pipeline;
using Trackdub.Contracts.Projects;
using Trackdub.Domain.Artifacts;
using Trackdub.Domain.LipSynthesis;
using Trackdub.Domain.Speakers;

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

        LipSynthesisCarryForwardSelection.Result selection =
            LipSynthesisCarryForwardSelection.Resolve(state, artifactStore);

        if (selection.SelectedTakesByTurn.Count == 0)
        {
            return null;
        }

        Dictionary<Guid, SpeakerTurn> turnsById = state.SpeakerTurns
            .Where(turn => turn.ProjectId == state.ProjectState.Project.Id)
            .ToDictionary(turn => turn.Id);

        var patchedTurns = new List<RecomposedTurn>(selection.SelectedTakesByTurn.Count);
        foreach (KeyValuePair<Guid, ProjectArtifact> selected in selection.SelectedTakesByTurn)
        {
            if (!turnsById.TryGetValue(selected.Key, out SpeakerTurn? speakerTurn))
            {
                continue;
            }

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
}
