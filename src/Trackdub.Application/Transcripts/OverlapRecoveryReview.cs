using System.Security.Cryptography;
using System.Text.Json;
using Trackdub.Contracts;
using Trackdub.Contracts.Projects;
using Trackdub.Domain.Artifacts;
using Trackdub.Domain.Transcript;

namespace Trackdub.Application.Transcripts;

public sealed record AcceptedOverlapCorrection(Guid TranscriptArtifactId, Guid ExpectedRevisionId,
    Guid SegmentId, Guid ConfirmedSpeakerId, string ReviewedText);

/// <summary>Only a human-reviewed correction to an existing same-speaker segment may enter the edit pipeline.</summary>
public sealed class OverlapRecoveryReview(TranscriptWorkspace workspace, IArtifactStore store)
{
    public async Task<TranscriptProjectState> AcceptAsync(AcceptedOverlapCorrection correction, CancellationToken token)
    {
        var state = await workspace.Project.OpenAsync(token).ConfigureAwait(false);
        var media = TranscriptWorkflowUtilities.GetRequiredMediaAsset(state);
        var revision = TranscriptWorkflowUtilities.GetRequiredTranscriptRevision(state);
        var artifacts = state.ProjectState.Artifacts.Where(a => a.MediaAssetId == media.Id && a.ProjectId == media.ProjectId);
        var transcript = artifacts.Single(a => a.Id == correction.TranscriptArtifactId &&
            a.Kind == ArtifactKind.OverlapRescueCandidateTranscript);
        byte[] bytes = await File.ReadAllBytesAsync(store.GetPath(transcript.RelativePath), token).ConfigureAwait(false);
        if (!Convert.ToHexString(SHA256.HashData(bytes)).Equals(transcript.Sha256, StringComparison.OrdinalIgnoreCase))
        {
            throw new InvalidDataException("The candidate transcript changed after publication.");
        }

        var payload = JsonSerializer.Deserialize<OverlapRescueCandidateTranscriptPayload>(bytes, OverlapRescueJson.Options)
            ?? throw new InvalidDataException("Missing overlap transcript.");
        Guid run = payload.ParentOverlapRescueStageRunId;
        if (run == Guid.Empty || transcript.StageRunId != run ||
            transcript.RelativePath != ProjectArtifactPaths.GetOverlapRescueCandidateTranscriptRelativePath(
                run, payload.RegionIndex, payload.CandidateIndex) ||
            !artifacts.Any(a => a.Kind == ArtifactKind.OverlapSourceCandidate && a.StageRunId == run &&
                a.RelativePath == ProjectArtifactPaths.GetOverlapSourceCandidateRelativePath(run, payload.RegionIndex, payload.CandidateIndex) &&
                string.Equals(a.Sha256, payload.CandidateAudioSha256, StringComparison.OrdinalIgnoreCase)))
        {
            throw new InvalidDataException("Candidate source evidence is missing or inconsistent.");
        }

        var segment = state.TranscriptSegments.Single(s => s.Id == correction.SegmentId);
        var edit = BuildEdit(correction, payload, revision.Id, segment);
        return await workspace.SaveTranscriptEditsAsync(edit, token).ConfigureAwait(false);
    }

    internal static SaveTranscriptEditsRequest BuildEdit(AcceptedOverlapCorrection correction,
        OverlapRescueCandidateTranscriptPayload candidate, Guid revision, TranscriptSegment segment)
    {
        if (revision != correction.ExpectedRevisionId || candidate.TranscriptRevisionId != revision ||
            segment.TranscriptRevisionId != revision || segment.Id != correction.SegmentId ||
            correction.ConfirmedSpeakerId == Guid.Empty || segment.SpeakerId != correction.ConfirmedSpeakerId ||
            candidate.TargetSpeakerId != correction.ConfirmedSpeakerId || string.IsNullOrWhiteSpace(correction.ReviewedText) ||
            candidate.SourceSegments is not { Count: > 0 } || !candidate.SourceSegments.Any(s =>
                s.StartSeconds < segment.EndSeconds && s.EndSeconds > segment.StartSeconds && !string.IsNullOrWhiteSpace(s.Text)))
        {
            throw new InvalidOperationException("Review requires current, time-aligned evidence for the same speaker.");
        }

        return new(revision, [new(segment.Id, correction.ReviewedText, segment.SpeakerId)]);
    }
}
