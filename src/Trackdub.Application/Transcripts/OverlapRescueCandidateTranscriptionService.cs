using System.Text.Json;
using Trackdub.Contracts;
using Trackdub.Contracts.Pipeline;
using Trackdub.Contracts.Projects;
using Trackdub.Domain;
using Trackdub.Domain.Artifacts;
using Trackdub.Domain.Media;
using Trackdub.Domain.Transcript;

namespace Trackdub.Application.Transcripts;

public sealed class OverlapRescueCandidateTranscriptionService(
    AsrStageHandler asrStageHandler,
    IArtifactStore artifactStore,
    IFileFingerprintService fileFingerprintService,
    IMediaAssetRepository mediaAssetRepository)
{
    public async Task TranscribeCandidatesAsync(
        TranscriptProjectState state,
        OverlapRescueStageResult rescueResult,
        InferenceModelPreferences? modelPreferences,
        CancellationToken cancellationToken)
    {
        ArgumentNullException.ThrowIfNull(state);
        ArgumentNullException.ThrowIfNull(rescueResult);

        Guid projectId = state.ProjectState.Project.Id;
        MediaAsset mediaAsset = TranscriptWorkflowUtilities.GetRequiredMediaAsset(state);

        foreach (OverlapRescueRegionResult region in rescueResult.Regions)
        {
            var transcripts = new List<ProjectArtifact>();
            foreach (OverlapRescueCandidateArtifact candidate in region.Candidates)
            {
                cancellationToken.ThrowIfCancellationRequested();
                if (candidate.Artifact is not { } candidateArtifact)
                {
                    continue;
                }

                int candidateIndex = candidate.CandidateIndex;

                string candidatePath = artifactStore.GetPath(candidateArtifact.RelativePath);
                SpeechRegion[] regions = [new SpeechRegion(0, 0d, candidateArtifact.DurationSeconds ?? 0d)];
                AsrStageResult asrResult = await asrStageHandler.HandleAsync(
                    new AsrStageRequest(
                        projectId,
                        candidatePath,
                        regions,
                        modelPreferences?.AsrModelAlias,
                        RequirePreferredModelAlias: false,
                        state.TranscriptLanguage,
                        modelPreferences?.GetPreferredExecutionProvider(RuntimeStage.Asr),
                        modelPreferences?.RequiresPreferredExecutionProvider(RuntimeStage.Asr) == true,
                        modelPreferences?.GetPreferredModelVariantAlias(RuntimeStage.Asr)),
                    cancellationToken).ConfigureAwait(false);

                var segments = ToSourceTime(asrResult.Segments, region.StartSeconds);
                var payload = new OverlapRescueCandidateTranscriptPayload(
                    region.RegionIndex,
                    candidateIndex,
                    region.StartSeconds,
                    region.EndSeconds,
                    string.Join(" ", segments.Select(segment => segment.Text)),
                    RequiresReview: true,
                    Source: $"overlap-rescue-candidate-{candidateIndex}",
                    AsrStageRunId: asrResult.StageRun.Id,
                    ParentOverlapRescueStageRunId: rescueResult.StageRun.Id,
                    TargetSpeakerId: candidate.TargetSpeakerId,
                    TargetVisualTrackId: candidate.TargetVisualTrackId,
                    EnrollmentAudioSha256: candidate.EnrollmentAudioSha256,
                    SourceSegments: segments,
                    CandidateAudioSha256: candidateArtifact.Sha256,
                    TranscriptRevisionId: state.CurrentTranscriptRevision?.Id);

                string relativePath = ProjectArtifactPaths.GetOverlapRescueCandidateTranscriptRelativePath(
                    rescueResult.StageRun.Id,
                    region.RegionIndex,
                    candidateIndex);

                await using ArtifactWriteHandle handle = artifactStore.CreateWriteHandle(relativePath);
                Directory.CreateDirectory(Path.GetDirectoryName(handle.TemporaryPath)!);
                await File.WriteAllTextAsync(
                    handle.TemporaryPath,
                    JsonSerializer.Serialize(payload, OverlapRescueJson.Options),
                    cancellationToken).ConfigureAwait(false);
                await OverlapArtifactPromotion.CreateAsync(artifactStore, handle, fileFingerprintService, cancellationToken).ConfigureAwait(false);

                FileFingerprint fingerprint = await fileFingerprintService
                    .ComputeAsync(artifactStore.GetPath(relativePath), cancellationToken)
                    .ConfigureAwait(false);

                var artifact = new ProjectArtifact(
                    Guid.NewGuid(),
                    projectId,
                    mediaAsset.Id,
                    ArtifactKind.OverlapRescueCandidateTranscript,
                    relativePath,
                    fingerprint.Sha256,
                    fingerprint.SizeBytes,
                    candidateArtifact.DurationSeconds,
                    candidateArtifact.SampleRate,
                    candidateArtifact.ChannelCount,
                    DateTimeOffset.UtcNow,
                    rescueResult.StageRun.Id,
                    $"source=overlap-rescue-candidate-{candidateIndex};requires_review=true;region_index={region.RegionIndex}");

                transcripts.Add(artifact);
            }

            if (transcripts.Count > 0)
            {
                await mediaAssetRepository.SaveArtifactsAtomicallyAsync(transcripts, cancellationToken).ConfigureAwait(false);
            }
        }
    }

    internal static RecognizedTranscriptSegment[] ToSourceTime(
        IReadOnlyList<RecognizedTranscriptSegment> segments, double offset) =>
        segments.OrderBy(segment => segment.StartSeconds).Select(segment => segment with
        {
            StartSeconds = offset + segment.StartSeconds,
            EndSeconds = offset + segment.EndSeconds,
            Words = segment.Words.Select(word => new RecognizedTranscriptWord(
                word.WordIndex, offset + word.StartSeconds, offset + word.EndSeconds, word.Text, word.Confidence)).ToArray()
        }).ToArray();
}

internal sealed record OverlapRescueCandidateTranscriptPayload(
    int RegionIndex,
    int CandidateIndex,
    double RegionStartSeconds,
    double RegionEndSeconds,
    string Text,
    bool RequiresReview,
    string Source,
    Guid AsrStageRunId,
    Guid ParentOverlapRescueStageRunId,
    Guid? TargetSpeakerId,
    Guid? TargetVisualTrackId,
    string? EnrollmentAudioSha256,
    IReadOnlyList<RecognizedTranscriptSegment> SourceSegments,
    string CandidateAudioSha256,
    Guid? TranscriptRevisionId);
