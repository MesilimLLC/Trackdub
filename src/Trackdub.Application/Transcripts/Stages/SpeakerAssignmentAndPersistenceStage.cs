using Trackdub.Contracts.Pipeline;
using Trackdub.Contracts;
using Trackdub.Contracts.Projects;
using Trackdub.Application.Projects;
using Trackdub.Application.Transcripts.Pipeline;
using Trackdub.Domain.Artifacts;
using Trackdub.Domain.StageRuns;
using Trackdub.Domain.Transcript;

namespace Trackdub.Application.Transcripts.Stages;

public sealed class SpeakerAssignmentAndPersistenceStage(
    SpeakerAssignmentService speakerAssignmentService,
    ITranscriptRepository transcriptRepository,
    TranscriptArtifactWriter artifactWriter,
    IArtifactStore artifactStore,
    IProjectStageRunStore stageRunStore)
    : ITranscriptGenerationStage
{
    private readonly SpeakerAssignmentService speakerAssignmentService = speakerAssignmentService ?? throw new ArgumentNullException(nameof(speakerAssignmentService));
    private readonly ITranscriptRepository transcriptRepository = transcriptRepository ?? throw new ArgumentNullException(nameof(transcriptRepository));
    private readonly TranscriptArtifactWriter artifactWriter = artifactWriter ?? throw new ArgumentNullException(nameof(artifactWriter));
    private readonly IArtifactStore artifactStore = artifactStore ?? throw new ArgumentNullException(nameof(artifactStore));
    private readonly IProjectStageRunStore stageRunStore = stageRunStore ?? throw new ArgumentNullException(nameof(stageRunStore));

    public string StageName => StageNames.SpeakerAssignment;

    public async Task<TranscriptGenerationContext> ExecuteAsync(
        TranscriptGenerationContext context,
        CancellationToken cancellationToken,
        IProgress<PipelineProgressEvent>? progress = null)
    {
        if (context.AsrResult is null || context.RegionPlan is null)
        {
            throw new InvalidOperationException("ASR result or Region Plan is missing.");
        }

        Guid projectId = context.Project.Id;
        (_, SpeakerAssignmentResult speakerAssignment) = await StageRunHelper.RunStageAsync(
            stageRunStore,
            projectId,
            StageName,
            runtimeReporter: null,
            async (_, stageCancellationToken) => await PersistTranscriptAsync(
                    context,
                    progress,
                    stageCancellationToken)
                .ConfigureAwait(false),
            canceledReason: "Speaker assignment canceled.",
            cancellationToken).ConfigureAwait(false);

        return context with { SpeakerAssignment = speakerAssignment };
    }

    private async Task<SpeakerAssignmentResult> PersistTranscriptAsync(
        TranscriptGenerationContext context,
        IProgress<PipelineProgressEvent>? progress,
        CancellationToken cancellationToken)
    {
        if (context.AsrResult is null || context.RegionPlan is null)
        {
            throw new InvalidOperationException("ASR result or Region Plan is missing.");
        }

        AsrStageResult asrResult = context.AsrResult;
        TranscriptRegionPlan regionPlan = context.RegionPlan;
        Guid projectId = context.Project.Id;
        PipelineProgressReporter.Phase(progress, StageName, "Assigning speakers", "Resolving speaker labels for transcript segments.");
        SpeakerAssignmentResult speakerAssignment = context.DiarizationResult is not null
            ? new SpeakerAssignmentResult(
                context.DiarizationResult.Speakers,
                context.DiarizationResult.Turns,
                ResolveDiarizedSpeakerIdsBySegmentIndex(asrResult.Segments, regionPlan, context.DiarizationResult))
            : await speakerAssignmentService.CreateDefaultSpeakerAssignmentAsync(
                projectId,
                asrResult.Segments,
                cancellationToken).ConfigureAwait(false);

        if (context.DiarizationResult is not null)
        {
            speakerAssignment = await speakerAssignmentService
                .ResolveMergedSpeakersAsync(projectId, speakerAssignment, cancellationToken).ConfigureAwait(false);
        }

        int revisionNumber = await transcriptRepository.GetNextRevisionNumberAsync(projectId, cancellationToken).ConfigureAwait(false);
        Guid revisionStageRunId = TextRefinementSegmentResolution.ResolveRevisionStageRunId(
            asrResult,
            context.TextRefinementResult);
        TranscriptRevision revision = TranscriptRevision.Create(projectId, revisionStageRunId, revisionNumber, DateTimeOffset.UtcNow);
        string activeProvenance = TextRefinementSegmentResolution.ResolveActiveTranscriptProvenance(context.TextRefinementResult);

        TranscriptSegment[] segments = asrResult.Segments
            .OrderBy(segment => segment.Index)
            .Select(segment => (
                Segment: segment,
                Text: TextRefinementSegmentResolution.ResolveDisplayedText(segment, context.TextRefinementResult)))
            .Where(item => !string.IsNullOrWhiteSpace(item.Text))
            .Select(item => TranscriptSegment.Create(
                revision.Id,
                item.Segment.Index,
                item.Segment.StartSeconds,
                item.Segment.EndSeconds,
                item.Text,
                speakerAssignment.SegmentSpeakerIdsByIndex.TryGetValue(item.Segment.Index, out Guid speakerId)
                    ? speakerId
                    : null,
                item.Segment.DetectedLanguage,
                TranscriptWorkflowUtilities.CreateTranscriptWords(item.Segment.Words),
                SpeakerAssignmentOrigin.Automatic))
            .ToArray();

        int droppedEmptyCount = asrResult.Segments.Count - segments.Length;
        if (droppedEmptyCount > 0)
        {
            PipelineProgressReporter.Phase(
                progress,
                StageName,
                "Assigning speakers",
                $"Dropped {droppedEmptyCount} empty ASR region(s).");
        }

        PipelineProgressReporter.Phase(progress, StageName, "Persisting transcript", $"Saving {segments.Length} transcript segment(s).");
        var expected = context.WriteExpectation ?? (context.ProjectState is { } state
            ? TranscriptCommitGate.Expectation(state)
            : new TranscriptWriteExpectation(null, []));
        await transcriptRepository.SaveRevisionIfCurrentAsync(revision, segments, expected, cancellationToken).ConfigureAwait(false);
        await PersistRawAsrArtifactAsync(context, asrResult, cancellationToken).ConfigureAwait(false);
        await artifactWriter.WriteTranscriptArtifactAsync(
            projectId,
            context.MediaAsset,
            revision,
            segments,
            revisionStageRunId,
            activeProvenance,
            cancellationToken).ConfigureAwait(false);

        if (segments.Length > 0)
        {
            PipelineProgressReporter.Output(
                progress,
                StageName,
                PipelineOutputKind.TranscriptSegmentPersisted,
                segments[0].SegmentIndex,
                revisionId: revision.Id,
                segmentId: segments[0].Id,
                message: $"Persisted transcript revision {revisionNumber} ({segments.Length} segment(s)).");
        }

        IReadOnlyList<TranscriptSegmentTextProvenance> provenance = TextRefinementSegmentResolution.BuildProvenance(
            asrResult,
            context.TextRefinementResult);
        if (provenance.Count > 0)
        {
            await artifactWriter.WriteTextRefinementProvenanceArtifactAsync(
                projectId,
                context.MediaAsset,
                new TextRefinementProvenanceArtifactDocument(
                    revision.Id,
                    context.TextRefinementResult?.StageRun.Id,
                    TextRefinementScope.Asr,
                    provenance,
                    DateTimeOffset.UtcNow),
                cancellationToken).ConfigureAwait(false);
        }

        PipelineProgressReporter.Phase(progress, StageName, "Updating transcript language");
        await PersistDetectedTranscriptLanguageAsync(
            context,
            ResolveTranscriptLanguage(context, asrResult),
            cancellationToken).ConfigureAwait(false);

        await SeedAsrSegmentStageRunsAsync(context, revision.Id, segments, cancellationToken).ConfigureAwait(false);

        return speakerAssignment;
    }

    /// <summary>
    /// Region-plan speaker maps are keyed by diarization region index. Region-based engines keep
    /// those indices and boundaries, so a matching segment keeps the planned speaker. Engines such
    /// as WhisperKit transcribe the full file and emit independent segments, which still use turn
    /// overlap.
    /// </summary>
    internal static IReadOnlyDictionary<int, Guid> ResolveDiarizedSpeakerIdsBySegmentIndex(
        IReadOnlyList<RecognizedTranscriptSegment> asrSegments,
        TranscriptRegionPlan regionPlan,
        DiarizationResult diarizationResult)
    {
        Dictionary<int, Guid> overlapSpeakerIds = diarizationResult.Turns.Count > 0
            ? SpeakerAssignmentService.AssignTranscriptSegmentsToSpeakers(
                asrSegments,
                diarizationResult.Speakers,
                diarizationResult.Turns)
            : [];
        if (regionPlan.SpeakerIdsBySegmentIndex.Count == 0)
        {
            return overlapSpeakerIds.Count > 0
                ? overlapSpeakerIds
                : SpeakerAssignmentService.AssignTranscriptSegmentsToSpeakers(
                    asrSegments,
                    diarizationResult.Speakers,
                    diarizationResult.Turns);
        }

        Dictionary<int, SpeechRegion> regionsByIndex = regionPlan.Regions.ToDictionary(static region => region.Index);
        var speakerIdsBySegmentIndex = new Dictionary<int, Guid>();
        foreach (RecognizedTranscriptSegment segment in asrSegments)
        {
            if (regionPlan.SpeakerIdsBySegmentIndex.TryGetValue(segment.Index, out Guid plannedSpeakerId) &&
                regionsByIndex.TryGetValue(segment.Index, out SpeechRegion? plannedRegion) &&
                SegmentMatchesPlanRegion(segment, plannedRegion))
            {
                speakerIdsBySegmentIndex[segment.Index] = plannedSpeakerId;
                continue;
            }

            if (overlapSpeakerIds.TryGetValue(segment.Index, out Guid overlapSpeakerId))
            {
                speakerIdsBySegmentIndex[segment.Index] = overlapSpeakerId;
            }
        }

        return speakerIdsBySegmentIndex.Count > 0
            ? speakerIdsBySegmentIndex
            : regionPlan.SpeakerIdsBySegmentIndex;
    }

    private static bool SegmentMatchesPlanRegion(
        RecognizedTranscriptSegment segment,
        SpeechRegion region) =>
        Math.Abs(segment.StartSeconds - region.StartSeconds) <= 0.01d &&
        Math.Abs(segment.EndSeconds - region.EndSeconds) <= 0.01d;

    private Task PersistRawAsrArtifactAsync(
        TranscriptGenerationContext context,
        AsrStageResult asrResult,
        CancellationToken cancellationToken)
    {
        RawAsrTranscriptArtifactWriteRequest request = new()
        {
            ProjectId = context.Project.Id,
            MediaAsset = context.MediaAsset,
            Segments = asrResult.Segments,
            StageRunId = asrResult.StageRun.Id,
            Lineage = RawAsrTranscriptArtifactLineage.Create(
                context.AudioRoutingPlan.AsrAudioArtifact,
                context.AudioRoutingPlan.VadAudioArtifact,
                context.SpeechRegions.Count > 0 ? context.VadStageRunId : null)
        };
        return artifactWriter.WriteRawAsrTranscriptArtifactAsync(request, cancellationToken);
    }

    private static string? ResolveTranscriptLanguage(
        TranscriptGenerationContext context,
        AsrStageResult asrResult)
    {
        string? detectedLanguage = TranscriptWorkflowUtilities.ResolveDetectedTranscriptLanguage(asrResult.Segments);
        if (detectedLanguage is not null)
        {
            return detectedLanguage;
        }

        string? requestedSourceLanguage = TranscriptWorkflowUtilities.NormalizeTranscriptLanguageCode(context.SourceLanguage);
        return string.Equals(requestedSourceLanguage, "auto", StringComparison.OrdinalIgnoreCase)
            ? null
            : requestedSourceLanguage;
    }

    private async Task SeedAsrSegmentStageRunsAsync(
        TranscriptGenerationContext context,
        Guid transcriptRevisionId,
        TranscriptSegment[] segments,
        CancellationToken cancellationToken)
    {
        Guid asrStageRunId = context.AsrResult!.StageRun.Id;
        if (asrStageRunId == Guid.Empty || segments.Length == 0)
        {
            return;
        }

        int[] segmentIndices = segments.Select(static segment => segment.SegmentIndex).ToArray();
        await SegmentStageRunProvenanceStore.UpdateUiSettingsAsync(
            artifactStore,
            context.Project,
            context.SourceLanguage,
            latest => SegmentStageRunProvenanceStore.RecordAsrRuns(
                latest,
                segmentIndices,
                segmentIndices.ToHashSet(),
                asrStageRunId,
                transcriptRevisionId: transcriptRevisionId),
            cancellationToken).ConfigureAwait(false);
    }

    private async Task PersistDetectedTranscriptLanguageAsync(
        TranscriptGenerationContext context,
        string? detectedTranscriptLanguage,
        CancellationToken cancellationToken)
    {
        if (detectedTranscriptLanguage is null)
        {
            return;
        }

        await ProjectManifestUpdateLock.UpdateAsync(
            artifactStore,
            context.Project,
            detectedTranscriptLanguage,
            manifest => string.Equals(manifest.TranscriptLanguage, detectedTranscriptLanguage, StringComparison.Ordinal)
                ? manifest
                : manifest.WithTranscriptLanguage(detectedTranscriptLanguage),
            cancellationToken).ConfigureAwait(false);
    }
}
