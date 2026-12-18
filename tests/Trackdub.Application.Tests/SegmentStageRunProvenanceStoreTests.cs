using Trackdub.Application.Projects;
using Trackdub.Domain.Transcript;

namespace Trackdub.Application.Tests;

public sealed class SegmentStageRunProvenanceStoreTests
{
    [Fact]
    public void RecordTranslationRuns_updates_only_selected_indices_and_inherits_others()
    {
        Guid existingRun = Guid.NewGuid();
        Guid newRun = Guid.NewGuid();
        ProjectUiSettings settings = new(
            SegmentStageRuns: new SegmentStageRunMap(
                Translation: new Dictionary<int, Guid>
                {
                    [0] = existingRun,
                    [1] = existingRun,
                }));

        ProjectUiSettings updated = SegmentStageRunProvenanceStore.RecordTranslationRuns(
            settings,
            [0, 1, 2],
            new HashSet<int> { 2 },
            newRun,
            revisionStageRunIdForInheritance: existingRun);

        Assert.Equal(existingRun, updated.SegmentStageRuns!.Translation![0]);
        Assert.Equal(existingRun, updated.SegmentStageRuns.Translation[1]);
        Assert.Equal(newRun, updated.SegmentStageRuns.Translation[2]);
    }

    [Fact]
    public void RecordAsrRuns_seeds_all_segment_indices()
    {
        Guid asrRun = Guid.NewGuid();
        Guid transcriptRevision = Guid.NewGuid();
        ProjectUiSettings updated = SegmentStageRunProvenanceStore.RecordAsrRuns(
            settings: null,
            [0, 1, 2],
            new HashSet<int> { 0, 1, 2 },
            asrRun,
            transcriptRevisionId: transcriptRevision);

        Assert.Equal(asrRun, updated.SegmentStageRuns!.Asr![0]);
        Assert.Equal(asrRun, updated.SegmentStageRuns.Asr[1]);
        Assert.Equal(asrRun, updated.SegmentStageRuns.Asr[2]);
        Assert.Equal(transcriptRevision, updated.SegmentStageRuns.AsrTranscriptRevisionId);
    }

    [Fact]
    public void RecordAsrRuns_does_not_copy_indices_from_a_different_transcript_revision()
    {
        Guid oldRevision = Guid.NewGuid();
        Guid sourceRevision = Guid.NewGuid();
        Guid newRevision = Guid.NewGuid();
        Guid staleRun = Guid.NewGuid();
        Guid inheritedRun = Guid.NewGuid();
        Guid newRun = Guid.NewGuid();
        ProjectUiSettings settings = new(
            SegmentStageRuns: new SegmentStageRunMap(
                Asr: new Dictionary<int, Guid> { [0] = staleRun, [1] = staleRun },
                AsrTranscriptRevisionId: oldRevision));

        ProjectUiSettings updated = SegmentStageRunProvenanceStore.RecordAsrRuns(
            settings,
            [0, 1, 2],
            new HashSet<int> { 1 },
            newRun,
            revisionStageRunIdForInheritance: inheritedRun,
            transcriptRevisionId: newRevision,
            sourceTranscriptRevisionId: sourceRevision);

        Assert.Equal(inheritedRun, updated.SegmentStageRuns!.Asr![0]);
        Assert.Equal(newRun, updated.SegmentStageRuns.Asr[1]);
        Assert.Equal(inheritedRun, updated.SegmentStageRuns.Asr[2]);
        Assert.Equal(newRevision, updated.SegmentStageRuns.AsrTranscriptRevisionId);
    }

    [Fact]
    public void RecordAsrRuns_prunes_indices_outside_the_source_revision()
    {
        Guid sourceRevision = Guid.NewGuid();
        Guid newRevision = Guid.NewGuid();
        Guid inheritedRun = Guid.NewGuid();
        Guid newRun = Guid.NewGuid();
        ProjectUiSettings settings = new(
            SegmentStageRuns: new SegmentStageRunMap(
                Asr: new Dictionary<int, Guid> { [0] = inheritedRun, [1] = inheritedRun, [99] = inheritedRun },
                AsrTranscriptRevisionId: sourceRevision));

        ProjectUiSettings updated = SegmentStageRunProvenanceStore.RecordAsrRuns(
            settings,
            [0, 1],
            new HashSet<int> { 1 },
            newRun,
            transcriptRevisionId: newRevision,
            sourceTranscriptRevisionId: sourceRevision);

        Assert.Equal(inheritedRun, updated.SegmentStageRuns!.Asr![0]);
        Assert.Equal(newRun, updated.SegmentStageRuns.Asr[1]);
        Assert.DoesNotContain(99, updated.SegmentStageRuns.Asr.Keys);
    }

    [Fact]
    public void Edited_and_later_asr_revisions_preserve_per_segment_and_historical_provenance()
    {
        Guid projectId = Guid.NewGuid();
        Guid originalRevisionId = Guid.NewGuid();
        Guid editedRevisionId = Guid.NewGuid();
        Guid partialRevisionId = Guid.NewGuid();
        Guid fullRevisionId = Guid.NewGuid();
        Guid originalRunId = Guid.NewGuid();
        Guid partialRunId = Guid.NewGuid();
        Guid fullRunId = Guid.NewGuid();
        TranscriptSegment[] originalSegments =
        [
            TranscriptSegment.Create(originalRevisionId, 0, 0, 1, "First", detectedLanguage: "en"),
            TranscriptSegment.Create(originalRevisionId, 1, 1, 2, "Second", detectedLanguage: "en"),
        ];
        TranscriptSegment[] editedSegments =
        [
            TranscriptSegment.Create(editedRevisionId, 0, 0, 1, "Edited first", detectedLanguage: "en"),
            TranscriptSegment.Create(editedRevisionId, 1, 1, 2, "Second", detectedLanguage: "en"),
        ];
        ProjectUiSettings initial = new(
            SegmentStageRuns: new SegmentStageRunMap(
                Asr: new Dictionary<int, Guid> { [0] = originalRunId, [1] = originalRunId },
                AsrTranscriptRevisionId: originalRevisionId));

        ProjectUiSettings edited = SegmentStageRunProvenanceStore.RecordEditedRevision(
            initial,
            originalRevisionId,
            editedRevisionId,
            originalSegments,
            editedSegments);
        ProjectUiSettings partial = SegmentStageRunProvenanceStore.RecordAsrRuns(
            edited,
            [0, 1],
            new HashSet<int> { 0 },
            partialRunId,
            transcriptRevisionId: partialRevisionId,
            sourceTranscriptRevisionId: editedRevisionId);
        ProjectUiSettings full = SegmentStageRunProvenanceStore.RecordAsrRuns(
            partial,
            [0, 1],
            new HashSet<int> { 0, 1 },
            fullRunId,
            transcriptRevisionId: fullRevisionId);

        SegmentStageRunMap map = full.SegmentStageRuns!;
        Assert.Equal(originalRunId, map.GetAsrForRevision(originalRevisionId)![1]);
        Assert.Equal(originalRunId, map.GetAsrForRevision(editedRevisionId)![1]);
        Assert.Equal(partialRunId, map.GetAsrForRevision(partialRevisionId)![0]);
        Assert.Equal(originalRunId, map.GetAsrForRevision(partialRevisionId)![1]);
        Assert.Equal(fullRunId, map.GetAsrForRevision(fullRevisionId)![1]);
    }

    [Fact]
    public void ResolveStageRunId_prefers_segment_map_over_revision_fallback()
    {
        Guid mapped = Guid.NewGuid();
        Guid revision = Guid.NewGuid();
        SegmentStageRunMap map = new(Translation: new Dictionary<int, Guid> { [4] = mapped });

        Guid? resolved = SegmentStageRunProvenanceStore.ResolveStageRunId(4, map, translation: true, revision);

        Assert.Equal(mapped, resolved);
    }
}
