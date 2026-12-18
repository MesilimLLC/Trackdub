using Trackdub.Application.Projects;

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
    public void ResolveStageRunId_prefers_segment_map_over_revision_fallback()
    {
        Guid mapped = Guid.NewGuid();
        Guid revision = Guid.NewGuid();
        SegmentStageRunMap map = new(Translation: new Dictionary<int, Guid> { [4] = mapped });

        Guid? resolved = SegmentStageRunProvenanceStore.ResolveStageRunId(4, map, translation: true, revision);

        Assert.Equal(mapped, resolved);
    }
}
