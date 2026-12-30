using Trackdub.Application.LipSynthesis;
using Trackdub.Application.Transcripts;
using Trackdub.Domain.LipSynthesis;
using Trackdub.Domain.Speakers;
using Trackdub.Domain.Transcript;
using Xunit;

namespace Trackdub.Application.Tests;

public sealed class LipSynthesisSegmentUiStateBuilderTests
{
    [Fact]
    public void Build_maps_overlapping_speaker_turn_to_transcript_segment()
    {
        Guid turnId = Guid.NewGuid();
        var segments = new[]
        {
            new LipSynthesisSegment(
                turnId,
                LipSynthesisSegmentStatus.Synthesized,
                "spk-1",
                TimeSpan.FromSeconds(1),
                TimeSpan.FromSeconds(3),
                0.9,
                "clips/patch.mp4",
                null,
                null,
                "latentsync",
                "ByteDance/LatentSync-1.6",
                true,
                DateTimeOffset.UtcNow)
        };
        var transcriptSegments = new[]
        {
            TranscriptSegment.Create(Guid.NewGuid(), 0, 1.5, 2.5, "hello", Guid.NewGuid())
        };
        var speakerTurns = new[]
        {
            new SpeakerTurn(turnId, Guid.NewGuid(), Guid.NewGuid(), 1.0, 3.0)
        };

        IReadOnlyList<LipSynthesisSegmentUiState>? uiStates = LipSynthesisSegmentUiStateBuilder.Build(
            segments,
            transcriptSegments,
            speakerTurns);

        LipSynthesisSegmentUiState uiState = Assert.Single(uiStates!);
        Assert.Equal(0, uiState.SegmentIndex);
        Assert.Equal(LipSynthesisSegmentStatus.Synthesized, uiState.Status);
        Assert.True(uiState.UsedExperimentalProvider);
    }

    [Fact]
    public void Build_prefers_earlier_synthesized_over_newer_skipped_target_not_selected()
    {
        Guid turnId = Guid.NewGuid();
        DateTimeOffset now = DateTimeOffset.UtcNow;
        var segments = new[]
        {
            Segment(turnId, LipSynthesisSegmentStatus.Synthesized, now.AddMinutes(-2)),
            Segment(turnId, LipSynthesisSegmentStatus.SkippedTargetNotSelected, now)
        };
        var transcriptSegments = new[]
        {
            TranscriptSegment.Create(Guid.NewGuid(), 0, 1.5, 2.5, "hello", Guid.NewGuid())
        };
        var speakerTurns = new[]
        {
            new SpeakerTurn(turnId, Guid.NewGuid(), Guid.NewGuid(), 1.0, 3.0)
        };

        IReadOnlyList<LipSynthesisSegmentUiState>? uiStates = LipSynthesisSegmentUiStateBuilder.Build(
            segments, transcriptSegments, speakerTurns);

        Assert.Equal(LipSynthesisSegmentStatus.Synthesized, Assert.Single(uiStates!).Status);
    }

    [Fact]
    public void Build_shows_newer_skipped_no_face_over_earlier_synthesized()
    {
        Guid turnId = Guid.NewGuid();
        DateTimeOffset now = DateTimeOffset.UtcNow;
        var segments = new[]
        {
            Segment(turnId, LipSynthesisSegmentStatus.Synthesized, now.AddMinutes(-2)),
            Segment(turnId, LipSynthesisSegmentStatus.SkippedNoFace, now, skipReason: "no face")
        };
        var transcriptSegments = new[]
        {
            TranscriptSegment.Create(Guid.NewGuid(), 0, 1.5, 2.5, "hello", Guid.NewGuid())
        };
        var speakerTurns = new[]
        {
            new SpeakerTurn(turnId, Guid.NewGuid(), Guid.NewGuid(), 1.0, 3.0)
        };

        IReadOnlyList<LipSynthesisSegmentUiState>? uiStates = LipSynthesisSegmentUiStateBuilder.Build(
            segments, transcriptSegments, speakerTurns);

        LipSynthesisSegmentUiState uiState = Assert.Single(uiStates!);
        Assert.Equal(LipSynthesisSegmentStatus.SkippedNoFace, uiState.Status);
        Assert.Equal("no face", uiState.SkipReason);
    }

    [Fact]
    public void Build_shows_newer_failed_over_earlier_synthesized()
    {
        Guid turnId = Guid.NewGuid();
        DateTimeOffset now = DateTimeOffset.UtcNow;
        var segments = new[]
        {
            Segment(turnId, LipSynthesisSegmentStatus.Synthesized, now.AddMinutes(-2)),
            Segment(turnId, LipSynthesisSegmentStatus.Failed, now, failureReason: "failed on rerun")
        };
        var transcriptSegments = new[]
        {
            TranscriptSegment.Create(Guid.NewGuid(), 0, 1.5, 2.5, "hello", Guid.NewGuid())
        };
        var speakerTurns = new[]
        {
            new SpeakerTurn(turnId, Guid.NewGuid(), Guid.NewGuid(), 1.0, 3.0)
        };

        IReadOnlyList<LipSynthesisSegmentUiState>? uiStates = LipSynthesisSegmentUiStateBuilder.Build(
            segments, transcriptSegments, speakerTurns);

        LipSynthesisSegmentUiState uiState = Assert.Single(uiStates!);
        Assert.Equal(LipSynthesisSegmentStatus.Failed, uiState.Status);
        Assert.Equal("failed on rerun", uiState.FailureReason);
    }

    [Fact]
    public void Build_shows_newest_skipped_target_not_selected_when_no_earlier_repair_exists()
    {
        Guid turnId = Guid.NewGuid();
        DateTimeOffset now = DateTimeOffset.UtcNow;
        var segments = new[]
        {
            Segment(turnId, LipSynthesisSegmentStatus.SkippedTargetNotSelected, now.AddMinutes(-2)),
            Segment(turnId, LipSynthesisSegmentStatus.SkippedTargetNotSelected, now)
        };
        var transcriptSegments = new[]
        {
            TranscriptSegment.Create(Guid.NewGuid(), 0, 1.5, 2.5, "hello", Guid.NewGuid())
        };
        var speakerTurns = new[]
        {
            new SpeakerTurn(turnId, Guid.NewGuid(), Guid.NewGuid(), 1.0, 3.0)
        };

        IReadOnlyList<LipSynthesisSegmentUiState>? uiStates = LipSynthesisSegmentUiStateBuilder.Build(
            segments, transcriptSegments, speakerTurns);

        Assert.Equal(LipSynthesisSegmentStatus.SkippedTargetNotSelected, Assert.Single(uiStates!).Status);
    }

    [Fact]
    public void Build_shows_latest_outcome_when_no_synthesized_repair_exists()
    {
        Guid turnId = Guid.NewGuid();
        DateTimeOffset now = DateTimeOffset.UtcNow;
        var segments = new[]
        {
            Segment(turnId, LipSynthesisSegmentStatus.Failed, now.AddMinutes(-2), failureReason: "old failure"),
            Segment(turnId, LipSynthesisSegmentStatus.SkippedNoFace, now, skipReason: "current skip")
        };
        var transcriptSegments = new[]
        {
            TranscriptSegment.Create(Guid.NewGuid(), 0, 1.5, 2.5, "hello", Guid.NewGuid())
        };
        var speakerTurns = new[]
        {
            new SpeakerTurn(turnId, Guid.NewGuid(), Guid.NewGuid(), 1.0, 3.0)
        };

        IReadOnlyList<LipSynthesisSegmentUiState>? uiStates = LipSynthesisSegmentUiStateBuilder.Build(
            segments, transcriptSegments, speakerTurns);

        LipSynthesisSegmentUiState uiState = Assert.Single(uiStates!);
        Assert.Equal(LipSynthesisSegmentStatus.SkippedNoFace, uiState.Status);
        Assert.Equal("current skip", uiState.SkipReason);
        Assert.Null(uiState.FailureReason);
    }

    [Fact]
    public void Build_breaks_equal_rank_overlapping_turn_ties_by_newest()
    {
        Guid olderTurnId = Guid.NewGuid();
        Guid newerTurnId = Guid.NewGuid();
        DateTimeOffset now = DateTimeOffset.UtcNow;
        var segments = new[]
        {
            Segment(olderTurnId, LipSynthesisSegmentStatus.SkippedOccluded, now.AddMinutes(-2), skipReason: "older"),
            Segment(newerTurnId, LipSynthesisSegmentStatus.SkippedNoFace, now, skipReason: "newer")
        };
        var transcriptSegments = new[]
        {
            TranscriptSegment.Create(Guid.NewGuid(), 0, 2.0, 4.0, "hello", Guid.NewGuid())
        };
        var speakerTurns = new[]
        {
            new SpeakerTurn(olderTurnId, Guid.NewGuid(), Guid.NewGuid(), 1.0, 3.0),
            new SpeakerTurn(newerTurnId, Guid.NewGuid(), Guid.NewGuid(), 3.0, 5.0)
        };

        IReadOnlyList<LipSynthesisSegmentUiState>? uiStates = LipSynthesisSegmentUiStateBuilder.Build(
            segments, transcriptSegments, speakerTurns);

        LipSynthesisSegmentUiState uiState = Assert.Single(uiStates!);
        Assert.Equal(LipSynthesisSegmentStatus.SkippedNoFace, uiState.Status);
        Assert.Equal("newer", uiState.SkipReason);
    }

    private static LipSynthesisSegment Segment(
        Guid turnId,
        LipSynthesisSegmentStatus status,
        DateTimeOffset createdAtUtc,
        string? skipReason = null,
        string? failureReason = null) =>
        new(turnId, status, "spk-1", TimeSpan.FromSeconds(1), TimeSpan.FromSeconds(3),
            null, null, skipReason, failureReason, null, null, false, createdAtUtc);
}
