using Trackdub.Application.Transcripts;
using Trackdub.Domain.Speakers;

namespace Trackdub.Application.Tests;

public sealed class RawOverlapEvidenceDetectorTests
{
    private readonly Guid project = Guid.NewGuid();
    private readonly Guid a = Guid.NewGuid();
    private readonly Guid b = Guid.NewGuid();
    private readonly Guid c = Guid.NewGuid();
    private readonly RawOverlapEvidenceDetector detector = new();

    [Fact]
    public void TouchingTurnsAndDuplicateSpeakerRowsAreNotOverlap()
    {
        Assert.Empty(detector.Detect([Turn(a, 0, 2), Turn(a, 1, 2), Turn(b, 2, 3)]));
    }

    [Fact]
    public void FlagWithoutIntersectionDoesNotInventASecondSpeaker()
    {
        SpeakerTurn turn = Turn(a, 1, 2, true);
        RawOverlapEvidence raw = Assert.Single(detector.Detect([turn]));
        Assert.Equal((1d, 2d), (raw.StartSeconds, raw.EndSeconds));
        Assert.True(raw.HasDiarizationOverlapFlag);
        Assert.False(raw.HasDistinctSpeakerIntersection);
        Assert.Equal(a, Assert.Single(raw.ObservedSpeakerIds));
        Assert.Equal(turn.Id, Assert.Single(raw.FlaggedTurnIds));
        Assert.Null(raw.EstimatedSpeakerCount);
    }

    [Fact]
    public void SweepDistinguishesThreeWayIntersectionFromFlagAndDoesNotPad()
    {
        SpeakerTurn first = Turn(a, 0, 4, true);
        SpeakerTurn second = Turn(b, 1, 3);
        SpeakerTurn third = Turn(c, 2, 4);
        var raw = detector.Detect([third, first, second]);
        Assert.Equal(new[] { (0d, 1d, 1), (1d, 2d, 2), (2d, 3d, 3), (3d, 4d, 2) },
            raw.Select(r => (r.StartSeconds, r.EndSeconds, r.ObservedDistinctSpeakerCount)));
        Assert.All(raw, r => Assert.Null(r.EstimatedSpeakerCount));
        Assert.All(raw, r => Assert.Equal(first.Id, Assert.Single(r.FlaggedTurnIds)));
        Assert.Equal(3, raw[2].ContributingTurnIds.Count);
    }

    [Fact]
    public void UnflaggedIntersectionIsReportedSeparatelyFromLegacyFlagBaseline()
    {
        SpeakerTurn[] turns = [Turn(a, 0, 2), Turn(b, 1, 3)];
        RawOverlapEvidence raw = Assert.Single(detector.Detect(turns));
        Assert.Equal((1d, 2d), (raw.StartSeconds, raw.EndSeconds));
        Assert.False(raw.HasDiarizationOverlapFlag);
        Assert.True(raw.HasDistinctSpeakerIntersection);
        Assert.Empty(new OverlapRegionDetector().DetectFromSpeakerTurns(turns));
    }

    [Fact]
    public void RawEvidenceKeepsGapsThatLegacyProcessingWindowMerges()
    {
        SpeakerTurn[] turns = [Turn(a, 1, 2, true), Turn(b, 2.2, 3, true)];
        var raw = detector.Detect(turns);
        Assert.Equal(2, raw.Count);
        Assert.Equal(2d, raw[0].EndSeconds);
        Assert.Equal(2.2d, raw[1].StartSeconds);
        var padded = Assert.Single(new OverlapRegionDetector().DetectFromSpeakerTurns(turns));
        Assert.Equal(0.75d, padded.StartSeconds);
        Assert.Equal(3.25d, padded.EndSeconds);
    }

    [Fact]
    public void RejectsCrossProjectDuplicateAndInvalidTurnBounds()
    {
        SpeakerTurn turn = Turn(a, 0, 2);
        Assert.Throws<ArgumentException>(() => detector.Detect([turn, turn]));
        Assert.Throws<ArgumentException>(() => detector.Detect([turn, Turn(b, 1, 2) with { ProjectId = Guid.NewGuid() }]));
        Assert.Throws<ArgumentException>(() => detector.Detect([turn with { EndSeconds = double.NaN }]));
    }

    private SpeakerTurn Turn(Guid speaker, double start, double end, bool flagged = false) =>
        SpeakerTurn.Create(project, speaker, start, end, hasOverlap: flagged);
}
