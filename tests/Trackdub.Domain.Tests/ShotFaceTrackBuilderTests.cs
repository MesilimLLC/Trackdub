using Trackdub.Domain.VisualTracking;

namespace Trackdub.Domain.Tests;

public sealed class ShotFaceTrackBuilderTests
{
    private readonly VisualSourceKey source = new(Guid.NewGuid(), Guid.NewGuid(), new string('a', 64),
        0, 1, 100, 0, 100, 1280, 720, 0, 1, 1, "display-v1");
    private static VisualObservation Box(long pts, double x, double confidence = .9) => new(pts, x, .2, .2, .2, confidence);

    [Fact]
    public void TracksTwoMovingFacesEvenWhenDetectorOrderChanges()
    {
        var shot = new VisualShot(Guid.NewGuid(), new(0, 100));
        var result = ShotFaceTrackBuilder.Build(source, [shot],
            [new(0, [Box(0, .1), Box(0, .6)]),
             new(4, [Box(4, .61), Box(4, .11)]),
             new(8, [Box(8, .12), Box(8, .62)])], "pinned-test", 4, .5, .3);
        Assert.Equal(2, result.Tracks.Length);
        Assert.Equal(new double[] { .1, .11, .12 }, result.Tracks[0].Observations.Select(p => p.X));
        Assert.Equal(new double[] { .6, .61, .62 }, result.Tracks[1].Observations.Select(p => p.X));
        Assert.Empty(result.Issues);
    }

    [Fact]
    public void ShotCutsMissingFramesAndLowConfidenceNeverReconnectOldTrack()
    {
        var a = new VisualShot(Guid.NewGuid(), new(0, 40));
        var b = new VisualShot(Guid.NewGuid(), new(40, 100));
        var result = ShotFaceTrackBuilder.Build(source, [a, b],
            [new(0, [Box(0, .1)]), new(4, [Box(4, .1)]),
             new(8, [Box(8, .1, .2)]), new(12, [Box(12, .1)]),
             new(24, [Box(24, .1)]), new(40, [Box(40, .1)])],
            "pinned-test", 4, .5, .3);
        Assert.Equal(4, result.Tracks.Length);
        Assert.Equal(2, result.Tracks[0].Observations.Length);
        Assert.Contains(result.Issues, i => i.Kind == FaceTrackIssueKind.NoDetection && i.Pts == 8);
        Assert.Contains(result.Issues, i => i.Kind == FaceTrackIssueKind.FrameGap && i.Pts == 24);
        Assert.Equal(b.Id, result.Tracks[^1].ShotId);
        Assert.Equal(4, result.Tracks.Select(t => t.Id).Distinct().Count());
    }

    [Fact]
    public void CrossingAmbiguityStopsBothTracksRatherThanPickingTheBestBox()
    {
        var shot = new VisualShot(Guid.NewGuid(), new(0, 100));
        var result = ShotFaceTrackBuilder.Build(source, [shot],
            [new(0, [Box(0, .1), Box(0, .3)]), new(4, [Box(4, .2)]),
             new(8, [Box(8, .1), Box(8, .3)])], "pinned-test", 4, .5, .3);
        Assert.Equal(4, result.Tracks.Length);
        Assert.All(result.Tracks, t => Assert.Single(t.Observations));
        Assert.Contains(result.Issues, i => i.Kind == FaceTrackIssueKind.AmbiguousAssociation && i.Pts == 4);
        Assert.DoesNotContain(result.Tracks.SelectMany(t => t.Observations), p => p.Pts == 4);
    }

    [Fact]
    public void DoesNotOpenDistinctTracksFromCompetingOverlappingDetections()
    {
        var shot = new VisualShot(Guid.NewGuid(), new(0, 100));
        var result = ShotFaceTrackBuilder.Build(source, [shot],
            [new(0, [Box(0, .1), Box(0, .11)]), new(4, [Box(4, .1)])],
            "pinned-test", 4, .5, .3);
        Assert.Single(result.Tracks);
        Assert.Equal(4, Assert.Single(result.Tracks[0].Observations).Pts);
        Assert.Contains(result.Issues, i => i.Kind == FaceTrackIssueKind.AmbiguousAssociation && i.Pts == 0);
    }

    [Fact]
    public void RejectsInvalidGeometryAndUnorderedFramePts()
    {
        var shot = new VisualShot(Guid.NewGuid(), new(0, 100));
        Assert.Throws<ArgumentException>(() => ShotFaceTrackBuilder.Build(source, [shot],
            [new(0, [Box(0, .95)])], "pinned-test", 4, .5, .3));
        Assert.Throws<ArgumentException>(() => ShotFaceTrackBuilder.Build(source, [shot],
            [new(0, [new VisualObservation(0, 0, 0, double.Epsilon, double.Epsilon, .9)])],
            "pinned-test", 4, .5, .3));
        Assert.Throws<ArgumentException>(() => ShotFaceTrackBuilder.Build(source, [shot],
            [new(4, [Box(4, .1)]), new(0, [Box(0, .1)])], "pinned-test", 4, .5, .3));
    }

    [Fact]
    public void SourceGapClearsActiveAssociationWithoutBecomingNoDetection()
    {
        var shot = new VisualShot(Guid.NewGuid(), new(0, 100));
        var result = ShotFaceTrackBuilder.Build(source, [shot],
            [new(0, [Box(0, .1)]),
             new(4, [], IsSourceGap: true),
             new(8, [Box(8, .1)]),
             new(12, [])],
            "pinned-test", 4, .5, .3);

        Assert.Equal(2, result.Tracks.Length);
        Assert.Equal(0, result.Tracks[0].Observations[0].Pts);
        Assert.Equal(8, result.Tracks[1].Observations[0].Pts);
        Assert.Contains(result.Issues, issue => issue.Kind == FaceTrackIssueKind.NoSourceFrame && issue.Pts == 4);
        Assert.DoesNotContain(result.Issues, issue => issue.Kind == FaceTrackIssueKind.NoDetection && issue.Pts == 4);
        Assert.Contains(result.Issues, issue => issue.Kind == FaceTrackIssueKind.NoDetection && issue.Pts == 12);
    }

    [Fact]
    public void IdenticalBoxesAtIoUOneTrackAcrossFramesAndRejectSameFrameDuplicates()
    {
        var shot = new VisualShot(Guid.NewGuid(), new(0, 100));
        var tracked = ShotFaceTrackBuilder.Build(source, [shot],
            [new(0, [Box(0, .7)]), new(4, [Box(4, .7)])], "pinned-test", 4, .5, 1.0);
        Assert.Single(tracked.Tracks);
        Assert.Equal(2, tracked.Tracks[0].Observations.Length);
        Assert.Empty(tracked.Issues);

        var duplicated = ShotFaceTrackBuilder.Build(source, [shot],
            [new(0, [Box(0, .7), Box(0, .7)]), new(4, [Box(4, .7)])], "pinned-test", 4, .5, 1.0);
        Assert.Single(duplicated.Tracks);
        Assert.Equal(4, Assert.Single(duplicated.Tracks[0].Observations).Pts);
        Assert.Contains(duplicated.Issues, i => i.Kind == FaceTrackIssueKind.AmbiguousAssociation && i.Pts == 0);
    }
}
