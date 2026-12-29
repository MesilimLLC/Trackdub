using Trackdub.Domain.VisualTracking;

namespace Trackdub.Domain.Tests;

public sealed class VisualMapTests
{
    private readonly VisualSourceKey source = new(Guid.NewGuid(), Guid.NewGuid(), new string('a', 64),
        1, 1, 90000, -9000, 900000, 1920, 1080, 90, 4, 3, "rotated-v1");

    [Fact]
    public void Pts_conversion_rounds_inwards_at_frame_boundaries()
    {
        Assert.Equal(0, source.FirstFrameAtOrAfter(-9000, 25));
        Assert.Equal(1, source.FirstFrameAtOrAfter(-5400, 25));
        Assert.Equal(2, source.FirstFrameAtOrAfter(-5399, 25));
        Assert.Equal(1920, source.SampleOffset(-5399, 48000));
        Assert.Throws<ArgumentOutOfRangeException>(() => source.SampleOffset(-9001, 48000));
        Assert.Throws<ArgumentOutOfRangeException>(() => source.SampleOffset(891000, 48000));
        Assert.Throws<ArgumentOutOfRangeException>(() => source.FirstFrameAtOrAfter(891000, 25));
        Assert.Throws<ArgumentOutOfRangeException>(() => source.FirstFrameAtOrAfter(891001, 25));
    }

    [Fact]
    public void CoveringSampleRangeAcceptsExclusiveSourceEndAndRoundsOutward()
    {
        Assert.Equal(new VisualSourceUnitRange(0, 480000), source.SampleRangeCovering(new(-9000, 891000), 48000));
        Assert.Equal(new VisualSourceUnitRange(0, 2), source.SampleRangeCovering(new(-8999, -8997), 48000));
        Assert.Throws<ArgumentOutOfRangeException>(() => source.SampleRangeCovering(new(-9001, 10), 48000));
        Assert.Throws<ArgumentOutOfRangeException>(() => source.SampleRangeCovering(new(890999, 891001), 48000));
        Assert.Throws<ArgumentOutOfRangeException>(() => source.SampleRangeCovering(new(0, 0), 48000));
        Assert.Throws<ArgumentOutOfRangeException>(() => source.SampleRangeCovering(new(-9000, 0), 0));
    }

    [Fact]
    public void ContainedFramesDoNotExtendRepairBeyondEitherBoundary()
    {
        Assert.Equal(new VisualSourceUnitRange(0, 250), source.ContainedFrameRange(new(-9000, 891000), 25));
        Assert.Equal(new VisualSourceUnitRange(1, 2), source.ContainedFrameRange(new(-8999, -1799), 25));
        Assert.Equal(0, source.ContainedFrameRange(new(-8999, -8998), 25).Count);
        Assert.Throws<ArgumentOutOfRangeException>(() => source.ContainedFrameRange(new(-9000, 891001), 25));
    }
    [Fact]
    public void Review_is_an_explicit_identity_edit_and_never_creates_activity()
    {
        var shot = new VisualShot(Guid.NewGuid(), new(0, 100));
        var track = new VisualTrack(Guid.NewGuid(), shot.Id, "face", "test", [new(10, 0, 0, 1, 1, 1)]);
        var link = new SpeakerVisualBinding(Guid.NewGuid(), track.Id, shot.Range, BindingStatus.Proposed);
        var other = link with { SpeakerId = Guid.NewGuid() };
        var map = new VisualMap(source, [shot], [track], [link, other], []);
        var reviewed = map.ReviewBinding(0, BindingStatus.Confirmed);
        Assert.Equal(BindingStatus.Proposed, map.Bindings[0].Status);
        Assert.Equal(BindingStatus.Confirmed, reviewed.Bindings[0].Status);
        Assert.Empty(reviewed.Activity);
        Assert.Throws<InvalidOperationException>(() => reviewed.ReviewBinding(1, BindingStatus.Confirmed));
        Assert.Throws<InvalidOperationException>(() => reviewed.ReviewBinding(0, BindingStatus.Rejected));
        Assert.Equal(BindingStatus.Rejected, reviewed.ReviewBinding(1, BindingStatus.Rejected).Bindings[1].Status);
        Assert.Throws<ArgumentOutOfRangeException>(() => map.ReviewBinding(-1, BindingStatus.Confirmed));
        Assert.Throws<ArgumentOutOfRangeException>(() => map.ReviewBinding(0, BindingStatus.Stale));
        var rejected = map with { Bindings = [link, link with { Status = BindingStatus.Rejected }] };
        Assert.Throws<InvalidOperationException>(() => rejected.ReviewBinding(0, BindingStatus.Confirmed));
    }

    [Fact]
    public void Multiple_shots_can_share_a_speaker_but_cannot_borrow_observations_or_identity()
    {
        var first = new VisualShot(Guid.NewGuid(), new(0, 100));
        var second = new VisualShot(Guid.NewGuid(), new(100, 200));
        var point = new VisualObservation(0, 0, 0, 1, 1, 1);
        var a = new VisualTrack(Guid.NewGuid(), first.Id, "face", "manual", [point]);
        var b = new VisualTrack(Guid.NewGuid(), second.Id, "face", "manual", [point with { Pts = 100 }]);
        var binding = new SpeakerVisualBinding(Guid.NewGuid(), a.Id, first.Range, BindingStatus.Confirmed);
        var map = new VisualMap(source, [first, second], [a, b],
            [binding, binding with { TrackId = b.Id, Range = second.Range }], []);
        map.Validate();
        Assert.Single(map.ReferencedSpeakers());
        Assert.Throws<ArgumentException>(() => (map with { Bindings = [binding with { Range = new(0, 101) }] }).Validate());
        Assert.Throws<ArgumentException>(() => (map with { Bindings = [binding, binding with { SpeakerId = Guid.NewGuid() }] }).Validate());
        Assert.Throws<ArgumentException>(() => (map with { Tracks = [a with { Observations = [point with { Pts = 100 }] }, b] }).Validate());
        Assert.Throws<ArgumentException>(() => (map with { Tracks = [a with { Observations = [point with { X = double.NaN }] }, b] }).Validate());
    }
    [Fact]
    public void ConditioningReferencesAreScopedAndCannotCoverExplicitGaps()
    {
        var shot = new VisualShot(Guid.NewGuid(), new(0, 100));
        var track = new VisualTrack(Guid.NewGuid(), shot.Id, "face", "manual", [new(0, 0, 0, 1, 1, 1)]);
        var artifact = new VisualConditioningArtifact(VisualConditioningKind.MouthFrames, track.Id, null,
            new(0, 50), new string('A', 64), 12, "extractor-v1", "gray-96-v1", null);
        var gap = new VisualConditioningGap(artifact.Kind, track.Id, null, new(50, 100), VisualConditioningGapReason.Occluded);
        var map = new VisualMap(source, [shot], [track], [], [])
        {
            ConditioningArtifacts = [artifact],
            ConditioningGaps = [gap]
        };
        map.Validate();
        Assert.Equal($"artifacts/visual-conditioning/sha256/{new string('a', 64)}.bin", artifact.RelativePath);
        Assert.Throws<ArgumentException>(() => (map with { ConditioningGaps = [gap with { Range = new(49, 100) }] }).Validate());
        Assert.Throws<ArgumentException>(() => (map with { ConditioningArtifacts = [artifact with { Range = new(0, 101) }] }).Validate());
        Assert.Throws<ArgumentException>(() => (map with { ConditioningArtifacts = [artifact with { TrackId = Guid.NewGuid() }] }).Validate());
        Assert.Throws<ArgumentException>(() => (map with { ConditioningArtifacts = [artifact with { Sha256 = "../escape" }] }).Validate());
        Assert.Throws<ArgumentException>(() => (map with { ConditioningArtifacts = [artifact with { ModelSha256 = "unknown" }] }).Validate());
        Assert.Throws<ArgumentException>(() => (map with
        {
            ConditioningArtifacts = [artifact, artifact with { Range = new(50, 100), ByteCount = 13 }],
            ConditioningGaps = []
        }).Validate());
        (map with
        {
            ConditioningArtifacts = [artifact, artifact with { Range = new(50, 100) }],
            ConditioningGaps = []
        }).Validate();
        var speaker = Guid.NewGuid();
        var enrollment = artifact with { Kind = VisualConditioningKind.SpeakerEnrollment, TrackId = null, SpeakerId = speaker };
        var enrolled = map with { ConditioningArtifacts = [enrollment] };
        enrolled.Validate();
        Assert.Equal(speaker, Assert.Single(enrolled.ReferencedSpeakers()));
    }
}
