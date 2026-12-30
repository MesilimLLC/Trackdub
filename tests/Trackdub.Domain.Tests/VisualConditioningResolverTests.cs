using Trackdub.Domain.VisualTracking;

namespace Trackdub.Domain.Tests;

public sealed class VisualConditioningResolverTests
{
    private readonly Guid speaker = Guid.NewGuid();
    private readonly Guid track = Guid.NewGuid();
    private readonly Guid shot = Guid.NewGuid();
    private readonly VisualSourceKey source = new(Guid.NewGuid(), Guid.NewGuid(), new string('a', 64),
        0, 1, 90000, 0, 90000, 1920, 1080, 0, 1, 1, "display-v1");

    private VisualMap Map() => new(
        source, [new VisualShot(shot, new(0, 90000))],
        [new VisualTrack(track, shot, "face", "test", [new VisualObservation(0, 0, 0, .2, .2, 1)])],
        [new SpeakerVisualBinding(speaker, track, new(0, 90000), BindingStatus.Confirmed)],
        [new ActiveSpeakerSpan(speaker, track, new(0, 45000), ActivityStatus.Visible),
         new ActiveSpeakerSpan(speaker, track, new(45000, 90000), ActivityStatus.Overlap)])
    {
        ConditioningArtifacts =
        [
            new(VisualConditioningKind.MouthFrames, track, null, new(0, 45000), new string('b',64), 1, "test", "gray-96", null),
            new(VisualConditioningKind.MouthFrames, track, null, new(45000, 90000), new string('c',64), 2, "test", "gray-96", null)
        ]
    };

    private VisualConditioningSelection Resolve(VisualMap map, VisualInterval? range = null,
        VisualSourceKey? expected = null, VisualConditioningKind kind = VisualConditioningKind.MouthFrames) =>
        VisualConditioningResolver.SelectVisual(new(Guid.NewGuid(), null, DateTimeOffset.UtcNow, map),
            expected ?? source, speaker, range ?? new(0, 90000), kind);

    [Fact]
    public void RequiresContinuousConfirmedIdentityActivityAndConditioning()
    {
        var map = Map();
        var result = Resolve(map);
        Assert.Equal(VisualConditioningSelectionStatus.EvidenceSelected, result.Status);
        Assert.Equal(track, result.TrackId);
        Assert.Equal(2, result.Artifacts.Length);
        Assert.Single(Resolve(map, new(45000, 90000)).Artifacts);
        Assert.Equal(VisualConditioningSelectionStatus.SourceMismatch,
            Resolve(map, expected: source with { Sha256 = new string('d', 64) }).Status);
        Assert.Throws<ArgumentException>(() => VisualConditioningResolver.SelectVisual(
            new(Guid.NewGuid(), null, DateTimeOffset.UtcNow, map),
            source with { Sha256 = new string('d', 64) }, Guid.Empty, new(0, 90000), VisualConditioningKind.MouthFrames));
        Assert.Throws<ArgumentException>(() => Resolve(map, expected: source with { TimeBaseNumerator = 0 }));
        Assert.Equal(VisualConditioningSelectionStatus.MissingBinding,
            Resolve(map with { Bindings = [map.Bindings[0] with { Status = BindingStatus.Proposed }] }).Status);
        Assert.Equal(VisualConditioningSelectionStatus.MissingActivity,
            Resolve(map with { Activity = [map.Activity[0]] }).Status);
        Assert.Equal(VisualConditioningSelectionStatus.UnsupportedKind,
            Resolve(map, kind: VisualConditioningKind.SpeakerEnrollment).Status);
    }

    [Fact]
    public void RejectsGapsAndDoesNotBorrowNearbyConditioning()
    {
        var map = Map();
        var missing = map with { ConditioningArtifacts = [map.ConditioningArtifacts[0]] };
        Assert.Equal(VisualConditioningSelectionStatus.IncompleteCoverage, Resolve(missing).Status);
        var explicitGap = missing with
        {
            ConditioningGaps = [new(VisualConditioningKind.MouthFrames, track, null,
                new(45000, 90000), VisualConditioningGapReason.Occluded)]
        };
        Assert.Equal(VisualConditioningSelectionStatus.ExplicitGap, Resolve(explicitGap).Status);
        Assert.Empty(Resolve(explicitGap).Artifacts);
        Assert.Equal(VisualConditioningSelectionStatus.EvidenceSelected, Resolve(explicitGap, new(0, 45000)).Status);
    }

    [Fact]
    public void RefusesAmbiguousSpeakerOrCompetingActivity()
    {
        var map = Map();
        var other = Guid.NewGuid();
        var twoTracks = map with
        {
            Tracks = [.. map.Tracks, map.Tracks[0] with { Id = other }],
            Bindings = [.. map.Bindings, map.Bindings[0] with { TrackId = other }]
        };
        Assert.Equal(VisualConditioningSelectionStatus.AmbiguousIdentity, Resolve(twoTracks).Status);
        var conflicting = map with
        {
            Activity = [.. map.Activity, new(speaker, null, new(0, 45000), ActivityStatus.OffScreen)]
        };
        Assert.Equal(VisualConditioningSelectionStatus.AmbiguousIdentity, Resolve(conflicting).Status);
        var unknownTrackSpeaker = map with
        {
            Activity = [.. map.Activity, new(null, track, new(0, 45000), ActivityStatus.Uncertain)]
        };
        Assert.Equal(VisualConditioningSelectionStatus.AmbiguousIdentity, Resolve(unknownTrackSpeaker).Status);
    }
}
