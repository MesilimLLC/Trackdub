using Trackdub.Application.Transcripts;
using Trackdub.Domain.Speakers;
using Trackdub.Domain.Transcript;
using Trackdub.Domain.VisualTracking;

namespace Trackdub.Application.Tests;

public sealed class EnrolledOverlapRescueTests
{
    [Fact]
    public void Enrollment_excludes_mixed_flagged_short_low_confidence_and_conflicting_turns()
    {
        Guid project = Guid.NewGuid(), speaker = Guid.NewGuid(), other = Guid.NewGuid();
        SpeakerTurn Turn(double start, double end) => SpeakerTurn.Create(project, speaker, start, end, 0.95);
        var clean = Turn(30, 33) with { Confidence = 0.85 };
        var conflict = new TranscriptSegment(Guid.NewGuid(), Guid.NewGuid(), 0, 22, 23, "test", other,
            speakerAssignmentOrigin: SpeakerAssignmentOrigin.Manual);
        SpeakerTurn[] invalid = [Turn(0, 4), Turn(3, 4) with { SpeakerId = other }, Turn(4, 7) with { HasOverlap = true },
            Turn(8, 12), Turn(13, 15), Turn(15, 20) with { Confidence = null }, Turn(21, 25), Turn(26, 29) with { Confidence = 0.4 }];
        SpeakerTurn? Pick(SpeakerTurn[] turns) =>
            EnrolledOverlapRescue.SelectEnrollment(turns, [conflict], project, speaker, new(11, 12), 33);
        Assert.Null(Pick(invalid));
        Assert.Equal(clean, Pick([.. invalid, clean]));
    }

    [Fact]
    public void Track_requires_confirmed_identity_and_unambiguous_activity_on_source_clock()
    {
        Guid speaker = Guid.NewGuid(), track = Guid.NewGuid(), shot = Guid.NewGuid();
        var range = new VisualInterval(110, 130);
        var source = new VisualSourceKey(Guid.NewGuid(), Guid.NewGuid(), new string('a', 64), 0, 1, 10, 100, 30, 640, 480, 0, 1, 1, "test");
        var map = new VisualMap(source, [new(shot, range)], [new(track, shot, "face", "v1", [new(110, 0, 0, .2, .2, .9)])],
            [new(speaker, track, range, BindingStatus.Confirmed)], [new(speaker, track, range, ActivityStatus.Visible)]);
        Guid? Find(VisualMap m) => EnrolledOverlapRescue.ConfirmedTrack(m, speaker, new(1, 3));
        Assert.Equal(track, Find(map));
        Assert.Null(Find(map with { Bindings = [map.Bindings[0] with { Status = BindingStatus.Proposed }] }));
        Assert.Null(Find(map with { Activity = [.. map.Activity, new(speaker, null, range, ActivityStatus.OffScreen)] }));
        Assert.Null(Find(map with { Activity = [] }));
    }
}
