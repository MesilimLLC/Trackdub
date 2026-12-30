using Trackdub.Application.SemanticPrompts;
using Trackdub.Contracts.Pipeline;
using Trackdub.Domain.VisualTracking;

namespace Trackdub.Application.Tests;

public sealed class SemanticTemporalAnchorTests
{
    private static readonly Guid Speaker = Guid.NewGuid();
    private static readonly string Hash = new('a', 64);
    private static readonly VisualSourceKey Source = new(Guid.NewGuid(), Guid.NewGuid(), Hash, 0, 1, 1000, 100, 10000, 640, 360, 0, 1, 1, "display-v1");
    private static VisualMapRevision Revision(params ActiveSpeakerSpan[] activity) =>
        new(Guid.NewGuid(), null, DateTimeOffset.UtcNow, new(Source, [], [], [], [.. activity]));

    [Fact]
    public void AudioClockAdapterUsesPersistedTurnsAndVadWithoutAssumingVideoFrameRate()
    {
        var revision = Revision(new ActiveSpeakerSpan(Speaker, null, new(600, 4600), ActivityStatus.OffScreen));
        var evidence = new SemanticAnchorAudioClockEvidence(revision.Id, Source, Speaker, new(100, 10100),
            Hash, 480000, Hash, Hash,
            [new(Guid.NewGuid(), Source.ProjectId, Speaker, 1, 4, .98)],
            [new(0, 2, 5)]);
        var span = Assert.Single(SemanticTemporalAnchorPlanner.PlanFromAudioClock(revision, evidence).Spans);
        Assert.Equal(96000, span.StartSample48Khz);
        Assert.Equal(192000, span.EndSample48Khz);
        Assert.Throws<ArgumentException>(() => SemanticTemporalAnchorPlanner.PlanFromAudioClock(revision,
            evidence with { RevisionId = Guid.NewGuid() }));
    }

    [Fact]
    public void OffscreenSpeakerNeedsIndependentSpeechAndIdentityEvidence()
    {
        var revision = Revision(new ActiveSpeakerSpan(Speaker, null, new(600, 4600), ActivityStatus.OffScreen));
        var result = SemanticTemporalAnchorPlanner.Plan(revision, Source, Speaker, new(100, 10100), Hash, 480000,
            [new(Speaker, new(1100, 4100), false, Hash)],
            [new(2100, 5100)]);
        var span = Assert.Single(result.Spans);
        Assert.Equal(96000, span.StartSample48Khz);
        Assert.Equal(192000, span.EndSample48Khz);
        Assert.Equal(StemSeparationAnchorKind.Include, span.Kind);
    }

    [Fact]
    public void UncertainActivityDoesNotBecomePositiveOrNegative()
    {
        var result = SemanticTemporalAnchorPlanner.Plan(Revision(new ActiveSpeakerSpan(Speaker, null, new(100, 10100), ActivityStatus.Uncertain)),
            Source, Speaker, new(100, 10100), Hash, 480000, [new(Speaker, new(100, 10100), false, Hash)], [new(100, 10100)]);
        Assert.Empty(result.Spans);
    }

    [Fact]
    public void AdjacentConfirmedBindingsCoverTheSpan()
    {
        var shot = new VisualShot(Guid.NewGuid(), new(1000, 9000));
        var track = new VisualTrack(Guid.NewGuid(), shot.Id, "face", "test", [new(1000, 0, 0, 1, 1, 1)]);
        var revision = new VisualMapRevision(Guid.NewGuid(), null, DateTimeOffset.UtcNow,
            new(Source, [shot], [track],
                [new(Speaker, track.Id, new(1000, 5000), BindingStatus.Confirmed),
                 new(Speaker, track.Id, new(5000, 9000), BindingStatus.Confirmed)],
                [new(Speaker, track.Id, new(1000, 9000), ActivityStatus.Visible)]));
        var result = SemanticTemporalAnchorPlanner.Plan(revision, Source, Speaker, new(100, 10100), Hash, 480000,
            [new(Speaker, new(1000, 9000), false, Hash)],
            [new(1000, 9000)]);
        var span = Assert.Single(result.Spans);
        Assert.Equal(43200, span.StartSample48Khz);
        Assert.Equal(427200, span.EndSample48Khz);
    }

    [Fact]
    public void ResumeFingerprintChangesWithSpanBounds()
    {
        var first = new StemSeparationPrompt("speech", Temporal: new(Hash, 480000, [new(0, 96000, StemSeparationAnchorKind.Include)]));
        var second = first with { Temporal = first.Temporal! with { Spans = [new(0, 48000, StemSeparationAnchorKind.Include)] } };
        Assert.NotEqual(Trackdub.Application.Transcripts.StemSeparationResumeIdentity.Capture(first, TestContext.Current.CancellationToken),
            Trackdub.Application.Transcripts.StemSeparationResumeIdentity.Capture(second, TestContext.Current.CancellationToken));
    }
}
