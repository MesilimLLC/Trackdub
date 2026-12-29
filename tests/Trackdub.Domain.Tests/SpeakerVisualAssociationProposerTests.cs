using Trackdub.Domain.VisualTracking;

namespace Trackdub.Domain.Tests;

public sealed class SpeakerVisualAssociationProposerTests
{
    private readonly VisualSourceKey source = new(Guid.NewGuid(), Guid.NewGuid(), new string('a', 64),
        0, 1, 100, 0, 100, 1920, 1080, 0, 1, 1, "test");
    private readonly Guid shot = Guid.NewGuid();
    private readonly Guid a = Guid.NewGuid();
    private readonly Guid b = Guid.NewGuid();
    private readonly Guid speaker1 = Guid.NewGuid();
    private readonly Guid speaker2 = Guid.NewGuid();
    private readonly string hash = new('b', 64);

    private VisualMap Map() => new(source, [new VisualShot(shot, new(0, 100))],
        [new VisualTrack(a,shot,"face","test",[new(0,0,0,.2,.2,.9),new(99,0,0,.2,.2,.9)]),
         new VisualTrack(b,shot,"face","test",[new(0,.5,0,.2,.2,.9),new(99,.5,0,.2,.2,.9)])], [], []);
    private SourceSpeakerActivity Audio(Guid speaker, long start, long end, bool overlap = false) => new(speaker, new(start, end), overlap, hash);
    private TrackSpeakingEvidence Visual(Guid track, long start, long end, double confidence = .9) =>
        new(track, new(start, end), confidence, "independent-test", hash);

    [Fact]
    public void ProposesOnlyIsolatedSimultaneousAudioAndVisualEvidence()
    {
        var map = Map();
        var result = SpeakerVisualAssociationProposer.Propose(map, source,
            [Audio(speaker1, 0, 50), Audio(speaker2, 50, 90)],
            [Visual(a, 0, 50), Visual(b, 50, 90)], 10, .8, .8);
        Assert.Equal(2, result.Proposals.Length);
        Assert.Contains(result.Proposals, p => p.Binding.SpeakerId == speaker1 && p.Binding.TrackId == a && p.Binding.Range == new VisualInterval(0, 50));
        Assert.All(result.Proposals, p => Assert.Equal(BindingStatus.Proposed, p.Binding.Status));
        Assert.All(result.Proposals, p => Assert.Single(p.VisualEvidenceSha256));
        Assert.Empty(map.Bindings);
        Assert.Empty(map.Activity);
        var proposed = map with { Bindings = [.. result.Proposals.Select(p => p.Binding)] };
        proposed.Validate();
        var reviewed = proposed.ReviewBinding(0, BindingStatus.Confirmed);
        Assert.Equal(proposed.Bindings[0].AssociationEvidence, reviewed.Bindings[0].AssociationEvidence);
        Assert.Equal("independent-test", Assert.Single(reviewed.Bindings[0].AssociationEvidence!.VisualProducerVersions));
    }

    [Fact]
    public void NormalizesAndDeduplicatesMixedCaseEvidenceHashes()
    {
        var map = Map();
        var result = SpeakerVisualAssociationProposer.Propose(map, source,
            [Audio(speaker1, 0, 30), Audio(speaker1, 0, 30) with { EvidenceSha256 = hash.ToUpperInvariant() }],
            [Visual(a, 0, 30) with { EvidenceSha256 = hash.ToUpperInvariant() }], 10, .8, .8);
        var proposal = Assert.Single(result.Proposals);
        Assert.Equal(hash, Assert.Single(proposal.AudioEvidenceSha256));
        Assert.Equal(hash, Assert.Single(proposal.VisualEvidenceSha256));
        Assert.Throws<ArgumentException>(() => (map with
        {
            Bindings = [proposal.Binding with
            {
                AssociationEvidence=proposal.Binding.AssociationEvidence! with { AudioEvidenceSha256=[hash.ToUpperInvariant()] }
            }]
        }).Validate());
    }

    [Fact]
    public void VisibleFacesAloneAndOverlapCannotEstablishIdentity()
    {
        var map = Map();
        Assert.Empty(SpeakerVisualAssociationProposer.Propose(map, source, [Audio(speaker1, 0, 90)], [], 10, .8, .8).Proposals);
        Assert.Empty(SpeakerVisualAssociationProposer.Propose(map, source, [Audio(speaker1, 0, 90, true)], [Visual(a, 0, 90)], 10, .8, .8).Proposals);
        Assert.Empty(SpeakerVisualAssociationProposer.Propose(map, source, [Audio(speaker1, 0, 90), Audio(speaker2, 0, 90)], [Visual(a, 0, 90)], 10, .8, .8).Proposals);
        Assert.Empty(SpeakerVisualAssociationProposer.Propose(map, source, [Audio(speaker1, 0, 90)], [Visual(a, 0, 90), Visual(b, 0, 90)], 10, .8, .8).Proposals);
    }

    [Fact]
    public void CompetingSpeakersCannotAssignTheSameTrackAndGapsAreNotFilled()
    {
        var map = Map();
        var ambiguous = SpeakerVisualAssociationProposer.Propose(map, source,
            [Audio(speaker1, 0, 40), Audio(speaker2, 40, 80)], [Visual(a, 0, 80)], 10, .8, .8);
        Assert.Empty(ambiguous.Proposals);
        Assert.Contains(ambiguous.Diagnostics, d => d.TrackId == a && d.Outcome == VisualAssociationOutcome.Ambiguous);
        var gaps = SpeakerVisualAssociationProposer.Propose(map, source,
            [Audio(speaker1, 0, 80)], [Visual(a, 0, 20), Visual(a, 40, 80)], 10, .8, .8);
        Assert.Equal(new VisualInterval[] { new(0, 20), new(40, 80) }, gaps.Proposals.Select(p => p.Binding.Range));
    }

    [Fact]
    public void NeverOverwritesReviewedDecisionAndRejectsOutOfTrackEvidence()
    {
        var map = Map() with { Bindings = [new(speaker2, a, new(0, 90), BindingStatus.Confirmed)] };
        var result = SpeakerVisualAssociationProposer.Propose(map, source,
            [Audio(speaker1, 0, 90)], [Visual(a, 0, 90)], 10, .8, .8);
        Assert.Empty(result.Proposals);
        Assert.Contains(result.Diagnostics, d => d.TrackId == a && d.Outcome == VisualAssociationOutcome.ExistingDecision);
        Assert.Throws<ArgumentException>(() => SpeakerVisualAssociationProposer.Propose(map, source,
            [Audio(speaker1, 0, 100)], [Visual(a, 0, 100)], 10, .8, .8));
    }
}
