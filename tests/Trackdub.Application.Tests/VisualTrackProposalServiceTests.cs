using System.Collections.Immutable;
using Trackdub.Application.VisualTracking;
using Trackdub.Contracts.VisualTracking;
using Trackdub.Domain.VisualTracking;

namespace Trackdub.Application.Tests;

public sealed class VisualTrackProposalServiceTests
{
    private readonly VisualSourceKey source = new(Guid.NewGuid(), Guid.NewGuid(), new string('a', 64),
        0, 1, 100, 0, 100, 640, 480, 0, 1, 1, "test");
    private static readonly CancellationToken Token = CancellationToken.None;

    [Fact]
    public async Task SameInputIsDeterministicAndUnchangedRerunDoesNotPublish()
    {
        var shot = new VisualShot(Guid.NewGuid(), new(0, 100));
        var maps = new Maps(Map(shot));
        var service = new VisualTrackProposalService(maps);
        var batch = Batch(source, shot, maps.Current.Id, Frames(Box(0, .1), Box(4, .11), Box(8, .12)), publish: true);

        var first = await service.ProposeAsync(batch, Token);
        Assert.True(first.Changed);
        Assert.NotNull(first.PublishedRevision);
        Assert.Equal(1, maps.Publications);
        var track = Assert.Single(first.ProposedMap.Tracks);
        Assert.NotNull(track.Proposal);
        Assert.Equal(VisualTrackProposalHashing.TrackId(track.Proposal!.FamilyKey,
            track.Proposal.TrackEvidenceSha256), track.Id);
        Assert.All(track.Proposal!.FamilyKey, c => Assert.True(char.IsAsciiHexDigitLower(c)));
        Assert.Equal([0, 4, 8], track.Observations.Select(point => point.Pts));

        var second = await service.ProposeAsync(batch with
        {
            BaseRevisionId = first.PublishedRevision!.Id,
        }, Token);
        var existingTrack = Assert.Single(first.ProposedMap.Tracks);
        var rerunTrack = Assert.Single(second.ProposedMap.Tracks);
        Assert.Equal(existingTrack.Proposal, rerunTrack.Proposal);
        Assert.Equal(existingTrack.Observations, rerunTrack.Observations);
        Assert.Equal(existingTrack, rerunTrack);
        Assert.False(second.Changed);
        Assert.Null(second.PublishedRevision);
        Assert.Equal(1, maps.Publications);
        Assert.Equal(track.Id, Assert.Single(second.ProposedMap.Tracks).Id);
    }

    [Fact]
    public async Task ChangedEvidenceReplacesOnlyUnreferencedProposals()
    {
        var shot = new VisualShot(Guid.NewGuid(), new(0, 100));
        var maps = new Maps(Map(shot));
        var service = new VisualTrackProposalService(maps);
        var first = await service.ProposeAsync(Batch(source, shot, maps.Current.Id,
            Frames(Box(0, .1), Box(4, .11)), publish: true), Token);
        var old = Assert.Single(first.ProposedMap.Tracks);

        var changed = await service.ProposeAsync(Batch(source, shot, first.PublishedRevision!.Id,
            Frames(Box(0, .6), Box(4, .61)), publish: true), Token);

        Assert.True(changed.Changed);
        var replacement = Assert.Single(changed.ProposedMap.Tracks);
        Assert.NotEqual(old.Id, replacement.Id);
        Assert.DoesNotContain(changed.ProposedMap.Tracks, track => track.Id == old.Id);
    }

    [Fact]
    public async Task ReferencedAndManualTracksArePreserved()
    {
        var shot = new VisualShot(Guid.NewGuid(), new(0, 100));
        var maps = new Maps(Map(shot));
        var service = new VisualTrackProposalService(maps);
        var first = await service.ProposeAsync(Batch(source, shot, maps.Current.Id,
            Frames(Box(0, .1)), publish: true), Token);
        var referenced = Assert.Single(first.ProposedMap.Tracks);
        var speaker = Guid.NewGuid();
        var manual = new VisualTrack(Guid.NewGuid(), shot.Id, "manual-face", "manual",
            [new VisualObservation(4, .7, .2, .2, .2, .9)]);
        var withReferences = first.PublishedRevision!.Map with
        {
            Tracks = first.PublishedRevision.Map.Tracks.Add(manual),
            Bindings = [new SpeakerVisualBinding(speaker, referenced.Id, shot.Range, BindingStatus.Confirmed)],
            Activity = [new ActiveSpeakerSpan(speaker, referenced.Id, shot.Range, ActivityStatus.Visible)],
        };
        maps.Current = new(Guid.NewGuid(), first.PublishedRevision.Id, DateTimeOffset.UtcNow, withReferences);

        var result = await service.ProposeAsync(Batch(source, shot, maps.Current.Id,
            Frames(Box(0, .6)), publish: true), Token);

        Assert.True(result.Changed);
        Assert.Contains(result.ProposedMap.Tracks, track => track.Id == referenced.Id);
        Assert.Contains(result.ProposedMap.Tracks, track => track.Id == manual.Id && track.Proposal is null);
        Assert.Contains(result.ProposedMap.Tracks, track => track.Id != referenced.Id && track.Id != manual.Id);
    }

    [Fact]
    public async Task ProtectedHistoricalProposalDoesNotMakeUnchangedRerunsPublish()
    {
        var shot = new VisualShot(Guid.NewGuid(), new(0, 100));
        var maps = new Maps(Map(shot));
        var service = new VisualTrackProposalService(maps);
        var first = await service.ProposeAsync(Batch(source, shot, maps.Current.Id,
            Frames(Box(0, .1)), publish: true), Token);
        var referenced = Assert.Single(first.ProposedMap.Tracks);
        var speaker = Guid.NewGuid();
        maps.Current = new(Guid.NewGuid(), first.PublishedRevision!.Id, DateTimeOffset.UtcNow,
            first.PublishedRevision.Map with
            {
                Bindings = [new SpeakerVisualBinding(speaker, referenced.Id, shot.Range, BindingStatus.Confirmed)],
            });

        var changed = await service.ProposeAsync(Batch(source, shot, maps.Current.Id,
            Frames(Box(0, .6)), publish: true), Token);
        Assert.True(changed.Changed);
        Assert.Equal(2, changed.ProposedMap.Tracks.Length);
        Assert.Contains(changed.ProposedMap.Tracks, track => track.Id == referenced.Id);
        int publications = maps.Publications;

        var rerun = await service.ProposeAsync(Batch(source, shot, changed.PublishedRevision!.Id,
            Frames(Box(0, .6)), publish: true), Token);

        Assert.False(rerun.Changed);
        Assert.Null(rerun.PublishedRevision);
        Assert.Equal(publications, maps.Publications);
        Assert.Equal(changed.ProposedMap.Tracks.Select(track => track.Id).Order(),
            rerun.ProposedMap.Tracks.Select(track => track.Id).Order());
    }

    [Fact]
    public async Task SourceGapClearsAssociationAndIssuesAreRemapped()
    {
        var shot = new VisualShot(Guid.NewGuid(), new(0, 100));
        var maps = new Maps(Map(shot));
        var service = new VisualTrackProposalService(maps);
        var frames = new VisualFaceFrame[]
        {
            new(0, [Box(0, .1)]),
            new(4, [], IsSourceGap: true),
            new(8, [Box(8, .1)]),
            new(12, [Box(12, .6)]),
            new(16, [Box(16, .6)]),
        };
        var result = await service.ProposeAsync(Batch(source, shot, maps.Current.Id, frames, publish: false), Token);

        Assert.Equal(3, result.ProposedMap.Tracks.Length);
        Assert.Contains(result.Issues, issue => issue.Kind == FaceTrackIssueKind.NoSourceFrame && issue.Pts == 4);
        Assert.DoesNotContain(result.Issues, issue => issue.Kind == FaceTrackIssueKind.NoDetection && issue.Pts == 4);
        var lost = Assert.Single(result.Issues, issue => issue.Kind == FaceTrackIssueKind.TrackLost);
        Assert.Contains(result.ProposedMap.Tracks, track => track.Id == lost.TrackId);
    }

    [Fact]
    public async Task ConflictWithProtectedTrackPublishesNothing()
    {
        var shot = new VisualShot(Guid.NewGuid(), new(0, 100));
        var manual = new VisualTrack(Guid.NewGuid(), shot.Id, "manual-face", "manual",
            [new VisualObservation(0, .1, .2, .2, .2, .9)]);
        var map = Map(shot) with { Tracks = [manual] };
        var maps = new Maps(map);
        var service = new VisualTrackProposalService(maps);

        var result = await service.ProposeAsync(Batch(source, shot, maps.Current.Id,
            Frames(Box(0, .1)), publish: true), Token);

        Assert.False(result.Changed);
        Assert.Null(result.PublishedRevision);
        Assert.NotEmpty(result.Conflicts);
        Assert.Equal(0, maps.Publications);
    }

    [Fact]
    public async Task ChangedRecipeReplacesUnreferencedPriorFamily()
    {
        var shot = new VisualShot(Guid.NewGuid(), new(0, 100));
        var maps = new Maps(Map(shot));
        var service = new VisualTrackProposalService(maps);
        var first = await service.ProposeAsync(Batch(source, shot, maps.Current.Id,
            Frames(Box(0, .1)), publish: true, recipe: "recipe-a"), Token);
        var old = Assert.Single(first.ProposedMap.Tracks);

        var changed = await service.ProposeAsync(Batch(source, shot, first.PublishedRevision!.Id,
            Frames(Box(0, .1)), publish: true, recipe: "recipe-b"), Token);

        Assert.True(changed.Changed);
        Assert.Empty(changed.Conflicts);
        var replacement = Assert.Single(changed.ProposedMap.Tracks);
        Assert.NotEqual(old.Id, replacement.Id);
        Assert.Equal("recipe-b", replacement.Proposal!.DetectorRecipeVersion);
    }

    [Fact]
    public async Task UnchangedCurrentFamilyStillRemovesUnreferencedPriorFamily()
    {
        var shot = new VisualShot(Guid.NewGuid(), new(0, 100));
        var maps = new Maps(Map(shot));
        var service = new VisualTrackProposalService(maps);
        var first = await service.ProposeAsync(Batch(source, shot, maps.Current.Id,
            Frames(Box(0, .1)), publish: true, recipe: "recipe-a"), Token);
        var old = Assert.Single(first.ProposedMap.Tracks);
        var current = await service.ProposeAsync(Batch(source, shot, first.PublishedRevision!.Id,
            Frames(Box(0, .1)), publish: true, recipe: "recipe-b"), Token);
        var currentTrack = Assert.Single(current.ProposedMap.Tracks);
        maps.Current = new(Guid.NewGuid(), current.PublishedRevision!.Id, DateTimeOffset.UtcNow,
            current.PublishedRevision.Map with
            {
                Tracks = current.PublishedRevision.Map.Tracks.Add(old),
            });

        var rerun = await service.ProposeAsync(Batch(source, shot, maps.Current.Id,
            Frames(Box(0, .1)), publish: true, recipe: "recipe-b"), Token);

        Assert.True(rerun.Changed);
        Assert.Empty(rerun.Conflicts);
        Assert.Equal(currentTrack.Id, Assert.Single(rerun.ProposedMap.Tracks).Id);
    }

    [Fact]
    public async Task RecipeVersionChangesDeterministicIdentity()
    {
        var shot = new VisualShot(Guid.NewGuid(), new(0, 100));
        var maps = new Maps(Map(shot));
        var service = new VisualTrackProposalService(maps);
        var frames = Frames(Box(0, .1));
        var first = await service.ProposeAsync(Batch(source, shot, maps.Current.Id, frames,
            publish: false, recipe: "recipe-v1"), Token);
        var second = await service.ProposeAsync(Batch(source, shot, maps.Current.Id, frames,
            publish: false, recipe: "recipe-v2"), Token);

        Assert.NotEqual(Assert.Single(first.ProposedMap.Tracks).Id,
            Assert.Single(second.ProposedMap.Tracks).Id);
        Assert.NotEqual(Assert.Single(first.Families).FamilyKey, Assert.Single(second.Families).FamilyKey);
    }

    [Fact]
    public async Task TargetFrameCountRerunIgnoresUnusedSampleFpsAndChangePublishesNewFamily()
    {
        var shot = new VisualShot(Guid.NewGuid(), new(0, 100));
        var maps = new Maps(Map(shot));
        var service = new VisualTrackProposalService(maps);
        var frames = Frames(Box(0, .1), Box(4, .11));
        var fourAt4Fps = new FaceTrackSamplingPolicy(4, 4, .5, .3, 100, TargetFramesPerShot: 4);

        var first = await service.ProposeAsync(
            Batch(source, shot, maps.Current.Id, frames, publish: true, policy: fourAt4Fps), Token);
        Assert.True(first.Changed);
        Assert.NotNull(first.PublishedRevision);

        var rerunDifferentFps = await service.ProposeAsync(
            Batch(source, shot, first.PublishedRevision!.Id, frames, publish: true,
                policy: fourAt4Fps with { SampleFps = 25 }), Token);
        Assert.False(rerunDifferentFps.Changed);
        Assert.Null(rerunDifferentFps.PublishedRevision);
        Assert.Equal(1, maps.Publications);

        var changedTarget = await service.ProposeAsync(
            Batch(source, shot, first.PublishedRevision.Id, frames, publish: true,
                policy: fourAt4Fps with { TargetFramesPerShot = 8 }), Token);
        Assert.True(changedTarget.Changed);
        Assert.NotEqual(Assert.Single(first.Families).FamilyKey,
            Assert.Single(changedTarget.Families).FamilyKey);
    }

    private VisualMap Map(VisualShot shot) => new(source, [shot], [], [], []);

    private static VisualObservation Box(long pts, double x) => new(pts, x, .2, .2, .2, .9);

    private static VisualFaceFrame[] Frames(params VisualObservation[] observations) =>
        observations.Select(observation => new VisualFaceFrame(observation.Pts, [observation])).ToArray();

    private static VisualTrackProposalBatch Batch(VisualSourceKey source, VisualShot shot,
        Guid revisionId, IReadOnlyList<VisualFaceFrame> frames, bool publish, string recipe = "recipe-v1",
        FaceTrackSamplingPolicy? policy = null)
    {
        var candidates = new SourceFaceCandidates(source, "provider-v1", [.. frames],
            "detector-model", "detector-revision", new string('b', 64), recipe);
        return new(source, revisionId, policy ?? new FaceTrackSamplingPolicy(4, 4, .5, .3, 100),
            [new VisualTrackProposalShot(shot, new string('c', 64), candidates)], publish);
    }

    private sealed class Maps(VisualMap map) : IVisualMapRepository
    {
        public VisualMapRevision Current { get; set; } = new(Guid.NewGuid(), null, DateTimeOffset.UtcNow, map);
        public int Publications { get; private set; }

        public Task<Guid?> GetCurrentIdAsync(Guid projectId, Guid assetId, CancellationToken cancellationToken) =>
            Task.FromResult<Guid?>(Current.Id);

        public Task<VisualMapRevision?> ReadAsync(Guid projectId, Guid assetId,
            Guid? revisionId, CancellationToken cancellationToken) =>
            Task.FromResult<VisualMapRevision?>(revisionId == Current.Id ? Current : null);

        public Task<VisualMapRevision> PublishAsync(VisualMap replacement, Guid? expectedParent,
            CancellationToken cancellationToken)
        {
            if (expectedParent != Current.Id)
            {
                throw new InvalidOperationException("Stale revision.");
            }
            replacement.Validate();
            Publications++;
            Current = new(Guid.NewGuid(), Current.Id, DateTimeOffset.UtcNow, replacement);
            return Task.FromResult(Current);
        }
    }
}
