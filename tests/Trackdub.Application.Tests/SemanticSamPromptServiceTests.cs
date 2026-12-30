using Trackdub.Application.SemanticPrompts;
using Trackdub.Contracts.Pipeline;
using Trackdub.Contracts.VisualTracking;
using Trackdub.Domain.SemanticPrompts;
using Trackdub.Domain.VisualTracking;

namespace Trackdub.Application.Tests;

public sealed class SemanticSamPromptServiceTests
{
    private static readonly VisualSourceKey Source = new(Guid.NewGuid(), Guid.NewGuid(), new string('a', 64),
        0, 1, 90000, 0, 90000, 640, 360, 0, 1, 1, "display-v1");
    private static readonly SemanticEvidenceOrigin Origin = new("test", "r1", new string('b', 64));
    private static readonly SemanticPersonSeed Seed = new(Source, 18000, new string('c', 64),
        "man", .2, .1, .8, .9, Origin)
    { FrameWidth = 640, FrameHeight = 360 };

    [Fact]
    public void ConvertsOnlySameDecodedFrameToSam3Box()
    {
        var box = SemanticSamPromptService.CreateTrackerBox(Seed, Source, 18000, Seed.FrameSha256, 640, 360);
        Assert.Equal(128d, box.Left, 8);
        Assert.Equal(36d, box.Top, 8);
        Assert.Equal(512d, box.Right, 8);
        Assert.Equal(324d, box.Bottom, 8);
        Assert.Throws<ArgumentException>(() => SemanticSamPromptService.CreateTrackerBox(Seed, Source,
            18001, Seed.FrameSha256, 640, 360));
        Assert.Throws<ArgumentException>(() => SemanticSamPromptService.CreateTrackerBox(Seed, Source,
            18000, new string('e', 64), 640, 360));
        Assert.Throws<ArgumentException>(() => SemanticSamPromptService.CreateTrackerBox(Seed, Source, 18000, Seed.FrameSha256, 320, 180));
    }

    [Fact]
    public async Task StagesCombinedPromptOnlyThroughReviewedTrackLease()
    {
        Guid revision = Guid.NewGuid(), speaker = Guid.NewGuid(), track = Guid.NewGuid();
        var stager = new RecordingStager(new TestLease(revision, track, VisualConditioningKind.SegmentationMasks));
        var service = new SemanticSamPromptService(stager);
        var suggestion = new SemanticTargetDescription(Seed, "man in a grey blazer speaking", Origin, Origin)
        { AudioSourceRange = new(0, 45000), AudioInputSha256 = new string('d', 64), CropSha256 = new string('e', 64) };
        var request = new VisualConditioningStagingRequest(Source, revision, speaker, new(0, 45000), 0,
            VisualConditioningKind.SegmentationMasks);
        await using (var staged = await service.StageReviewedAsync(suggestion, track, request,
            TestContext.Current.CancellationToken))
        {
            Assert.Equal("man in a grey blazer speaking", staged.Prompt.Text);
            Assert.NotNull(staged.Prompt.Video);
            Assert.Equal(request, stager.Request);
            Assert.False(stager.Lease.Disposed);
        }
        Assert.True(stager.Lease.Disposed);
    }

    [Fact]
    public async Task RejectsDifferentStagedTrackAndFallsBackWhenAudioDoesNotCoverRegion()
    {
        Guid revision = Guid.NewGuid(), speaker = Guid.NewGuid(), track = Guid.NewGuid();
        var request = new VisualConditioningStagingRequest(Source, revision, speaker, new(0, 45000), 0,
            VisualConditioningKind.SegmentationMasks);
        var suggestion = new SemanticTargetDescription(Seed, "man speaking", Origin, null)
        { AudioSourceRange = new(0, 20000), AudioInputSha256 = new string('d', 64) };
        var other = new RecordingStager(new TestLease(revision, Guid.NewGuid(), VisualConditioningKind.SegmentationMasks));
        await Assert.ThrowsAsync<InvalidOperationException>(() => new SemanticSamPromptService(other)
            .StageReviewedAsync(suggestion, track, request, TestContext.Current.CancellationToken));
        Assert.True(other.Lease.Disposed);
        var stager = new RecordingStager(new TestLease(revision, track, VisualConditioningKind.SegmentationMasks));
        await using var staged = await new SemanticSamPromptService(stager).StageReviewedAsync(suggestion, track,
            request, TestContext.Current.CancellationToken);
        Assert.Equal("speech", staged.Prompt.Text);
    }

    [Fact]
    public async Task RejectsAppearanceDescriptionWithoutBoundCropEvidence()
    {
        Guid revision = Guid.NewGuid(), speaker = Guid.NewGuid(), track = Guid.NewGuid();
        var request = new VisualConditioningStagingRequest(Source, revision, speaker, new(0, 45000), 0,
            VisualConditioningKind.SegmentationMasks);
        var suggestion = new SemanticTargetDescription(Seed, "man in a grey blazer speaking", Origin, null)
        { AudioSourceRange = new(0, 45000), AudioInputSha256 = new string('d', 64) };
        var stager = new RecordingStager(new TestLease(revision, track, VisualConditioningKind.SegmentationMasks));
        await Assert.ThrowsAsync<ArgumentException>(() => new SemanticSamPromptService(stager)
            .StageReviewedAsync(suggestion, track, request, TestContext.Current.CancellationToken));
        Assert.Null(stager.Request);
    }

    private sealed class RecordingStager(TestLease lease) : IVisualConditioningFrameStager
    {
        public TestLease Lease { get; } = lease;
        public VisualConditioningStagingRequest? Request { get; private set; }
        public Task<IVisualConditioningFrameLease> StageAsync(VisualConditioningStagingRequest request,
            CancellationToken cancellationToken)
        {
            Request = request;
            return Task.FromResult<IVisualConditioningFrameLease>(Lease);
        }
    }

    private sealed class TestLease(Guid revisionId, Guid trackId, VisualConditioningKind kind)
        : IVisualConditioningFrameLease
    {
        public Guid RevisionId => revisionId;
        public Guid TrackId => trackId;
        public VisualConditioningKind Kind => kind;
        public IReadOnlyList<StagedVisualConditioningFrame> Frames => [];
        public bool Disposed { get; private set; }
        public StemSeparationVideoPrompt CreateSamTvPrompt() => new([new StemSeparationVideoFrame(0, "verified-frame.f32")]);
        public Task<OverlapRescueTarget> CreateMouthOverlapTargetAsync(CancellationToken cancellationToken) =>
            throw new NotSupportedException();
        public ValueTask DisposeAsync()
        {
            Disposed = true;
            return ValueTask.CompletedTask;
        }
    }
}
