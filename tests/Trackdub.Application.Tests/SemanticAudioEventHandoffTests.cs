using System.Collections.Immutable;
using Trackdub.Application.SemanticPrompts;
using Trackdub.Contracts.Pipeline;
using Trackdub.Contracts.VisualTracking;
using Trackdub.Domain.SemanticPrompts;
using Trackdub.Domain.VisualTracking;

namespace Trackdub.Application.Tests;

public sealed class SemanticAudioEventHandoffTests
{
    private static readonly string SourceHash = new('a', 64);
    private static readonly string AudioHash = new('b', 64);
    private static readonly string FrameHash = new('c', 64);
    private static readonly VisualSourceKey Source = new(Guid.NewGuid(), Guid.NewGuid(), SourceHash,
        0, 1, 16000, 1600, 8 * 16000, 640, 360, 0, 1, 1, "display-v1");
    private static readonly VisualInterval AudioRange = new(1600, 1600 + (8 * 16000));
    private static AudioEventTaggingEvidence Evidence(float speech, float music) => new(SourceHash, AudioHash,
        "mispeech/ced-small", "pinned", 8 * 16000, [.. Enumerable.Range(0, 6)
            .Select(i => new AudioEventScoreWindow(i * 16000, (i + 3) * 16000,
                new Dictionary<string, float> { ["Speech"] = speech, ["Music"] = music, ["Female speech"] = .99f }.ToImmutableDictionary()))]);
    private static VisualSemanticEvidence Frame(long pts) => new(Source, pts, FrameHash, 640, 360,
        [new SemanticDetection("man", 120, 20, 500, 350)], new("florence", "pinned", new string('d', 64)));

    [Fact]
    public void FusesAlignedGenericSpeechAndMusicWithVisiblePersonProposal()
    {
        var audio = Evidence(.7f, .6f);
        var visual = Frame(1600 + (2 * 16000));
        var plan = SemanticAudioEventHandoff.PlanAtFrame(audio, AudioRange, AudioHash, visual);
        Assert.Equal(["speech"], plan.SpeechSuggestions);
        Assert.Equal(["music"], plan.OtherSoundSuggestions);
        var seed = Assert.Single(plan.PersonSeeds);
        var crop = new SemanticTargetCaption(seed, new string('e', 64), "man wearing a grey blazer",
            new("florence", "pinned", new string('f', 64)));
        var proposal = SemanticAudioEventHandoff.DescribeTarget(audio, AudioRange, AudioHash, seed, crop);
        Assert.Equal("man in a grey blazer speaking", proposal.Description);
        Assert.Equal(new VisualInterval(1600 + 16000, 1600 + (7 * 16000)), proposal.AudioSourceRange);
        Assert.Equal(AudioHash, proposal.AudioInputSha256);
        Assert.Equal("mispeech/ced-small", proposal.AudioOrigin?.ModelId);
    }

    [Fact]
    public void NoSpeechOrUnscoredEdgesCannotAuthorizeSpecificSpeakerPrompt()
    {
        var visual = Frame(1600 + 8000);
        var seed = Assert.Single(SemanticAudioEventHandoff.PlanAtFrame(Evidence(.8f, .8f),
            AudioRange, AudioHash, visual).PersonSeeds);
        var crop = new SemanticTargetCaption(seed, new string('e', 64), "man wearing a grey blazer",
            new("florence", "pinned", new string('f', 64)));
        Assert.Equal("speech", SemanticAudioEventHandoff.DescribeTarget(Evidence(.8f, .8f),
            AudioRange, AudioHash, seed, crop).Description);
        var mid = Frame(1600 + (2 * 16000));
        var plan = SemanticAudioEventHandoff.PlanAtFrame(Evidence(.1f, .8f), AudioRange, AudioHash, mid);
        Assert.Empty(plan.SpeechSuggestions);
        Assert.Equal(["music"], plan.OtherSoundSuggestions);
    }

    [Fact]
    public void RejectsMismatchedHashAndMisalignedRange()
    {
        var visual = Frame(1600 + (2 * 16000));
        Assert.Throws<ArgumentException>(() => SemanticAudioEventHandoff.PlanAtFrame(Evidence(.8f, .8f),
            AudioRange, new string('e', 64), visual));
        Assert.Throws<ArgumentException>(() => SemanticAudioEventHandoff.PlanAtFrame(Evidence(.8f, .8f),
            AudioRange with { End = AudioRange.End - 1 }, AudioHash, visual));
    }

    [Fact]
    public void RejectsRationalTimeBaseThatDoesNotMapExactlyToTheSampleClock()
    {
        // 1001/30000 ticks a second: one tick is not exactly one 16 kHz sample.
        var rational = Source with { TimeBaseNumerator = 1001, TimeBaseDenominator = 30000, DurationPts = 8 * 30000 };
        var visual = new VisualSemanticEvidence(rational, 0, FrameHash, 640, 360,
            [new SemanticDetection("man", 120, 20, 500, 350)], new("florence", "pinned", new string('d', 64)));
        Assert.Throws<ArgumentException>(() => SemanticAudioEventHandoff.PlanAtFrame(Evidence(.8f, .8f),
            AudioRange, AudioHash, visual));
    }

    [Fact]
    public void AlignsRationalTimeBaseInwardWhenTheDerivativeMapsExactly()
    {
        // 1/16000 keeps the exact sample mapping but with a non-trivial numerator/denominator pair.
        var rational = Source with { TimeBaseNumerator = 1, TimeBaseDenominator = 16000 };
        var visual = new VisualSemanticEvidence(rational, 1600 + (2 * 16000), FrameHash, 640, 360,
            [new SemanticDetection("man", 120, 20, 500, 350)], new("florence", "pinned", new string('d', 64)));
        var plan = SemanticAudioEventHandoff.PlanAtFrame(Evidence(.7f, .6f), AudioRange, AudioHash, visual);
        Assert.Equal(["speech"], plan.SpeechSuggestions);
        Assert.Equal(["music"], plan.OtherSoundSuggestions);
    }

    [Fact]
    public async Task StageReviewedKeepsTheCropDescriptionOnlyForFullyCoveredIntervals()
    {
        var audio = Evidence(.7f, .6f);
        var visual = Frame(1600 + (2 * 16000));
        var seed = Assert.Single(SemanticAudioEventHandoff.PlanAtFrame(audio, AudioRange, AudioHash, visual).PersonSeeds);
        var crop = new SemanticTargetCaption(seed, new string('e', 64), "man wearing a grey blazer",
            new("florence", "pinned", new string('f', 64)));
        var suggestion = SemanticAudioEventHandoff.DescribeTarget(audio, AudioRange, AudioHash, seed, crop);
        var service = new SemanticSamPromptService(new FakeStager());
        var trackedId = ReviewedTrackId;
        var revisionId = Guid.NewGuid();
        var speakerId = Guid.NewGuid();

        // The aligned audio range covers the request, so the crop-enriched description survives.
        await using (SemanticSamPromptLease lease = await service.StageReviewedAsync(suggestion, trackedId,
            new(Source, revisionId, speakerId, new(1600 + 16000, 1600 + (7 * 16000)), 1600,
                VisualConditioningKind.SegmentationMasks), TestContext.Current.CancellationToken))
        {
            Assert.Equal("man in a grey blazer speaking", lease.Prompt.Text);
            Assert.Single(Assert.IsType<StemSeparationVideoPrompt>(lease.Prompt.Video).Frames);
        }

        // A partially covered interval falls back to the generic speech description.
        await using (SemanticSamPromptLease lease = await service.StageReviewedAsync(suggestion, trackedId,
            new(Source, revisionId, speakerId, new(1600, 1600 + (8 * 16000)), 1600,
                VisualConditioningKind.SegmentationMasks), TestContext.Current.CancellationToken))
        {
            Assert.Equal("speech", lease.Prompt.Text);
        }
    }

    private sealed class FakeStager : IVisualConditioningFrameStager
    {
        public Task<IVisualConditioningFrameLease> StageAsync(
            VisualConditioningStagingRequest request, CancellationToken cancellationToken) =>
            Task.FromResult<IVisualConditioningFrameLease>(new FakeLease(request, ReviewedTrackId));
    }

    private static readonly Guid ReviewedTrackId = Guid.NewGuid();

    private sealed class FakeLease(VisualConditioningStagingRequest request, Guid trackId) : IVisualConditioningFrameLease
    {
        public Guid RevisionId => request.RevisionId;
        public Guid TrackId => trackId;
        public VisualConditioningKind Kind => request.Kind;
        public IReadOnlyList<StagedVisualConditioningFrame> Frames =>
            [new StagedVisualConditioningFrame(request.Range.Start, 0d, "frame.png", new string('a', 64))];

        public StemSeparationVideoPrompt CreateSamTvPrompt() =>
            new([new StemSeparationVideoFrame(0d, "frame.png")]);

        public Task<OverlapRescueTarget> CreateMouthOverlapTargetAsync(CancellationToken cancellationToken) =>
            throw new NotSupportedException();

        public ValueTask DisposeAsync() => ValueTask.CompletedTask;
    }
}
