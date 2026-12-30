using System.Collections.Immutable;
using System.Security.Cryptography;
using Trackdub.Application.SemanticPrompts;
using Trackdub.Contracts.Pipeline;
using Trackdub.Contracts.SemanticPrompts;
using Trackdub.Contracts.VisualTracking;
using Trackdub.Domain.SemanticPrompts;
using Trackdub.Domain.VisualTracking;

namespace Trackdub.Application.Tests;

public sealed class NativeSemanticSamPromptServiceTests
{
    private static readonly string H = new('a', 64);
    private static readonly VisualSourceKey Source = new(Guid.NewGuid(), Guid.NewGuid(), H,
        0, 1, 16000, 0, 128000, 4, 4, 0, 1, 1, "exact-test-rgba");
    private static readonly VisualInterval Derivative = new(0, 128000);
    private static readonly VisualInterval Region = new(16000, 112000);
    private static readonly Guid Speaker = Guid.NewGuid(), Track = Guid.NewGuid(), Shot = Guid.NewGuid(), RevisionId = Guid.NewGuid();
    private static readonly SourceRgbaFrame Frame = new(32000, 4, 4, new byte[64]);
    private static readonly float[] Pcm = new float[128000];
    private static string Hash(byte[] data) => Convert.ToHexString(SHA256.HashData(data));
    private static readonly string FrameHash = Hash(Frame.Pixels), AudioHash = Hash(new byte[Pcm.Length * sizeof(float)]);
    private static readonly SemanticEvidenceOrigin Origin = new("florence", "r1", new string('b', 64));

    private static VisualMapRevision Revision(BindingStatus status = BindingStatus.Confirmed) =>
        new(RevisionId, null, DateTimeOffset.UnixEpoch, new VisualMap(Source,
            [new(Shot, Derivative)],
            [new(Track, Shot, "face", "test", [new(Frame.Pts, .35, .2, .25, .25, .9)])],
            [new(Speaker, Track, Region, status)],
            [new(Speaker, Track, Region, ActivityStatus.Visible)]));
    private static VisualConditioningStagingRequest Request => new(Source, RevisionId, Speaker, Region, Region.Start,
        VisualConditioningKind.SegmentationMasks);

    [Fact]
    public async Task InvokesBothModelsInOrderAndStagesExistingReviewedMasks()
    {
        List<string> calls = [];
        var stager = new TestStager(calls);
        var service = new NativeSemanticSamPromptService(new Audio(calls), new Visual(calls), new(stager));
        await using (var result = await service.StageAsync(Revision(), Track, Request, Frame, FrameHash, Derivative,
            Pcm, AudioHash, TestContext.Current.CancellationToken))
        {
            Assert.Equal(new[] { "ced", "florence-od", "florence-crop", "stage" }, calls);
            Assert.Empty(result.FallbackReasons);
            Assert.Equal("man in a grey blazer speaking", result.Prompt.Text);
            Assert.NotNull(result.Prompt.Video);
            Assert.Null(result.Prompt.Temporal);
            Assert.NotNull(result.Target);
            Assert.False(stager.Disposed);
        }
        Assert.True(stager.Disposed);
    }

    [Fact]
    public async Task ModelAbsenceUsesOnlyGenericSpeechAndPreviouslyReviewedMaskLease()
    {
        List<string> calls = [];
        var stager = new TestStager(calls);
        var service = new NativeSemanticSamPromptService(new Audio(calls, missing: true), new Visual(calls, missing: true), new(stager));
        await using var result = await service.StageAsync(Revision(), Track, Request, Frame, FrameHash, Derivative,
            Pcm, AudioHash, TestContext.Current.CancellationToken);
        Assert.Equal(new[] { "ced", "florence-od", "stage" }, calls);
        Assert.Equal("speech", result.Prompt.Text);
        Assert.NotNull(result.Prompt.Video);
        Assert.Null(result.Prompt.Temporal);
        Assert.Null(result.Target);
        Assert.Contains("ced-unavailable-or-failed", result.FallbackReasons);
        Assert.Contains("florence-objects-unavailable-or-failed", result.FallbackReasons);
    }

    [Fact]
    public async Task InputMismatchOrUnreviewedBindingFailsBeforeAnyModelOrStaging()
    {
        List<string> calls = [];
        var service = new NativeSemanticSamPromptService(new Audio(calls), new Visual(calls), new(new TestStager(calls)));
        await Assert.ThrowsAsync<ArgumentException>(() => service.StageAsync(Revision(), Track, Request, Frame,
            new string('c', 64), Derivative, Pcm, AudioHash, TestContext.Current.CancellationToken));
        await Assert.ThrowsAsync<ArgumentException>(() => service.StageAsync(Revision(), Track, Request, Frame,
            FrameHash, Derivative, Pcm, new string('c', 64), TestContext.Current.CancellationToken));
        await Assert.ThrowsAsync<ArgumentException>(() => service.StageAsync(Revision(BindingStatus.Proposed), Track, Request,
            Frame, FrameHash, Derivative, Pcm, AudioHash, TestContext.Current.CancellationToken));
        Assert.Empty(calls);
    }

    [Fact]
    public async Task AmbiguousProposalNeverCaptionsOrInfersSpeaker()
    {
        List<string> calls = [];
        var service = new NativeSemanticSamPromptService(new Audio(calls), new Visual(calls, ambiguous: true),
            new(new TestStager(calls)));
        await using var result = await service.StageAsync(Revision(), Track, Request, Frame, FrameHash, Derivative,
            Pcm, AudioHash, TestContext.Current.CancellationToken);
        Assert.Equal(new[] { "ced", "florence-od", "stage" }, calls);
        Assert.Equal("speech", result.Prompt.Text);
        Assert.Contains("no-unique-person-proposal-for-reviewed-observation", result.FallbackReasons);
    }

    [Fact]
    public async Task CandidateContainingAnotherObservedTrackAbstains()
    {
        List<string> calls = [];
        var revision = Revision();
        revision = revision with
        {
            Map = revision.Map with
            {
                Tracks = revision.Map.Tracks.Add(new(Guid.NewGuid(), Shot, "face", "test",
                    [new(Frame.Pts, .55, .2, .15, .2, .95)]))
            }
        };
        var service = new NativeSemanticSamPromptService(new Audio(calls), new Visual(calls), new(new TestStager(calls)));
        await using var result = await service.StageAsync(revision, Track, Request, Frame, FrameHash, Derivative,
            Pcm, AudioHash, TestContext.Current.CancellationToken);
        Assert.Equal(new[] { "ced", "florence-od", "stage" }, calls);
        Assert.Equal("speech", result.Prompt.Text);
        Assert.Contains("no-unique-person-proposal-for-reviewed-observation", result.FallbackReasons);
    }

    [Fact]
    public async Task CedFailureSkipsCropCaptioningAndStagesGenericSpeech()
    {
        List<string> calls = [];
        var stager = new TestStager(calls);
        var service = new NativeSemanticSamPromptService(new Audio(calls, missing: true), new Visual(calls), new(stager));
        await using var result = await service.StageAsync(Revision(), Track, Request, Frame, FrameHash, Derivative,
            Pcm, AudioHash, TestContext.Current.CancellationToken);
        Assert.Equal(new[] { "ced", "florence-od", "stage" }, calls);
        Assert.DoesNotContain("florence-crop", calls);
        Assert.Equal("speech", result.Prompt.Text);
        Assert.Contains("ced-unavailable-or-failed", result.FallbackReasons);
        Assert.DoesNotContain("florence-crop-unavailable-or-failed", result.FallbackReasons);
    }

    private sealed class Audio(List<string> calls, bool missing = false) : IAudioEventTagger
    {
        public Task<AudioEventTaggingEvidence> TagAsync(string sourceSha256, ReadOnlyMemory<float> pcm, CancellationToken cancellationToken)
        {
            calls.Add("ced");
            if (missing) throw new InvalidOperationException("Missing test model.");
            Assert.Equal(H, sourceSha256);
            Assert.Equal(Pcm.Length, pcm.Length);
            return Task.FromResult(new AudioEventTaggingEvidence(sourceSha256, AudioHash, "mispeech/ced-small", "test", pcm.Length,
                [.. Enumerable.Range(0, 6).Select(i => new AudioEventScoreWindow(i * 16000, (i + 3) * 16000,
                    new Dictionary<string, float> { ["Speech"] = .8f, ["Music"] = .1f }.ToImmutableDictionary()))]));
        }
    }

    private sealed class Visual(List<string> calls, bool missing = false, bool ambiguous = false) : IVisualSemanticAnalyzer
    {
        public Task<VisualSemanticEvidence> DetectObjectsAsync(VisualSourceKey source, SourceRgbaFrame frame,
            string frameSha256, CancellationToken cancellationToken)
        {
            calls.Add("florence-od");
            if (missing) throw new InvalidOperationException("Missing test model.");
            Assert.Equal(Source, source);
            Assert.Equal(FrameHash, frameSha256);
            ImmutableArray<SemanticDetection> boxes = ambiguous ? [new("man", 0, 0, 3, 4), new("woman", 1, 0, 4, 4)]
                : [new("man", 1, 0, 3, 4)];
            return Task.FromResult(new VisualSemanticEvidence(source, frame.Pts, frameSha256, frame.Width, frame.Height, boxes, Origin));
        }
        public Task<SemanticTargetCaption> CaptionTargetAsync(SemanticPersonSeed seed, SourceRgbaFrame frame, CancellationToken cancellationToken)
        {
            calls.Add("florence-crop");
            Assert.Equal("man", seed.Label);
            Assert.Equal(Frame.Pts, frame.Pts);
            return Task.FromResult(new SemanticTargetCaption(seed, Hash(new byte[32]), "man wearing a grey blazer", Origin));
        }
    }

    private sealed class TestStager(List<string> calls) : IVisualConditioningFrameStager
    {
        public bool Disposed { get; private set; }
        public Task<IVisualConditioningFrameLease> StageAsync(VisualConditioningStagingRequest request, CancellationToken cancellationToken)
        {
            calls.Add("stage");
            Assert.Equal(Request, request);
            return Task.FromResult<IVisualConditioningFrameLease>(new Lease(this));
        }
        private sealed class Lease(TestStager owner) : IVisualConditioningFrameLease
        {
            public Guid RevisionId => NativeSemanticSamPromptServiceTests.RevisionId;
            public Guid TrackId => Track;
            public VisualConditioningKind Kind => VisualConditioningKind.SegmentationMasks;
            public IReadOnlyList<StagedVisualConditioningFrame> Frames => [new(Region.Start, 0, "verified-mask.bin", H)];
            public StemSeparationVideoPrompt CreateSamTvPrompt() => new([new StemSeparationVideoFrame(0, "verified-mask.bin")]);
            public Task<OverlapRescueTarget> CreateMouthOverlapTargetAsync(CancellationToken cancellationToken) => throw new NotSupportedException();
            public ValueTask DisposeAsync() { owner.Disposed = true; return ValueTask.CompletedTask; }
        }
    }
}
