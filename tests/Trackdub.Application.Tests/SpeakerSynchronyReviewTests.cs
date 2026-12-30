using System.Security.Cryptography;
using Trackdub.Application.VisualTracking;
using Trackdub.Contracts.VisualTracking;
using Trackdub.Domain.VisualTracking;

namespace Trackdub.Application.Tests;

public sealed class SpeakerSynchronyReviewTests
{
    private static readonly Guid Track = Guid.NewGuid();
    private static readonly VisualSourceKey Source = new(Guid.NewGuid(), Guid.NewGuid(), new string('a', 64),
        0, 1, 25, 0, 101, 640, 360, 0, 1, 1, "test");
    private static readonly VisualShot Shot = new(Guid.NewGuid(), new(0, 101));
    private static readonly VisualFrameGridPlan Plan = VisualFrameGridPlan.Build(Source, Shot, new(0, 100),
        25, 0, Enumerable.Range(0, 101).Select(i => (long)i).ToArray());
    private static readonly VisualMapRevision Revision = new(Guid.NewGuid(), null, DateTimeOffset.UnixEpoch,
        new(Source, [Shot], [new(Track, Shot.Id, "face", "test",
            [.. Enumerable.Range(0, 101).Select(i => new VisualObservation(i, 0, 0, .3, .3, .9))])], [], []));
    private static readonly SourceSpeakerActivity Turn = new(Guid.NewGuid(), Plan.Range, false, new string('b', 64));
    private static readonly TrackSpeakingEvidence Speaking = new(Track, Plan.Range, .95, "visual", new string('c', 64));
    private static readonly double[] Movement = new Random(123).GetItems<double>([.03, .08, .19, .32], 100);

    private static SpeakerEnrollment Enrollment()
    {
        float[] pcm = [.. Movement.SelectMany(v => Enumerable.Repeat((float)(v * v), 640))];
        var bytes = pcm.SelectMany(v => BitConverter.IsLittleEndian ? BitConverter.GetBytes(v) :
            BitConverter.GetBytes(v).Reverse().ToArray()).ToArray();
        return new(Source, Revision.Id, Turn, .9, pcm, Convert.ToHexStringLower(SHA256.HashData(bytes)));
    }

    private sealed class Provider : ITrackedMouthCropProvider
    {
        public Func<TrackedMouthCrop, TrackedMouthCrop> Change { get; init; } = c => c;
        public bool Called { get; private set; }

        public Task<TrackedMouthCropBatch> ExtractAsync(VisualMap map, Guid trackId, VisualInterval range,
            IAsyncEnumerable<SourceRgbaFrame> frames, CancellationToken cancellationToken) =>
            throw new NotSupportedException();

        public Task<TrackedMouthCropBatch> ExtractMappedAsync(VisualMap map, Guid trackId, VisualFrameGridPlan plan,
            IAsyncEnumerable<SourceRgbaFrame> frames, CancellationToken cancellationToken)
        {
            Called = true;
            return Task.FromResult(new TrackedMouthCropBatch(map.Source, trackId, "mesh", "96",
                [.. plan.Cells.Select((cell, i) => Change(new TrackedMouthCrop(cell.TargetRange,
                    TrackedMouthCropStatus.Ready, new byte[96 * 96], cell.SourcePts) { Aperture = Movement[i] }))], plan));
        }
    }

    private static Task<SynchronyReview> Run(Provider provider, SpeakerEnrollment enrollment,
        SourceSpeakerActivity[]? audio = null, TrackSpeakingEvidence[]? visual = null) =>
        new SpeakerSynchronyReview(provider).ReviewAsync(Revision, Plan, enrollment, audio ?? [Turn],
            visual ?? [Speaking], AsyncEnumerable.Empty<SourceRgbaFrame>(), TestContext.Current.CancellationToken);

    [Fact]
    public async Task ReturnsOnlyReviewableProposalWithMappedCropsAndEvidence()
    {
        var enrollment = Enrollment();
        var result = await Run(new(), enrollment);
        var binding = Assert.IsType<SpeakerVisualProposal>(result.Proposal).Binding;
        Assert.Equal(BindingStatus.Proposed, binding.Status);
        Assert.Equal(Track, binding.TrackId);
        Assert.Equal(Turn.SpeakerId, binding.SpeakerId);
        Assert.Contains(enrollment.PcmSha256, binding.AssociationEvidence!.AudioEvidenceSha256);
        Assert.Equal(100, result.Conditioning!.Frames.Length);
        Assert.Empty(Revision.Map.Bindings);
        (Revision.Map with { Bindings = [binding] }).Validate();
    }

    [Fact]
    public async Task RejectsUntrustedOrMissingEvidenceBeforeInference()
    {
        var e = Enrollment();
        Provider p = new();
        Assert.Null((await Run(p, e, visual: [])).Proposal);
        Assert.Null((await Run(p, e, [Turn, Turn with { SpeakerId = Guid.NewGuid() }])).Proposal);
        Assert.Null((await Run(p, e, [Turn, Turn with { HasOverlap = true }])).Proposal);
        Assert.Null((await Run(p, e with { Confidence = double.NaN })).Proposal);
        await Assert.ThrowsAsync<ArgumentException>(() => Run(p, e with { RevisionId = Guid.NewGuid() }));
        await Assert.ThrowsAsync<ArgumentException>(() => Run(p, e with { Source = Source with { StreamIndex = 1 } }));
        await Assert.ThrowsAsync<InvalidDataException>(() => Run(p, e with { PcmSha256 = new string('0', 64) }));
        Assert.False(p.Called);
    }

    [Fact]
    public async Task RejectsGapsStaticMouthAndShiftedObservations()
    {
        var e = Enrollment();
        var gap = await Run(new() { Change = c => c.Range.Start == 45 ? c with { Aperture = null } : c }, e);
        Assert.Equal("ConditioningGap", gap.Outcome);
        Assert.Null(gap.Conditioning);
        Assert.Null((await Run(new() { Change = c => c with { Aperture = .1 } }, e)).Proposal);
        await Assert.ThrowsAsync<InvalidDataException>(() =>
            Run(new() { Change = c => c with { SourceObservationPts = 50 } }, e));
    }
}
