using Trackdub.Application.Transcripts;
using Trackdub.Contracts.Pipeline;
using Trackdub.Domain.Speakers;
using Trackdub.Domain.VisualTracking;
using Trackdub.TestDoubles;

namespace Trackdub.Application.Tests;

public sealed class ShotFaceTrackerTests
{
    [Theory]
    [InlineData(false, false, 1)]
    [InlineData(true, false, 0)]
    [InlineData(false, true, 0)]
    public async Task Only_unambiguous_motion_can_propose_a_binding(bool overlap, bool still, int expected)
    {
        var source = new VisualSourceKey(Guid.NewGuid(), Guid.NewGuid(), new string('a', 64), 0, 1, 10, 100, 10, 20, 20, 0, 1, 1, "test");
        var tracker = new ShotFaceTracker(new Discovery(still), new FakeFileFingerprintService(new(source.Sha256, 1, DateTimeOffset.UtcNow)));
        var turn = SpeakerTurn.Create(source.ProjectId, Guid.NewGuid(), 0, 1, hasOverlap: overlap);
        var map = await tracker.AnalyzeAsync("test", source, new(Guid.NewGuid(), new(100, 110)),
            [turn], TestContext.Current.CancellationToken);
        Assert.Equal(5, Assert.Single(map.Tracks).Observations.Length);
        Assert.Equal(expected, map.Bindings.Length);
        Assert.All(map.Bindings, b => Assert.Equal(BindingStatus.Proposed, b.Status));
        Assert.All(map.Activity, a => Assert.Equal(ActivityStatus.Uncertain, a.Status));
    }

    private sealed class Discovery(bool still) : ILipSynthesisFaceTargetDiscovery
    {
        public Task<LipSynthesisFaceTargetDiscoveryResult> DiscoverAsync(FaceAnalysisRequest request, CancellationToken cancellationToken)
        {
            byte[] pixels = new byte[20 * 20 * 4];
            if (!still && Math.Abs(request.Start.TotalMilliseconds % 400d) < 1e-9)
            {
                Array.Fill(pixels, (byte)200, 14 * 80, 80);
            }

            return Task.FromResult(new LipSynthesisFaceTargetDiscoveryResult(
                new(20, 20, pixels, "test", [new(new(0, 0, 1, 1), .95, null)]), null));
        }
    }
}
