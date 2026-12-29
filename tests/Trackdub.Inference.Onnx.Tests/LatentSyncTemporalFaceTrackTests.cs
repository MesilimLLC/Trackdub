using Trackdub.Contracts.Pipeline;
using Trackdub.Domain.LipSynthesis;
using Trackdub.Inference.Onnx.LipSynthesis;

namespace Trackdub.Inference.Onnx.Tests;

public sealed class LatentSyncTemporalFaceTrackTests
{
    [Fact]
    public void Stable_frontal_track_accepts_masked_mouth_and_rejects_a_box_jump()
    {
        var track = new LatentSyncTemporalFaceTrack();
        float[] mask = new float[256 * 256];
        var mesh = Mesh();
        Assert.True(track.TryAccept(Face(), mesh, 256, mask, out var first, out _));
        Assert.Equal(1, first.IntersectionOverUnion);
        Assert.True(track.TryAccept(Face(2), mesh, 256, mask, out var second, out _));
        Assert.InRange(second.IntersectionOverUnion, 0.9, 1);
        Assert.False(track.TryAccept(Face(300), mesh, 256, mask, out _, out string reason));
        Assert.Equal("Face track discontinuity.", reason);
        Assert.True(track.TryAccept(Face(3), mesh, 256, mask, out _, out _));
    }

    [Fact]
    public void Rejects_unsafe_pose_unstable_or_occluded_mesh_and_unmasked_mouth()
    {
        var track = new LatentSyncTemporalFaceTrack();
        float[] mask = new float[256 * 256];
        var mesh = Mesh();
        Assert.False(track.TryAccept(Face() with { EyeLineRollDegrees = 35 }, mesh, 256, mask, out _, out _));
        Assert.False(track.TryAccept(Face(), mesh with { IsStable = false }, 256, mask, out _, out _));
        Assert.False(track.TryAccept(Face(), mesh with { MouthOccluded = true }, 256, mask, out _, out _));
        Assert.False(track.TryAccept(Face(), mesh, 256, Enumerable.Repeat(1f, mask.Length).ToArray(), out _, out _));
        Assert.False(track.TryAccept(Face() with { Confidence = double.NaN }, mesh, 256, mask, out _, out _));
    }

    [Fact]
    public void Honors_stricter_caller_limits_but_never_relaxes_default_envelope()
    {
        var track = new LatentSyncTemporalFaceTrack();
        float[] mask = new float[256 * 256];
        var mesh = Mesh();
        Assert.False(track.TryAccept(Face(), mesh, 256, mask, out _, out _, new LipSynthesisOptions(.99)));
        Assert.False(track.TryAccept(Face() with { Confidence = .69 }, mesh, 256, mask, out _, out _, new LipSynthesisOptions(.1)));
        Assert.False(track.TryAccept(Face(), mesh, 256, mask, out _, out _, new LipSynthesisOptions(double.NaN)));
    }

    [Theory]
    [InlineData(25d, true)]
    [InlineData(25.0000001, true)]
    [InlineData(24.99999, false)]
    [InlineData(24d, false)]
    [InlineData(double.NaN, false)]
    [InlineData(double.PositiveInfinity, false)]
    public void Frame_rate_accepts_only_finite_canonical_metadata(double rate, bool accepted) =>
        Assert.Equal(accepted, LatentSyncTemporalTurnRunner.IsFixedFrameRate(rate));

    private static FaceDetectionResult Face(double x = 0) => new(true, 0.95, new FaceRegion(x, 0, 100, 100));

    private static FaceLandmarkResult Mesh()
    {
        var points = new (float X, float Y)[478];
        foreach (int i in new[] { 70, 63, 105, 66, 107 }) points[i] = (17.5f, 20.5f);
        foreach (int i in new[] { 336, 296, 334, 293, 300 }) points[i] = (58.5f, 20.5f);
        foreach (int i in new[] { 1, 2, 98, 327 }) points[i] = (38f, 40.5f);
        foreach (int i in new[] { 13, 14, 61, 291 }) points[i] = (38f, 60.5f);
        points[234] = (5, 45);
        points[454] = (75, 45);
        points[152] = (38, 95);
        points[10] = (38, 5);
        return new(true, true, false, points.Length, points, new float[points.Length]);
    }
}
