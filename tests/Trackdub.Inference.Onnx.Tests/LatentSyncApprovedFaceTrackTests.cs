using System.Numerics;
using System.Security.Cryptography;
using Trackdub.Contracts.Pipeline;
using Trackdub.Domain.LipSynthesis;
using Trackdub.Inference.Onnx.FaceAnalysis;
using Trackdub.Inference.Onnx.LipSynthesis;

namespace Trackdub.Inference.Onnx.Tests;

public sealed class LatentSyncApprovedFaceTrackTests
{
    private static FaceDetectionResult Face(double x, double confidence = .95) =>
        new(true, confidence, new FaceRegion(x, 20, 40, 40));

    [Fact]
    public void Matches_the_approved_region_not_largest_confidence_and_rejects_ambiguity()
    {
        var target = Face(40, .77);
        var other = Face(100, .99);
        FaceRegion reference = target.PrimaryFace!;
        Assert.True(LatentSyncApprovedFaceTrack.TryMatch(reference, [other, target], .55, out var selected));
        Assert.Same(target, selected);
        Assert.False(LatentSyncApprovedFaceTrack.TryMatch(reference, [other], .55, out _));
        Assert.False(LatentSyncApprovedFaceTrack.TryMatch(reference, [target, Face(45, .6)], .55, out _));
        Assert.False(LatentSyncApprovedFaceTrack.TryMatch(reference, [Face(40, .69)], .55, out _));
    }

    [Fact]
    public void Anchor_is_bound_to_exact_decoded_frame_and_continuity()
    {
        var frame = new TurnFrame(new byte[200 * 100 * 4], 200, 100);
        var anchor = new LipSynthesisFaceAnchor(.2, .2, .2, .4, Convert.ToHexString(SHA256.HashData(frame.Rgba)));
        var tracker = new LatentSyncApprovedFaceTrack();
        Assert.True(tracker.TrySelect(frame, [Face(40), Face(100)], anchor, out _, out _));
        Assert.True(tracker.TrySelect(frame, [Face(42), Face(100)], anchor, out _, out _));
        Assert.False(tracker.TrySelect(frame, [Face(100)], anchor, out _, out _));
        var cut = new TurnFrame(Enumerable.Repeat((byte)255, frame.Rgba.Length).ToArray(), 200, 100);
        Assert.False(tracker.TrySelect(cut, [Face(42)], anchor, out _, out _));
        Assert.False(new LatentSyncApprovedFaceTrack().TrySelect(cut, [Face(40)], anchor, out _, out _));
        Assert.False(LatentSyncApprovedFaceTrack.TryResolveAnchor(anchor with { X = double.NaN }, frame, out _));
        Assert.False(LatentSyncApprovedFaceTrack.TryResolveAnchor(anchor with { Width = .9 }, frame, out _));
    }

    [Fact]
    public void Another_face_must_not_intersect_any_potentially_changed_mask_pixel()
    {
        var target = Face(40);
        float[] mask = Enumerable.Repeat(1f, 256 * 256).ToArray();
        mask[(40 * 256) + 115] = .99f;
        Assert.False(LatentSyncApprovedFaceTrack.OtherFacesProtected([target, Face(100)], target,
            Matrix3x2.Identity, 256, mask));
        Assert.True(LatentSyncApprovedFaceTrack.OtherFacesProtected([target, Face(180)], target,
            Matrix3x2.Identity, 256, mask));
        Assert.True(LatentSyncApprovedFaceTrack.OtherFacesProtected([target], target,
            Matrix3x2.Identity, 256, mask));
    }
}
