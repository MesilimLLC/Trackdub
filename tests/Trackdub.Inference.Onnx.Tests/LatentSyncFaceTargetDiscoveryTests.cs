using System.Security.Cryptography;
using Trackdub.Contracts.Pipeline;
using Trackdub.Domain.LipSynthesis;
using Trackdub.Domain.Media;
using Trackdub.Domain.Speakers;
using Trackdub.Inference.Onnx.FaceAnalysis;
using Trackdub.Inference.Onnx.LipSynthesis;
using Trackdub.Inference.Runtime.ModelManifest;

namespace Trackdub.Inference.Onnx.Tests;

public sealed class LatentSyncFaceTargetDiscoveryTests
{
    private static FaceDetectionResult Face(double x, double score = .9) =>
        new(true, score, new FaceRegion(x, 20, 30, 30));

    [Fact]
    public void Preview_binds_selectable_faces_to_exact_frame_and_does_not_choose_a_speaker()
    {
        var src = new TurnFrame(new byte[200 * 100 * 4], 200, 100);
        var result = LatentSyncFaceTargetDiscovery.BuildResult(src, [Face(20), Face(100), Face(160, .6)]);
        var frame = Assert.IsType<LipSynthesisFaceTargetFrame>(result.Frame);
        Assert.Null(result.SkipReason);
        Assert.Equal(3, frame.Candidates.Count);
        Assert.NotNull(frame.Candidates[0].SelectableAnchor);
        Assert.NotNull(frame.Candidates[1].SelectableAnchor);
        Assert.Null(frame.Candidates[2].SelectableAnchor);
        Assert.Equal(Convert.ToHexString(SHA256.HashData(src.Rgba)), frame.FirstFrameSha256);
        Assert.True(LatentSyncApprovedFaceTrack.TryResolveAnchor(frame.Candidates[1].SelectableAnchor!, src, out var box));
        Assert.Equal(100, box.X, 8);
        Assert.Equal(20, box.Y, 8);
        Assert.Equal(30, box.Width, 8);
        Assert.Equal(30, box.Height, 8);
        src.Rgba[0] = 1;
        Assert.False(LatentSyncApprovedFaceTrack.TryResolveAnchor(frame.Candidates[1].SelectableAnchor!, src, out _));
    }

    [Fact]
    public void Overlapping_rivals_and_out_of_frame_faces_are_not_selectable()
    {
        var src = new TurnFrame(new byte[200 * 100 * 4], 200, 100);
        var result = LatentSyncFaceTargetDiscovery.BuildResult(src, [Face(20), Face(25), Face(-10)]);
        Assert.NotNull(result.SkipReason);
        Assert.All(result.Frame!.Candidates, c => Assert.Null(c.SelectableAnchor));
        Assert.All(result.Frame.Candidates, c => Assert.InRange(c.NormalizedRegion.X, 0, 1));
    }

    [Fact]
    public async Task Discovery_consumes_one_owned_frame_and_cleans_only_its_scratch()
    {
        var extractor = new FirstFrame();
        var service = new LatentSyncFaceTargetDiscovery(extractor, (frame, ct) =>
            Task.FromResult<IReadOnlyList<FaceDetectionResult>>([Face(20)]));
        var result = await service.DiscoverAsync(new FaceAnalysisRequest("source.mp4",
            TimeSpan.FromSeconds(1.2), TimeSpan.FromSeconds(3.6), null), TestContext.Current.CancellationToken);
        Assert.NotNull(result.Frame);
        Assert.Equal(1, extractor.Count);
        Assert.Equal(25, extractor.Rate);
        Assert.Equal(1.2, extractor.Start);
        Assert.Equal(3.6, extractor.End);
        Assert.False(Directory.Exists(extractor.Output));
    }

    [Fact]
    public async Task Discovery_rejects_oversized_or_mismatched_pixels_without_inference()
    {
        var extractor = new FirstFrame { MetadataHeight = 101 };
        var service = new LatentSyncFaceTargetDiscovery(extractor, (_, _) =>
            throw new InvalidOperationException("Detector must not be called."));
        var result = await service.DiscoverAsync(new FaceAnalysisRequest("source.mp4",
            TimeSpan.Zero, TimeSpan.FromSeconds(1), null), TestContext.Current.CancellationToken);
        Assert.Null(result.Frame);
        Assert.Contains("dimensions", result.SkipReason);
        Assert.False(Directory.Exists(extractor.Output));
    }

    [Fact]
    public void Companion_hash_mismatch_is_rejected_before_face_inference()
    {
        Assert.True(BundledModelManifestRegistry.TryLoadDefault(out var registry, out string? error), error);
        string path = Path.GetTempFileName();
        try
        {
            File.WriteAllBytes(path, [1, 2, 3]);
            Assert.Throws<InvalidDataException>(() => FaceAnalysisModelPaths.RequirePinnedCompanion(registry!,
                FaceAnalysisModelPaths.DetectorModelId, FaceAnalysisModelPaths.DetectorFileName, path));
        }
        finally
        {
            File.Delete(path);
        }
    }

    [Fact]
    public void Run_approval_is_bound_to_source_revision_speaker_and_exact_turn_times()
    {
        Guid project = Guid.NewGuid(), speaker = Guid.NewGuid();
        var source = new MediaAsset(Guid.NewGuid(), project, "source.mp4", "source.mp4", "source-hash", 100,
            DateTimeOffset.UtcNow, "mp4", 10, true, true, DateTimeOffset.UtcNow);
        var turn = SpeakerTurn.Create(project, speaker, 1, 3);
        var anchor = new LipSynthesisFaceAnchor(.1, .1, .2, .2, new string('a', 64));
        var approved = new LipSynthesisApprovedTurn(turn.Id, turn.SpeakerId, turn.StartSeconds, turn.EndSeconds, anchor);
        var selection = new LipSynthesisFaceSelection(source.Id, source.FingerprintSha256, [approved]);
        Assert.Equal(anchor, selection.Resolve(source, [turn])[turn.Id]);
        Assert.Throws<InvalidOperationException>(() => selection.Resolve(source with { FingerprintSha256 = "modified" }, [turn]));
        Assert.Throws<InvalidOperationException>(() => selection.Resolve(source, [turn with { EndSeconds = 3.01 }]));
        Assert.Throws<InvalidOperationException>(() => selection.Resolve(source, [turn with { SpeakerId = Guid.NewGuid() }]));
        Assert.Throws<InvalidOperationException>(() => (selection with { Turns = [approved, approved] }).Resolve(source, [turn]));
        Assert.Throws<InvalidOperationException>(() => selection.Resolve(source, [turn with { HasOverlap = true }]));
        var overlapping = SpeakerTurn.Create(project, Guid.NewGuid(), 2, 4);
        Assert.Throws<InvalidOperationException>(() => selection.Resolve(source, [turn, overlapping]));
    }

    private sealed class FirstFrame : IFixedRateFirstFrameExtractor
    {
        public int MetadataHeight { get; init; } = 100;
        public int Count { get; private set; }
        public int Rate { get; private set; }
        public double Start { get; private set; }
        public double End { get; private set; }
        public string? Output { get; private set; }
        public Task<FrameExtractionResult> ExtractFirstFrameAtRateAsync(string path, double start, double end,
            string output, int rate, CancellationToken ct)
        {
            Count++;
            Rate = rate;
            Start = start;
            End = end;
            Output = output;
            File.WriteAllBytes(Path.Join(output, "frame_000001.rgba"), new byte[200 * 100 * 4]);
            return Task.FromResult(new FrameExtractionResult(output, 200, MetadataHeight, 1, rate));
        }

        public Task<FrameExtractionResult> ExtractTurnFramesAtRateAsync(string p, double a, double b, string o,
            int rate, CancellationToken c) => throw new NotSupportedException();
        public Task<FrameExtractionResult> ExtractTurnFramesAsync(string p, double a, double b, string o,
            CancellationToken c) => throw new NotSupportedException();
    }
}
