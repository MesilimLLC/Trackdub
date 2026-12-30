using System.Security.Cryptography;
using Trackdub.Contracts.VisualTracking;
using Trackdub.Domain.SemanticPrompts;
using Trackdub.Domain.VisualTracking;
using Trackdub.Inference.Onnx.Florence;
using Trackdub.Inference.Runtime.ModelManifest;

namespace Trackdub.Inference.Onnx.Tests;

public sealed class FlorenceVisualAnalyzerTests
{
    private static VisualSourceKey Source(int width = 2, int height = 2) =>
        new(Guid.NewGuid(), Guid.NewGuid(), new string('a', 64), 0, 1, 1000, 0, 10000, width, height, 0, 1, 1, "test-rgba");
    private static string Hash(byte[] values) => Convert.ToHexString(SHA256.HashData(values));

    [Fact]
    public void SnapshotChecksExactGeometryAndFingerprint()
    {
        byte[] rgba = new byte[16]; rgba[0] = 255;
        var frame = new SourceRgbaFrame(2000, 2, 2, rgba);
        var source = Source();
        string digest = Hash(rgba);
        byte[] copy = FlorenceImageEvidence.Snapshot(source, frame, digest);
        rgba[0] = 0;
        Assert.Equal(255, copy[0]);
        Assert.Throws<InvalidDataException>(() => FlorenceImageEvidence.Snapshot(source, frame, digest));
        Assert.Throws<ArgumentException>(() => FlorenceImageEvidence.Snapshot(source, frame with { Width = 1 }, Hash(rgba)));
        Assert.Throws<ArgumentOutOfRangeException>(() => FlorenceImageEvidence.Snapshot(source, frame with { Pts = 10000 }, Hash(rgba)));
    }

    [Fact]
    public void CropBindsSeedAndOriginalFrameAndCopiesExactPixels()
    {
        byte[] rgba = Enumerable.Range(0, 16).Select(i => (byte)i).ToArray();
        var source = Source();
        var frame = new SourceRgbaFrame(2000, 2, 2, rgba);
        var seed = new SemanticPersonSeed(source, frame.Pts, Hash(rgba), "person", .5, .5, 1, 1,
            new("fixture", "revision", new string('b', 64)))
        { FrameWidth = 2, FrameHeight = 2 };
        var crop = FlorenceImageEvidence.Crop(seed, frame, FlorenceImageEvidence.Snapshot(source, frame, seed.FrameSha256));
        Assert.Equal(1, crop.Width);
        Assert.Equal(1, crop.Height);
        Assert.Equal(new byte[] { 12, 13, 14, 15 }, crop.Rgba);
        Assert.Throws<ArgumentException>(() => FlorenceImageEvidence.Crop(seed, frame with { Pts = 2001 }, rgba));
    }

    [Fact]
    public void PreprocessingHasCorrectRgbChannelOrderAndCancellation()
    {
        float[] result = FlorenceImageEvidence.Preprocess([255, 0, 128, 255], 1, 1, CancellationToken.None);
        Assert.Equal(3 * 768 * 768, result.Length);
        Assert.Equal((float)((1 - .485) / .229), result[0], 5);
        Assert.Equal((float)((0 - .456) / .224), result[768 * 768], 5);
        Assert.Equal((float)(((128d / 255) - .406) / .225), result[2 * 768 * 768], 5);
        int plane = FlorenceImageEvidence.ImageSize * FlorenceImageEvidence.ImageSize;
        for (int channel = 0; channel < 3; channel++)
        {
            Assert.Equal(result[channel * plane], result[(channel * plane) + (plane / 2)]);
            Assert.Equal(result[channel * plane], result[((channel + 1) * plane) - 1]);
        }
        Assert.Throws<OperationCanceledException>(() => FlorenceImageEvidence.Preprocess([0, 0, 0, 255], 1, 1, new CancellationToken(true)));
    }

    [Fact]
    public void PreprocessingDownsamplesAlternatingColumnsWithAntialiasedBicubic()
    {
        // 3072 alternating black/white columns at 4x downsampling must average to grey (~128),
        // not sample only one color as unscaled cubic taps would.
        const int width = 3072, height = 2;
        byte[] rgba = new byte[width * height * 4];
        for (int y = 0; y < height; y++)
        {
            for (int x = 0; x < width; x += 2)
            {
                int i = ((y * width) + x) * 4;
                rgba[i] = 255;
                rgba[i + 3] = 255;
            }
        }
        float[] result = FlorenceImageEvidence.Preprocess(rgba, width, height, CancellationToken.None);
        float grey = (float)(((128d / 255) - .485) / .229);
        Assert.Equal(grey, result[(384 * FlorenceImageEvidence.ImageSize) + 384], .01f);
        Assert.Equal(grey, result[(100 * FlorenceImageEvidence.ImageSize) + 100], .01f);
    }

    [Fact]
    public void ObjectsUseOriginalFrameCoordinatesAndIgnoreDegenerateBoxes()
    {
        var source = Source(640, 360);
        var frame = new SourceRgbaFrame(2000, 640, 360, []);
        var result = FlorenceImageEvidence.Objects("</s><s>man<loc_205><loc_91><loc_807><loc_998>person<loc_9><loc_8><loc_5><loc_6></s>",
            source, frame, new string('a', 64), FlorenceVisualAnalyzer.ModelId, FlorenceVisualAnalyzer.Revision);
        var box = Assert.Single(result.Detections);
        Assert.Equal("man", box.Label);
        Assert.Equal(131.52, box.Left, 6);
        Assert.Equal(359.46, box.Bottom, 6);
        Assert.Single(SemanticPromptPlanner.Plan(source.Sha256, null, result).PersonSeeds);
    }

    [Fact]
    public void GenerationPreservesBpeAndLocationTokensAndRejectsNonfiniteLogits()
    {
        Assert.Equal("</s><s>man red<loc_42>", FlorenceVisualAnalyzer.Decode([2, 0, 3, 4, 5],
            new Dictionary<int, string> { [2] = "</s>", [0] = "<s>", [3] = "man", [4] = "Ġred", [5] = "<loc_42>" }));
        float[] scores = new float[51289]; scores[9] = 3; scores[10] = 2;
        Assert.Equal(10L, FlorenceVisualAnalyzer.SelectToken(scores, [2, 3, 9, 2, 3], 5));
        Assert.Equal(0L, FlorenceVisualAnalyzer.SelectToken(scores, [2], 0));
        scores[1] = float.NaN;
        Assert.Throws<InvalidDataException>(() => FlorenceVisualAnalyzer.SelectToken(scores, [2], 1));
    }

    [Fact]
    public void PinnedCatalogRejectsRevisionProviderAndHashDrift()
    {
        Assert.True(BundledModelManifestRegistry.TryLoadDefault(out var registry, out _));
        Assert.True(registry!.TryResolve(FlorenceVisualAnalyzer.ModelId, out var resolved));
        var entry = resolved!.Entry;
        FlorenceVisualAnalyzer.ValidateEntry(entry);
        Assert.Throws<InvalidOperationException>(() => FlorenceVisualAnalyzer.ValidateEntry(entry with { Revision = "different" }));
        Assert.Throws<InvalidOperationException>(() => FlorenceVisualAnalyzer.ValidateEntry(entry with { CommercialAllowed = false }));
        Assert.Throws<InvalidOperationException>(() => FlorenceVisualAnalyzer.ValidateEntry(entry with { Variants = [] }));
        Assert.Throws<InvalidDataException>(() => FlorenceVisualAnalyzer.ValidateEntry(entry with
        {
            DownloadFileHashes = new Dictionary<string, string>()
        }));
    }

    [Fact]
    public async Task CancellationPrecedesModelDiscovery()
    {
        Assert.True(BundledModelManifestRegistry.TryLoadDefault(out var registry, out _));
        var analyzer = new FlorenceVisualAnalyzer(new BenchmarkModelPathResolver(registry), registry!);
        await Assert.ThrowsAnyAsync<OperationCanceledException>(() => analyzer.DetectObjectsAsync(
            Source(), new SourceRgbaFrame(0, 2, 2, new byte[16]), new string('a', 64), new CancellationToken(true)));
    }

    [Fact]
    public async Task RealPinnedModelMatchesPreviouslyVerifiedEnglishFixture()
    {
        string? cache = Environment.GetEnvironmentVariable("TRACKDUB_TEST_FLORENCE_CACHE");
        string? input = Environment.GetEnvironmentVariable("TRACKDUB_TEST_FLORENCE_RGBA");
        Assert.SkipWhen(string.IsNullOrWhiteSpace(cache) || string.IsNullOrWhiteSpace(input),
            "Set Florence cache and independently verified 640x360 RGBA English fixture paths.");
        Assert.True(BundledModelManifestRegistry.TryLoadDefault(out var registry, out _));
        Assert.True(registry!.TryResolve(FlorenceVisualAnalyzer.ModelId, out var resolved));
        FlorenceVisualAnalyzer.ValidateEntry(resolved!.Entry);
        using var timing = new System.Diagnostics.Metrics.MeterListener
        {
            InstrumentPublished = (instrument, listener) =>
            {
                if (instrument.Meter.Name == "Trackdub.Florence") listener.EnableMeasurementEvents(instrument);
            }
        };
        timing.SetMeasurementEventCallback<double>((instrument, value, tags, _) =>
            TestContext.Current.SendDiagnosticMessage("{0} {1:F2} ms {2}", instrument.Name, value,
                tags.Length == 0 ? "" : tags[0].Value));
        timing.Start();
        var adapter = new FlorenceVisualAnalyzer(new BenchmarkModelPathResolver(registry, cache), registry);
        byte[] rgba = await File.ReadAllBytesAsync(input!, TestContext.Current.CancellationToken);
        var source = Source(640, 360);
        var frame = new SourceRgbaFrame(2000, 640, 360, rgba);
        var evidence = await adapter.DetectObjectsAsync(source, frame, Hash(rgba), TestContext.Current.CancellationToken);
        Assert.Equal(new[] { "human face", "man", "suit" }, evidence.Detections.Select(d => d.Label).ToArray());
        // The independently reviewed box permits a few pixels of localization drift from resize edge handling.
        Assert.InRange(evidence.Detections[1].Left, 127, 135);
        Assert.InRange(evidence.Detections[1].Bottom, 354, 360);
        var seed = Assert.Single(SemanticPromptPlanner.Plan(source.Sha256, null, evidence).PersonSeeds);
        var caption = await adapter.CaptionTargetAsync(seed, frame, TestContext.Current.CancellationToken);
        Assert.Equal(seed, caption.Seed);
        Assert.NotEmpty(caption.Caption);
        Assert.Equal(FlorenceVisualAnalyzer.Revision, caption.Origin.Revision);
        var cropped = FlorenceImageEvidence.Crop(seed, frame, rgba);
        Assert.Equal(Hash(cropped.Rgba), caption.CropSha256);
        var warm = await adapter.DetectObjectsAsync(source, frame, Hash(rgba), TestContext.Current.CancellationToken);
        Assert.Equal(evidence.Detections.ToArray(), warm.Detections.ToArray());
    }
}
