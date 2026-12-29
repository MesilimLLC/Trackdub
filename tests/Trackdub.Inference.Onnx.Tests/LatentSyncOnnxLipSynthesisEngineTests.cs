using Trackdub.Contracts.Pipeline;
using Trackdub.Domain;
using Trackdub.Inference.Onnx.LipSynthesis;
using Trackdub.Inference.Runtime.ModelManifest;

namespace Trackdub.Inference.Onnx.Tests;

public sealed class LatentSyncOnnxLipSynthesisEngineTests
{
    [Fact]
    public void Repair_pipeline_remains_unavailable_until_temporal_and_face_validation()
    {
        Assert.False(LatentSyncOnnxLipSynthesisEngine.HasValidatedRepairPipeline());
    }

    [Fact]
    public async Task Unvalidated_graph_returns_skipped_before_planning_or_opening_any_file()
    {
        // Deliberately unavailable dependencies: the release gate must run before
        // runtime planning or any model/session/media work.
        var engine = new LatentSyncOnnxLipSynthesisEngine(null!, null!, null!, null!, null!, null!);
        var request = new LipSynthesisRequest("missing-video.mp4", "missing-audio.wav", Guid.NewGuid(),
            TimeSpan.Zero, TimeSpan.FromSeconds(1), null, new LipSynthesisOptions(),
            PreferredModelAlias: "latentsync", PreferredExecutionProvider: "cuda");
        LipSynthesisResult result = await engine.SynthesizeTurnAsync(request, TestContext.Current.CancellationToken);

        Assert.Equal(LipSynthesisEngineStatus.Skipped, result.Status);
        Assert.Null(result.PatchedClipPath);
        Assert.Contains("temporal", result.SkipReason, StringComparison.OrdinalIgnoreCase);
        Assert.Equal("not-run", engine.LastExecutionSummary?.SelectedProvider);
    }

    [Fact]
    public void IsExperimentalFromManifest_resolves_latentsync_alias_and_is_commercial_when_verified()
    {
        Assert.True(BundledModelManifestRegistry.TryLoadDefault(out BundledModelManifestRegistry? registry, out string? error), error);
        Assert.NotNull(registry);

        Assert.True(registry.TryResolve(LatentSyncModelPaths.ManifestAlias, out BundledModelManifestResolution? resolution));
        Assert.NotNull(resolution);
        Assert.Equal(LatentSyncModelPaths.ModelId, resolution.Entry.ModelId);
        Assert.True(registry.TryResolve(LatentSyncModelPaths.ModelId, out _));

        Assert.False(LatentSyncOnnxLipSynthesisEngine.IsExperimentalFromManifest(registry));
    }

    [Fact]
    public void IsExperimentalFromManifest_returns_false_only_when_commercial_lane_and_flags_are_true()
    {
        BundledModelManifestEntry entry = CreateLatentSyncManifestEntry(
            lane: ModelLane.Commercial,
            commercialAllowed: true,
            commercialUseVerified: true);

        Assert.False(LatentSyncOnnxLipSynthesisEngine.IsExperimentalFromEntry(entry));
    }

    [Fact]
    public void IsExperimentalFromEntry_stays_true_when_commercial_allowed_is_false()
    {
        BundledModelManifestEntry entry = CreateLatentSyncManifestEntry(
            lane: ModelLane.Commercial,
            commercialAllowed: false,
            commercialUseVerified: true);

        Assert.True(LatentSyncOnnxLipSynthesisEngine.IsExperimentalFromEntry(entry));
    }

    private static BundledModelManifestEntry CreateLatentSyncManifestEntry(
        ModelLane lane,
        bool commercialAllowed,
        bool commercialUseVerified) =>
        new(
            ModelId: LatentSyncModelPaths.ModelId,
            Task: "lip-synthesis",
            EngineFamily: LatentSyncModelPaths.EngineFamily,
            Capabilities: [],
            LanguageCoverage: ModelLanguageCoverage.Empty,
            Tier: "quality",
            Lane: lane,
            License: "openrail++",
            CommercialAllowed: commercialAllowed,
            RedistributionAllowed: true,
            RequiresAttribution: true,
            RequiresUserConsent: false,
            VoiceCloning: false,
            CommercialUseVerified: commercialUseVerified,
            SourceUrl: "https://example.com",
            Revision: "main",
            Sha256: string.Empty,
            DownloadFiles: [],
            DownloadFileSources: new Dictionary<string, string>(),
            DownloadFileHashes: new Dictionary<string, string>(),
            Aliases: [LatentSyncModelPaths.ManifestAlias],
            RootDirectory: Path.GetTempPath(),
            DefaultBenchmarkEntryPath: Path.Join(Path.GetTempPath(), "unet.onnx"),
            Variants: []);

    [Fact]
    public void Layered_context_rejects_invalid_feature_shapes_and_frame_rates()
    {
        Assert.Throws<ArgumentException>(() => LatentSyncWhisperConditioning.SliceFrame(
            [1f], timestamps: 2, frameIndex: 0, fps: 25, hiddenSize: 1));
        Assert.Throws<ArgumentException>(() => LatentSyncWhisperConditioning.SliceFrame(
            new float[5], timestamps: 1, frameIndex: 0, fps: 0, hiddenSize: 1));
    }
}
