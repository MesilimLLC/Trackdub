using Trackdub.Domain;
using Trackdub.Inference.Runtime.Planning;
using Trackdub.Sdk;

namespace Trackdub.Sdk.Tests;

public sealed class OverlapCatalogRuntimeTests
{
    [Theory]
    [InlineData("voxlock", "arbazsiddiqui/voxlock", "int8")]
    [InlineData("sepformer-libri3mix", "speechbrain/sepformer-libri3mix", "default")]
    [InlineData("av-mossformer2", "alibabasglab/AV_MossFormer2_TSE_16K", "default")]
    public async Task InstalledExplicitModel_CanPlanVerifiedCpu(string alias, string id, string variant)
    {
        string? cache = Environment.GetEnvironmentVariable("TRACKDUB_TEST_OVERLAP_CATALOG_CACHE");
        Assert.SkipWhen(string.IsNullOrWhiteSpace(cache), "Set exact downloaded model cache.");
        using var factory = new TrackdubBuilder().WithModelCacheDirectory(cache!).Build();
        var planner = factory.GetRequiredService<IRuntimePlanner>();
        var plan = await planner.PlanAsync(new(RuntimeStage.OverlapRescue, alias, PreferredExecutionProvider: ExecutionProviderKind.Cpu, RequirePreferredExecutionProvider: true, PreferredModelVariantAlias: variant), TestContext.Current.CancellationToken);
        Assert.True(plan.IsRunnable(), $"{id}: {plan.Status}");
        Assert.Equal(id, plan.ModelId);
        Assert.Equal(variant, plan.Variant);
        Assert.Equal(ExecutionProviderKind.Cpu, plan.ExecutionProvider);
        Assert.Equal(RuntimeModelIntegrityStatus.Verified, plan.ModelIntegrityStatus);
    }

    [Theory]
    [InlineData("metrika-face-medium", "metrika-scrfd", "e889c2c549dd275d81243a82b505db3ed4240ec3f2f3b1eb46eb847dcf3c3bdd", "cpu-native-decode-v1", 2)]
    [InlineData("metrika-face-small", "metrika-yunet", "019f04bea7793c298bf9a49d626f0b75a7c3d4918bbffd59a299272c5c0803f5", "opencv-yunet-pad32-v1", -1)]
    [InlineData("yunet", "opencv-yunet", "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4", "cpu-native-decode-v1", 1)]
    public async Task ReviewedSourceFacePreview_UsesSelectedPinnedGraph(string alias, string family, string graphHash, string recipe, int expectedCount)
    {
        string? cache = Environment.GetEnvironmentVariable("TRACKDUB_TEST_OVERLAP_CATALOG_CACHE");
        string? project = Environment.GetEnvironmentVariable("TRACKDUB_TEST_REVIEWED_FACE_PROJECT");
        Assert.SkipWhen(string.IsNullOrWhiteSpace(cache) || string.IsNullOrWhiteSpace(project), "Set exact model cache and reviewed development fixture copy.");
        using var factory = new TrackdubBuilder().WithModelCacheDirectory(cache!).Build();
        await using var session = factory.CreateSession(project!);
        var state = await session.Workspace.Project.OpenAsync(TestContext.Current.CancellationToken);
        Guid revisionId = Assert.IsType<Guid>(state.VisualMapRevisionId);
        var result = await session.DetectReviewedFrameFacesAsync(new(revisionId, 577577, alias), TestContext.Current.CancellationToken);
        Assert.StartsWith($"{family}:{graphHash}:{recipe}", result.Candidates.ProviderVersion, StringComparison.Ordinal);
        Assert.Equal("cpu", result.ExecutionProvider);
        var frame = Assert.Single(result.Candidates.Frames);
        Assert.Equal(577577L, frame.Pts);
        if (expectedCount >= 0)
            Assert.Equal(expectedCount, frame.Detections.Length);
        Assert.Equal("B845DA8A476CB5AA91E13027ECD7FC3F01A3AD17B82801DE1CC6A9EAC4EF8EBF", result.FrameSha256);
        Assert.Equal(revisionId, (await session.Workspace.Project.OpenAsync(TestContext.Current.CancellationToken)).VisualMapRevisionId);
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public async Task BlindThreeAudioOnly_UsesCpuPinAndProducesExactlyThreeCandidateFiles(bool require)
    {
        string? cache = Environment.GetEnvironmentVariable("TRACKDUB_TEST_OVERLAP_CATALOG_CACHE");
        string? project = Environment.GetEnvironmentVariable("TRACKDUB_TEST_OVERLAP_RESCUE_PROJECT");
        Assert.SkipWhen(string.IsNullOrWhiteSpace(cache) || string.IsNullOrWhiteSpace(project), "Set exact downloaded cache and disposable development project copy.");
        using var factory = new TrackdubBuilder().WithModelCacheDirectory(cache!).WithExecutionProvider(ExecutionProviderKind.Cpu, require: require).Build();
        await using var session = factory.CreateSession(project!);
        var state = await session.Workspace.Project.OpenAsync(TestContext.Current.CancellationToken);
        var media = state.ProjectState.MediaAsset!;
        var request = new BlindOverlapRequest(3, 19.25, 20.25, "sepformer-libri3mix", TranscribeCandidates: false,
            ExpectedMediaAssetId: media.Id, ExpectedSourceSha256: media.FingerprintSha256);
        await Assert.ThrowsAsync<InvalidOperationException>(() => session.RescueBlindOverlapAsync(request with { ExpectedMediaAssetId = Guid.NewGuid() }, TestContext.Current.CancellationToken));
        var result = await session.RescueBlindOverlapAsync(request, TestContext.Current.CancellationToken);
        Assert.Equal(Trackdub.Domain.StageRunStatus.Completed, result.StageRun.Status);
        Assert.Equal("cpu", result.StageRun.RuntimeInfo?.SelectedProvider, ignoreCase: true);
        Assert.Equal("speechbrain/sepformer-libri3mix", result.StageRun.RuntimeInfo?.ModelId);
        Assert.Equal(3, Assert.Single(result.Regions).Candidates.Count);
        Assert.All(result.Regions[0].Candidates, c => Assert.Contains("model_sha256=12e6682a913c400cc8d711b4f7e6d6ed0ccfbe3dcc0714be979c9f3f99ca9764", c.Artifact!.Provenance!));
        Assert.All(result.Regions[0].Candidates, candidate =>
        {
            Assert.NotNull(candidate.Artifact);
            Assert.Equal(8000, candidate.Artifact.SampleRate);
            Assert.Equal(1d, candidate.Artifact.DurationSeconds);
            using var stream = File.OpenRead(Path.Join(project!, candidate.Artifact.RelativePath));
            Assert.Equal(candidate.Artifact.Sha256, Convert.ToHexString(System.Security.Cryptography.SHA256.HashData(stream)), ignoreCase: true);
        });
    }

    [Fact]
    public async Task ReviewedFacePreview_RefusesHardNonCpuProviderWithoutInference()
    {
        string? cache = Environment.GetEnvironmentVariable("TRACKDUB_TEST_OVERLAP_CATALOG_CACHE");
        string? project = Environment.GetEnvironmentVariable("TRACKDUB_TEST_REVIEWED_FACE_PROJECT");
        Assert.SkipWhen(string.IsNullOrWhiteSpace(cache) || string.IsNullOrWhiteSpace(project), "Set exact model cache and reviewed development fixture copy.");
        using var factory = new TrackdubBuilder().WithModelCacheDirectory(cache!).WithExecutionProvider(ExecutionProviderKind.Cuda, require: true).Build();
        await using var session = factory.CreateSession(project!);
        await Assert.ThrowsAsync<NotSupportedException>(() => session.DetectReviewedFrameFacesAsync(new(Guid.NewGuid(), 577577, "yunet"), TestContext.Current.CancellationToken));
    }
}
