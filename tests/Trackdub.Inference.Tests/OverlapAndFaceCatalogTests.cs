using Trackdub.Inference.Runtime.ModelManifest;

namespace Trackdub.Inference.Tests;

public sealed partial class ModelManifestLoaderTests
{
    [Fact]
    public void LoadCatalog_VoxLockIsPinnedAndExplicitCpuOnly()
    {
        var path = Path.Join(FindRepoRoot(), "src", "Trackdub.Inference", "Runtime", "ModelManifest", "bundled-models.manifest.json");
        var model = Assert.Single(ModelManifestLoader.LoadCatalog(path).Models, entry => entry.ModelId == "arbazsiddiqui/voxlock");
        Assert.Equal("voxlock", model.EngineFamily);
        Assert.Equal(ModelTask.OverlapRescue, model.Task);
        Assert.True(model.ExplicitSelectionOnly && model.CommercialSafeMode && model.RedistributionAllowed);
        Assert.Contains("speaker-enrollment", model.Capabilities);
        Assert.Equal(HashVerificationMode.Required, model.HashVerificationPolicy.Mode);
        foreach (string file in new[] { "chunk_int8.onnx", "chunk.onnx", "enroll.onnx", "LICENSE", "NOTICE" })
        {
            Assert.Matches("^[0-9a-f]{64}$", model.DownloadFileHashes[file]);
            Assert.StartsWith("https://", model.DownloadFileSources[file]);
        }
        Assert.All(model.Variants, variant => Assert.Equal(new[] { "cpu" }, variant.SupportedProviders));
        Assert.All(new[] { "chunk_int8.onnx", "chunk.onnx", "enroll.onnx" }, file =>
            Assert.EndsWith("/onnx/v2/" + file, model.DownloadFileSources[file]));
    }

    [Theory]
    [InlineData("speechbrain/sepformer-libri3mix", "sepformer-libri3mix", ModelTask.OverlapRescue)]
    [InlineData("alibabasglab/AV_MossFormer2_TSE_16K", "av-mossformer2-tse", ModelTask.OverlapRescue)]
    [InlineData("opencv/yunet", "opencv-yunet", ModelTask.FaceDetection)]
    [InlineData("metrika-labs/FaceDetector-medium", "metrika-scrfd", ModelTask.FaceDetection)]
    [InlineData("metrika-labs/FaceDetector-small", "metrika-yunet", ModelTask.FaceDetection)]
    public void LoadCatalog_Tier2CandidatesArePinnedRiskAcceptedAndExplicit(string id, string engine, ModelTask task)
    {
        var path = Path.Join(FindRepoRoot(), "src", "Trackdub.Inference", "Runtime", "ModelManifest", "bundled-models.manifest.json");
        var model = Assert.Single(ModelManifestLoader.LoadCatalog(path).Models, entry => entry.ModelId == id);
        Assert.Equal(task, model.Task);
        Assert.Equal(engine, model.EngineFamily);
        Assert.True(model.ExplicitSelectionOnly && model.CommercialSafeMode && model.RedistributionAllowed);
        Assert.False(model.CommercialUseVerified);
        Assert.NotNull(model.RiskAcceptance);
        Assert.Equal(HashVerificationMode.Required, model.HashVerificationPolicy.Mode);
        Assert.Matches("^[0-9a-f]{64}$", model.Sha256);
        foreach (var file in model.DownloadFiles)
            Assert.Matches("^[0-9a-f]{64}$", model.DownloadFileHashes[file]);
        Assert.True(model.RequiresAttribution);
    }

    [Fact]
    public void LoadCatalog_MetrikaSmallUsesExactPinnedPackageAndExplicitAlias()
    {
        var path = Path.Join(FindRepoRoot(), "src", "Trackdub.Inference", "Runtime", "ModelManifest", "bundled-models.manifest.json");
        var model = Assert.Single(ModelManifestLoader.LoadCatalog(path).Models, entry => entry.ModelId == "metrika-labs/FaceDetector-small");
        Assert.Equal("metrika-face-small", Assert.Single(model.Aliases));
        Assert.Equal("2714889ad582cd222ecb462c3388ae75ee910394", model.Revision);
        Assert.Equal("model.onnx", model.BenchmarkEntry);
        Assert.Equal("019f04bea7793c298bf9a49d626f0b75a7c3d4918bbffd59a299272c5c0803f5", model.Sha256);
        Assert.Equal("https://huggingface.co/metrika-labs/FaceDetector-small/resolve/2714889ad582cd222ecb462c3388ae75ee910394/onnx/model.onnx",
            model.DownloadFileSources["model.onnx"]);
        Assert.Equal("7bee204698547263e530d3e8e6933081f891f6445696db7350de946b0ac283de", model.DownloadFileHashes["config.json"]);
        Assert.Equal("6370e6b912b5d3520fe3a50fcd4c48553426d83fd4d2f80a48c14808e891a09d", model.DownloadFileHashes["NOTICE"]);
        Assert.All(model.Variants, variant => Assert.Equal(new[] { "cpu" }, variant.SupportedProviders));
    }
}
