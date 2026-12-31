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
}
