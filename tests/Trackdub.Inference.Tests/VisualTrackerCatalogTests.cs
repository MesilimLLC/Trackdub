using Trackdub.Inference.Runtime.ModelManifest;

namespace Trackdub.Inference.Tests;

public sealed class VisualTrackerCatalogTests
{
    [Fact]
    public void BundledTrackerCatalogPinsPrimaryAndExplicitAlternative()
    {
        Assert.True(BundledModelManifestRegistry.TryLoadDefault(out var registry, out var error), error);
        var sam3 = VisualTrackerCatalog.Resolve(registry!, null);
        var sam21 = VisualTrackerCatalog.Resolve(registry!, "sam2.1");
        Assert.Equal("facebook/sam3", sam3.ModelId);
        Assert.Equal("facebook/sam2.1-hiera-large", sam21.ModelId);
        Assert.Equal("3c879f39826c281e95690f02c7821c4de09afae7", sam3.Revision);
        Assert.Equal("665f8e2ad61cf5f53d65644ff27c8ee525124610", sam21.Revision);
        Assert.Equal("6d06f0a5f84e435071fe6603e61d0b4cc7b40e0d39d487cfd4d67d8cc11cc14a", sam3.DownloadFileHashes["model.safetensors"]);
        Assert.Equal("dc407dce21301fd94abb395c5099b4f2c455fdc8a8f261ac3d0ea6d4cd197230", sam21.DownloadFileHashes["model.safetensors"]);
        Assert.Equal("bec48f70bd37bf8280a9d1ebf01642d26086f6122ba735baa08fe03c5a6e7448", sam3.DownloadFileHashes["LICENSE"]);
        Assert.Equal("9fd691f7c8039210e0fced15865466c65820d09b63988b0174bfe25de299051a", sam3.DownloadFileHashes["merges.txt"]);
        Assert.Equal("9fccfe5f464ec38c2f236d0e6a68e95511c80c22132fc2fa4b9f7b65f24fad95", sam21.DownloadFileHashes["video_preprocessor_config.json"]);
        Assert.Equal(9, sam3.DownloadFileHashes.Count);
        Assert.Equal(5, sam21.DownloadFileHashes.Count);
        Assert.Equal("custom", sam3.License);
        Assert.Equal("Apache-2.0", sam21.License);
        Assert.True(sam3.RequiresUserConsent);
        Assert.False(sam21.RequiresUserConsent);
        Assert.All(new[] { sam3, sam21 }, entry =>
        {
            Assert.Equal("visual-tracking", entry.Task);
            Assert.True(entry.WorkerManagedAsset && entry.ExplicitSelectionOnly);
            Assert.True(entry.CommercialAllowed && entry.CommercialUseVerified && entry.CommercialSafeMode);
            Assert.False(entry.RedistributionAllowed);
            Assert.Empty(entry.DownloadMirrors);
            Assert.Empty(entry.DownloadFileMirrors);
            Assert.Empty(entry.DownloadFiles);
            Assert.Equal(entry.Sha256, entry.DownloadFileHashes["model.safetensors"]);
        });
    }

    [Theory]
    [InlineData("missing-tracker")]
    [InlineData("sam-audio-small-tv-onnx")]
    [InlineData("florence-2-base")]
    public void InvalidExplicitTrackerNeverFallsBack(string reference)
    {
        Assert.True(BundledModelManifestRegistry.TryLoadDefault(out var registry, out var error), error);
        Assert.Throws<InvalidOperationException>(() => VisualTrackerCatalog.Resolve(registry!, reference));
    }

    [Fact]
    public void VisualTrackingTaskRoundTripsBothManifestFormats()
    {
        Assert.Equal(ModelTask.VisualTracking, ModelManifestText.ParseTask("visual-tracking"));
        Assert.Equal("visual-tracking", ModelManifestText.ToManifestValue(ModelTask.VisualTracking));
    }
}
