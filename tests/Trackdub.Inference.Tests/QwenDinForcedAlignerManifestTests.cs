using Trackdub.Inference.Runtime.ModelManifest;

namespace Trackdub.Inference.Tests;

public sealed partial class RuntimePlannerTests
{
    private const string QwenDinAlignerModelId = "tonythethompson/qwen3-forced-aligner-0.6b-fp16-din-onnx";
    private const string QwenDinAlignerPinnedRevision = "f33326e8122bf18d2a68afd0249eb18bc144ceb8";

    [Fact]
    public void BundledManifest_QwenDinForcedAlignerIsPinnedAndCommerciallyVerified()
    {
        BundledModelManifestRegistry registry = LoadBundledRegistry();
        BundledModelManifestEntry entry = Assert.Single(
            registry.Entries,
            candidate => candidate.ModelId == QwenDinAlignerModelId);

        Assert.Equal("forced-alignment", entry.Task);
        Assert.Equal("qwen3-din-forced-aligner", entry.EngineFamily);
        Assert.Equal("onnx-qwen-din-forced-aligner", entry.ProviderId);
        Assert.True(entry.ExplicitSelectionOnly);
        Assert.Equal("Apache-2.0", entry.License);
        Assert.True(entry.CommercialAllowed);
        Assert.True(entry.CommercialUseVerified);
        Assert.True(entry.CommercialSafeMode);
        Assert.True(entry.RedistributionAllowed);
        Assert.True(entry.RequiresAttribution);
        Assert.False(entry.RequiresUserConsent);
        Assert.False(entry.VoiceCloning);
        Assert.Equal(QwenDinAlignerPinnedRevision, entry.Revision);
        Assert.Equal("aligner.onnx", Path.GetRelativePath(entry.RootDirectory, entry.DefaultBenchmarkEntryPath));
        Assert.Equal(
            "5527d6198b136e20c3896b8058d6cd5793a45b0543931d4c65027860f3b2792c",
            entry.Sha256);

        string[] expectedFiles =
        [
            "README.md",
            "NOTICE.md",
            "LICENSE.Apache-2.0",
            "encoder.onnx",
            "encoder.onnx.data",
            "aligner.onnx",
            "aligner.onnx.data",
            "metadata.json",
            "native.json",
            "processor/tokenizer.json",
            "processor/tokenizer_config.json",
            "processor/processor_config.json",
            "processor/chat_template.jinja",
        ];

        Assert.Equal(expectedFiles.Length, entry.DownloadFileHashes.Count);
        Assert.Equal(expectedFiles.Length, entry.DownloadFileSources.Count);
        foreach (string file in expectedFiles)
        {
            Assert.True(entry.DownloadFileHashes.TryGetValue(file, out string? hash), $"Missing hash for {file}");
            Assert.Matches("^[0-9a-f]{64}$", hash);
            Assert.True(entry.DownloadFileSources.TryGetValue(file, out string? source), $"Missing source for {file}");
            Assert.Equal(
                $"https://huggingface.co/{QwenDinAlignerModelId}/resolve/{QwenDinAlignerPinnedRevision}/{file}",
                source);
        }

        BundledModelManifestVariant variant = Assert.Single(entry.Variants, v => v.Alias == "windows-rtx");
        Assert.True(variant.IsDefault);
        Assert.Equal("aligner.onnx", Path.GetRelativePath(entry.RootDirectory, variant.EntryPath));
        Assert.Equal(["trt-rtx"], variant.SupportedProviders);
    }
}
