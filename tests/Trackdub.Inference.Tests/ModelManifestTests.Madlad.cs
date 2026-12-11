using Trackdub.Inference.Runtime.ModelManifest;

namespace Trackdub.Inference.Tests;

public sealed partial class ModelManifestLoaderTests
{
    private static void AssertMadladInt4KvPin(ModelManifest manifest, string file, string encoder)
    {
        // Only the encoder graph changed to fix fp16 overflow; its external weights and the decoder stay pinned.
        string revision = file == encoder
            ? "7e96be50962d6dab09265398f012f8e054f924c8"
            : "c165d741425c82365761aae98d0891bd9e7995ed";
        Assert.Equal(
            $"https://huggingface.co/tonythethompson/madlad400-3b-mt-onnx/resolve/{revision}/{file}",
            manifest.DownloadFileSources[file]);
        Assert.True(manifest.DownloadFileHashes.ContainsKey(file), $"Missing pinned hash for {file}.");
    }
}
