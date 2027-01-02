using Trackdub.Inference.Apple;

namespace Trackdub.Inference.Apple.Tests;

public sealed class FluidAudioKokoroVoiceLocatorTests
{
    [Fact]
    public void DiscoverVoiceIds_reads_only_voice_pack_bins()
    {
        string root = Path.Join(Path.GetTempPath(), $"trackdub-kokoro-locator-{Guid.NewGuid():N}");
        string voices = Path.Join(root, "nested", "voices");
        Directory.CreateDirectory(voices);
        File.WriteAllBytes(Path.Join(voices, "af_heart.bin"), [1]);
        File.WriteAllBytes(Path.Join(voices, "ef_dora.bin"), [2]);
        File.WriteAllBytes(Path.Join(root, "coremldata.bin"), [3]);
        File.WriteAllBytes(Path.Join(voices, "notes.bin"), [4]);
        try
        {
            IReadOnlyList<string> voiceIds = FluidAudioKokoroVoiceLocator.DiscoverVoiceIds(root);

            Assert.Equal(["af_heart", "ef_dora"], voiceIds);
        }
        finally
        {
            Directory.Delete(root, recursive: true);
        }
    }
}
