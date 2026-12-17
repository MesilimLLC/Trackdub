using Trackdub.Inference.Runtime.Migraphx;
using Trackdub.Inference.Runtime.ModelManifest;

namespace Trackdub.Application.Tests;

public sealed class MigraphxModelSupportTests
{
    [Theory]
    [InlineData("whisper-tiny-onnx", "whisper", true)]
    [InlineData("whisper-tiny-genai", "whisper", false)]
    [InlineData("kokoro-onnx", "kokoro", true)]
    [InlineData("phi-4-mini", "phi-onnx", false)]
    [InlineData("phi-4-mini", "phi-genai", false)]
    [InlineData("neutral-alias", "phi-onnx", false)]
    [InlineData("qwen2.5-1.5b-instruct", "qwen-instruct", false)]
    [InlineData("Qwen2.5-1.5B-Instruct", "qwen-genai", false)]
    [InlineData("gemma-3-1b-it", "gemma-genai", false)]
    [InlineData("whisper-large-v3", "whisper-genai", false)]
    [InlineData("whisper-large-v3", "whisper", true)]
    [InlineData("some-new-model", "unknown-genai", false)]
    [InlineData("some-new-model", "MyGenAI-Family", false)]
    public void SupportsModel_rejects_genai_aliases(string alias, string engineFamily, bool expected) =>
        Assert.Equal(expected, MigraphxModelSupport.SupportsModel(alias, engineFamily));

    [Fact]
    public void SupportsEntry_rejects_qwen_instruct_genai_benchmark() =>
        Assert.False(MigraphxModelSupport.SupportsEntry(CreateEntry(
            "tonythethompson/Qwen2.5-1.5B-Instruct",
            "qwen-instruct",
            ["qwen2.5-1.5b-instruct"],
            "genai_config.json")));

    [Fact]
    public void SupportsEntry_rejects_genai_benchmark_with_neutral_family_and_alias() =>
        Assert.False(MigraphxModelSupport.SupportsEntry(CreateEntry(
            "example/neutral-model",
            "whisper-onnx",
            ["neutral-alias"],
            "genai_config.json")));

    [Fact]
    public void SupportsEntry_rejects_genai_variant_behind_onnx_default() =>
        Assert.False(MigraphxModelSupport.SupportsEntry(CreateEntry(
            "example/neutral-model",
            "whisper-onnx",
            ["neutral-alias"],
            "onnx/encoder_model.onnx",
            [new BundledModelManifestVariant(
                "genai",
                Path.Join("variants", "genai", "genai_config.json"),
                [])])));

    [Fact]
    public void SupportsEntry_allows_ordinary_onnx_entry() =>
        Assert.True(MigraphxModelSupport.SupportsEntry(CreateEntry(
            "onnx-community/whisper-large-v3",
            "whisper-onnx",
            ["whisper-large-v3"],
            "onnx/encoder_model.onnx")));

    private static BundledModelManifestEntry CreateEntry(
        string modelId,
        string engineFamily,
        string[] aliases,
        string benchmarkEntry,
        BundledModelManifestVariant[]? variants = null)
    {
        string root = Path.Join(Path.GetTempPath(), "migraphx-support-test", Guid.NewGuid().ToString("N"));
        return new BundledModelManifestEntry(
            modelId,
            "test",
            engineFamily,
            [],
            ModelLanguageCoverage.Empty,
            "fast",
            ModelLane.Commercial,
            "MIT",
            CommercialAllowed: true,
            RedistributionAllowed: true,
            RequiresAttribution: false,
            RequiresUserConsent: false,
            VoiceCloning: false,
            CommercialUseVerified: true,
            "https://huggingface.co/example/model",
            "main",
            "abc",
            [],
            new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase),
            new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase),
            aliases,
            root,
            Path.GetFullPath(Path.Join(root, benchmarkEntry)),
            variants ?? []);
    }
}
