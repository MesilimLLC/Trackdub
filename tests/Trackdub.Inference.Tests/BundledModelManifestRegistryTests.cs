using Trackdub.Inference.Runtime.ModelManifest;

namespace Trackdub.Inference.Tests;

public sealed class BundledModelManifestRegistryTests
{
    [Fact]
    public void AppendSourceTreeToolHint_appends_guidance_for_source_tree_manifest()
    {
        string message = BundledModelManifestRegistry.AppendSourceTreeToolHint(
            Path.Join("repo", "src", "Trackdub.Inference", "Runtime", "ModelManifest", "bundled-models.manifest.json"),
            "did not contain any model entries.");

        Assert.Contains("did not contain any model entries.", message, StringComparison.Ordinal);
        Assert.Contains("repo source-tree manifest", message, StringComparison.Ordinal);
        Assert.Contains("dotnet run --project src/Trackdub.Cli", message, StringComparison.Ordinal);
    }

    [Fact]
    public void AppendSourceTreeToolHint_leaves_unrelated_paths_unchanged()
    {
        const string original = "Bundled model manifest was not found.";
        string message = BundledModelManifestRegistry.AppendSourceTreeToolHint(
            Path.Join("cache", "models", "bundled-models.manifest.json"),
            original);

        Assert.Equal(original, message);
    }

    [Theory]
    [InlineData("openvino-whisper-base-int8-ov")]
    [InlineData("openvino-whisper-small-fp16-ov")]
    [InlineData("openvino-whisper-small-int8-ov")]
    [InlineData("openvino-whisper-medium-fp16-ov")]
    [InlineData("openvino-whisper-medium-int8-ov")]
    [InlineData("openvino-whisper-large-v3-turbo-int4-ov")]
    [InlineData("openvino-qwen3-asr-0.6b-int8-ov")]
    [InlineData("openvino-qwen3-asr-1.7b-int8-ov")]
    [InlineData("openvino-qwen3-4b-int4-ov")]
    [InlineData("openvino-kokoro-82m-int8-ov")]
    public void OpenVinoCandidatesAreCommercialVerifiedAndExplicitlySelected(string alias)
    {
        Assert.True(BundledModelManifestRegistry.TryLoadDefault(out BundledModelManifestRegistry? registry, out string? error), error);
        BundledModelManifestEntry entry = registry!.Entries.Single(candidate => candidate.Aliases.Contains(alias, StringComparer.OrdinalIgnoreCase));

        Assert.Equal("openvino-native-worker", entry.EngineFamily);
        Assert.Equal(ModelLane.Experimental, entry.Lane);
        Assert.True(entry.CommercialAllowed);
        Assert.True(entry.CommercialUseVerified);
        Assert.True(entry.CommercialSafeMode);
        Assert.True(entry.ExplicitSelectionOnly);
        Assert.Equal(entry.DownloadFiles.Count, entry.DownloadFileHashes.Count);
        Assert.All(entry.DownloadFiles, file =>
        {
            Assert.True(entry.DownloadFileHashes.ContainsKey(file), $"Missing SHA-256 for {file}.");
            Assert.Contains($"/resolve/{entry.Revision}/", entry.DownloadFileSources[file], StringComparison.Ordinal);
        });
    }


    [Fact]
    public void WhisperCppSmallIsCommercialVerifiedExplicitAndPinned()
    {
        Assert.True(BundledModelManifestRegistry.TryLoadDefault(out BundledModelManifestRegistry? registry, out string? error), error);
        BundledModelManifestEntry entry = registry!.Entries.Single(candidate => candidate.ModelId == "ggerganov/whisper.cpp-small");

        Assert.Equal("whisper-cpp", entry.EngineFamily);
        Assert.Equal(ModelLane.Commercial, entry.Lane);
        Assert.Equal("MIT", entry.License);
        Assert.True(entry.CommercialAllowed);
        Assert.True(entry.RedistributionAllowed);
        Assert.True(entry.RequiresAttribution);
        Assert.True(entry.CommercialUseVerified);
        Assert.True(entry.CommercialSafeMode);
        Assert.True(entry.ExplicitSelectionOnly);
        Assert.Equal("whisper-cpp-vulkan", entry.ExpectedRuntime);
        Assert.Equal("ggml-small.bin", Path.GetFileName(entry.DefaultBenchmarkEntryPath));
        Assert.EndsWith(Path.Join("models", "whisper-cpp-small"), entry.RootDirectory, StringComparison.OrdinalIgnoreCase);
        Assert.Equal(["ggml-small.bin"], entry.DownloadFiles);
        Assert.Equal(entry.Sha256, entry.DownloadFileHashes["ggml-small.bin"]);
        Assert.Contains($"/resolve/{entry.Revision}/ggml-small.bin", entry.DownloadFileSources["ggml-small.bin"], StringComparison.Ordinal);
        Assert.Equal("5359861c739e955e79d9a303bcbc70fb988958b1", entry.Revision);
        Assert.Contains("whisper-cpp", entry.Aliases);
    }

    [Theory]
    [InlineData("opus-es-fr-int8")]
    [InlineData("opus-es-de-int8")]
    [InlineData("opus-es-it-int8")]
    [InlineData("opus-en-es-int8")]
    [InlineData("opus-es-en-int8")]
    [InlineData("opus-en-fr-int8")]
    [InlineData("opus-en-de-int8")]
    public void OpusInt8UsesCanonicalDistinctPathsAndQuantizedPinnedSources(string alias)
    {
        Assert.True(BundledModelManifestRegistry.TryLoadDefault(out BundledModelManifestRegistry? registry, out string? error), error);
        BundledModelManifestEntry entry = registry!.Entries.Single(candidate => candidate.ModelId == alias);
        Assert.True(entry.ExplicitSelectionOnly);
        Assert.EndsWith("_int8.onnx", entry.DownloadFileSources["onnx/encoder_model.onnx"], StringComparison.Ordinal);
        Assert.EndsWith("_int8.onnx", entry.DownloadFileSources["onnx/decoder_model_merged.onnx"], StringComparison.Ordinal);
        Assert.Equal(entry.Sha256, entry.DownloadFileHashes["onnx/encoder_model.onnx"]);
        Assert.All(entry.DownloadFiles, file => Assert.True(entry.DownloadFileHashes.ContainsKey(file)));
        Assert.Single(entry.Variants);
        Assert.NotNull(entry.Variants[0].SupportedProviders);
        Assert.Contains("cpu", entry.Variants[0].SupportedProviders!);
    }
    [Fact]
    public void ParakeetInt8MapsBothQuantizedGraphsToDistinctCanonicalCache()
    {
        Assert.True(BundledModelManifestRegistry.TryLoadDefault(out BundledModelManifestRegistry? registry, out string? error), error);
        BundledModelManifestEntry entry = registry!.Entries.Single(candidate => candidate.ModelId == "parakeet-tdt-0.6b-v3-int8");
        Assert.True(entry.ExplicitSelectionOnly);
        Assert.EndsWith("encoder-model.int8.onnx", entry.DownloadFileSources["encoder-model.onnx"], StringComparison.Ordinal);
        Assert.EndsWith("decoder_joint-model.int8.onnx", entry.DownloadFileSources["decoder_joint-model.onnx"], StringComparison.Ordinal);
        Assert.DoesNotContain("encoder-model.onnx.data", entry.DownloadFiles);
        Assert.All(entry.DownloadFiles, file => Assert.True(entry.DownloadFileHashes.ContainsKey(file)));
        Assert.Single(entry.Variants);
        Assert.NotNull(entry.Variants[0].SupportedProviders);
        Assert.Contains("cpu", entry.Variants[0].SupportedProviders!);
    }

    [Theory]
    [InlineData("qwen3-asr-0.6b-decoder-int4")]
    [InlineData("qwen3-asr-1.7b-decoder-int4")]
    public void QwenInt4PreservesEncoderAndExternalDecoderWeights(string alias)
    {
        Assert.True(BundledModelManifestRegistry.TryLoadDefault(out BundledModelManifestRegistry? registry, out string? error), error);
        BundledModelManifestEntry entry = registry!.Entries.Single(candidate => candidate.ModelId == alias);
        Assert.True(entry.ExplicitSelectionOnly);
        Assert.EndsWith("/encoder.onnx", entry.DownloadFileSources["encoder.onnx"], StringComparison.Ordinal);
        Assert.EndsWith("decoder_init.int4.onnx", entry.DownloadFileSources["decoder_init.onnx"], StringComparison.Ordinal);
        Assert.EndsWith("decoder_step.int4.onnx", entry.DownloadFileSources["decoder_step.onnx"], StringComparison.Ordinal);
        Assert.Contains("decoder_weights.int4.data", entry.DownloadFiles);
        Assert.DoesNotContain("decoder_weights.data", entry.DownloadFiles);
        Assert.All(entry.DownloadFiles, file => Assert.True(entry.DownloadFileHashes.ContainsKey(file)));
        Assert.Single(entry.Variants);
        Assert.NotNull(entry.Variants[0].SupportedProviders);
        Assert.Contains("cpu", entry.Variants[0].SupportedProviders!);
    }

    [Theory]
    [InlineData("opus-es-fr-q4")]
    [InlineData("opus-es-de-q4")]
    [InlineData("opus-es-it-q4")]
    [InlineData("opus-en-es-q4")]
    [InlineData("opus-es-en-q4")]
    [InlineData("opus-en-fr-q4")]
    [InlineData("opus-en-de-q4")]
    public void OpusQ4UsesCanonicalDistinctPathsAndQuantizedPinnedSources(string alias)
    {
        Assert.True(BundledModelManifestRegistry.TryLoadDefault(out BundledModelManifestRegistry? registry, out string? error), error);
        BundledModelManifestEntry entry = registry!.Entries.Single(candidate => candidate.ModelId == alias);
        Assert.True(entry.ExplicitSelectionOnly);
        Assert.EndsWith("_q4.onnx", entry.DownloadFileSources["onnx/encoder_model.onnx"], StringComparison.Ordinal);
        Assert.EndsWith("_q4.onnx", entry.DownloadFileSources["onnx/decoder_model_merged.onnx"], StringComparison.Ordinal);
        Assert.Equal(entry.Sha256, entry.DownloadFileHashes["onnx/encoder_model.onnx"]);
        Assert.All(entry.DownloadFiles, file => Assert.True(entry.DownloadFileHashes.ContainsKey(file)));
        Assert.Single(entry.Variants);
        Assert.NotNull(entry.Variants[0].SupportedProviders);
        Assert.Contains("cpu", entry.Variants[0].SupportedProviders!);
    }

    [Fact]
    public void ParakeetMixedFp16PinsBothGraphsAndUsesCudaOnly()
    {
        Assert.True(BundledModelManifestRegistry.TryLoadDefault(out BundledModelManifestRegistry? registry, out string? error), error);
        BundledModelManifestEntry entry = registry!.Entries.Single(candidate => candidate.ModelId == "parakeet-tdt-0.6b-v3-mixed-fp16");
        Assert.True(entry.ExplicitSelectionOnly);
        Assert.EndsWith("encoder-model.fp16.onnx", entry.DownloadFileSources["encoder-model.onnx"], StringComparison.Ordinal);
        Assert.EndsWith("decoder_joint-model.fp16.onnx", entry.DownloadFileSources["decoder_joint-model.onnx"], StringComparison.Ordinal);
        Assert.All(entry.DownloadFiles, file => Assert.True(entry.DownloadFileHashes.ContainsKey(file)));
        Assert.Single(entry.Variants);
        Assert.NotNull(entry.Variants[0].SupportedProviders);
        Assert.Equal(new[] { "cuda" }, entry.Variants[0].SupportedProviders!);
    }
}
