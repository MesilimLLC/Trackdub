using Trackdub.Inference.Onnx.EpContext;
using Trackdub.Inference.Onnx.ParakeetTdt;
using Trackdub.Inference.Onnx.SortFormer;
using Trackdub.Inference.Onnx.Whisper;

namespace Trackdub.Inference.Onnx.Tests;

public sealed class EpContextTrtProfilesTests
{
    private static readonly string[] SortFormerStreamingInputs =
        ["chunk", "chunk_lengths", "spkcache", "spkcache_lengths", "fifo", "fifo_lengths"];

    private static readonly string[] ParakeetEncoderInputs =
        ["audio_signal", "length"];

    [Fact]
    public void SortFormer_streaming_export_resolves_the_production_profile()
    {
        Assert.Same(SortFormerDiarizationEngine.TrtOptions, EpContextTrtProfiles.Resolve(SortFormerStreamingInputs));
    }

    [Fact]
    public void Parakeet_encoder_resolves_production_profile_and_matches_compile_options_identity()
    {
        IReadOnlyDictionary<string, string>? resolved = EpContextTrtProfiles.Resolve(ParakeetEncoderInputs);
        Assert.Same(ParakeetTdtOnnxAudioTranscriptionEngine.TrtEncoderOptions, resolved);

        string aotIdentity = EpContextArtifact.BuildCompileOptionsIdentity(
            OnnxExecutionSessionFactory.BuildTensorRtRtxOptions(resolved),
            embedEpContext: false);
        string prodIdentity = EpContextArtifact.BuildCompileOptionsIdentity(
            OnnxExecutionSessionFactory.BuildTensorRtRtxOptions(ParakeetTdtOnnxAudioTranscriptionEngine.TrtEncoderOptions),
            embedEpContext: false);

        Assert.Equal(prodIdentity, aotIdentity);
    }

    [Theory]
    [InlineData(80)]
    [InlineData(128)]
    public void Whisper_encoder_model_resolves_production_profile_and_matches_compile_options_identity(int melBins)
    {
        string tempRoot = Path.Join(Path.GetTempPath(), "trackdub-epc-whisper-" + Guid.NewGuid().ToString("N"));
        string onnxDir = Path.Join(tempRoot, "onnx");
        Directory.CreateDirectory(onnxDir);
        string modelPath = Path.Join(onnxDir, "encoder_model.onnx");
        try
        {
            File.WriteAllBytes(modelPath, TestOnnxModels.BuildUnaryModel("input_features", "last_hidden_state", [1, melBins, 3000]));
            IReadOnlyDictionary<string, string>? resolved = EpContextTrtProfiles.Resolve(modelPath);
            Assert.NotNull(resolved);

            Dictionary<string, string> prodProfile = WhisperOnnxAudioTranscriptionEngine.BuildTrtEncoderOptions(melBins);
            string aotIdentity = EpContextArtifact.BuildCompileOptionsIdentity(
                OnnxExecutionSessionFactory.BuildTensorRtRtxOptions(resolved),
                embedEpContext: true);
            string prodIdentity = EpContextArtifact.BuildCompileOptionsIdentity(
                OnnxExecutionSessionFactory.BuildTensorRtRtxOptions(prodProfile),
                embedEpContext: true);

            Assert.Equal(prodIdentity, aotIdentity);
        }
        finally
        {
            Directory.Delete(tempRoot, recursive: true);
        }
    }

    [Fact]
    public void Whisper_encoder_with_symbolic_mel_reads_preprocessor_config()
    {
        string tempRoot = Path.Join(Path.GetTempPath(), "trackdub-epc-whisper-sym-" + Guid.NewGuid().ToString("N"));
        string onnxDir = Path.Join(tempRoot, "onnx");
        Directory.CreateDirectory(onnxDir);
        string modelPath = Path.Join(onnxDir, "encoder_model.onnx");
        try
        {
            File.WriteAllText(Path.Join(tempRoot, "preprocessor_config.json"), """{"feature_size": 128}""");
            File.WriteAllBytes(modelPath, TestOnnxModels.BuildUnaryModel("input_features", "last_hidden_state", [1, -1, 3000]));

            IReadOnlyDictionary<string, string>? resolved = EpContextTrtProfiles.Resolve(modelPath);
            Assert.NotNull(resolved);
            Assert.Equal("input_features:1x128x3000", resolved["trt_profile_opt_shapes"]);
        }
        finally
        {
            Directory.Delete(tempRoot, recursive: true);
        }
    }

    [Fact]
    public void LatentSync_whisper_encoder_keeps_the_default_dynamic_profile()
    {
        string tempRoot = Path.Join(Path.GetTempPath(), "trackdub-epc-latentsync-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(tempRoot);
        string modelPath = Path.Join(tempRoot, "whisper_encoder.onnx");
        try
        {
            File.WriteAllText(Path.Join(tempRoot, "preprocessor_config.json"), """{"feature_size": 80}""");
            File.WriteAllBytes(modelPath, TestOnnxModels.BuildUnaryModel("input_features", "last_hidden_state", [1, -1, 3000]));

            IReadOnlyDictionary<string, string>? resolved = EpContextTrtProfiles.Resolve(modelPath, out string? failureReason);

            Assert.Null(resolved);
            Assert.Null(failureReason);
        }
        finally
        {
            Directory.Delete(tempRoot, recursive: true);
        }
    }

    [Fact]
    public void Whisper_encoder_with_malformed_preprocessor_config_reports_the_sidecar_failure()
    {
        string tempRoot = Path.Join(Path.GetTempPath(), "trackdub-epc-whisper-bad-" + Guid.NewGuid().ToString("N"));
        string onnxDir = Path.Join(tempRoot, "onnx");
        Directory.CreateDirectory(onnxDir);
        string modelPath = Path.Join(onnxDir, "encoder_model.onnx");
        try
        {
            File.WriteAllText(Path.Join(tempRoot, "preprocessor_config.json"), "{ not json");
            File.WriteAllBytes(modelPath, TestOnnxModels.BuildUnaryModel("input_features", "last_hidden_state", [1, -1, 3000]));

            IReadOnlyDictionary<string, string>? resolved = EpContextTrtProfiles.Resolve(modelPath, out string? failureReason);

            Assert.Null(resolved);
            Assert.NotNull(failureReason);
            Assert.Contains("preprocessor_config.json", failureReason, StringComparison.OrdinalIgnoreCase);
        }
        finally
        {
            Directory.Delete(tempRoot, recursive: true);
        }
    }

    [Fact]
    public void SortFormer_profile_names_only_real_streaming_inputs_with_consistent_bounds()
    {
        foreach (string key in new[] { "trt_profile_min_shapes", "trt_profile_opt_shapes", "trt_profile_max_shapes" })
        {
            Dictionary<string, int[]> shapes = ParseProfile(SortFormerDiarizationEngine.TrtOptions[key]);
            Assert.Subset(SortFormerStreamingInputs.ToHashSet(), shapes.Keys.ToHashSet());
            Assert.Equal([1, 3040, 128], shapes["chunk"]);
        }

        Dictionary<string, int[]> min = ParseProfile(SortFormerDiarizationEngine.TrtOptions["trt_profile_min_shapes"]);
        Dictionary<string, int[]> max = ParseProfile(SortFormerDiarizationEngine.TrtOptions["trt_profile_max_shapes"]);
        // The first streaming step feeds an empty speaker cache and FIFO.
        Assert.Equal([1, 0, 512], min["spkcache"]);
        Assert.Equal([1, 0, 512], min["fifo"]);
        Assert.Equal([1, 188, 512], max["spkcache"]);
        Assert.Equal([1, 40, 512], max["fifo"]);
    }

    [Fact]
    public void Nemotron_encoder_resolves_prompt_aware_profile()
    {
        IReadOnlyDictionary<string, string>? withPrompt = EpContextTrtProfiles.Resolve(
            ["processed_signal", "processed_signal_length", "cache_last_channel", "cache_last_time", "cache_last_channel_len", "prompt_index"]);
        IReadOnlyDictionary<string, string>? withoutPrompt = EpContextTrtProfiles.Resolve(
            ["processed_signal", "processed_signal_length", "cache_last_channel", "cache_last_time", "cache_last_channel_len"]);

        Assert.NotNull(withPrompt);
        Assert.NotNull(withoutPrompt);
        Assert.Contains("prompt_index:1", withPrompt["trt_profile_min_shapes"], StringComparison.Ordinal);
        Assert.DoesNotContain("prompt_index", withoutPrompt["trt_profile_min_shapes"], StringComparison.Ordinal);
    }

    [Fact]
    public void Unknown_graphs_keep_the_default_dynamic_profile()
    {
        Assert.Null(EpContextTrtProfiles.Resolve(["input", "state", "sr"]));
    }

    private static Dictionary<string, int[]> ParseProfile(string profile) =>
        profile.Split(',')
            .Select(static entry => entry.Split(':'))
            .ToDictionary(
                static parts => parts[0],
                static parts => parts[1].Split('x').Select(int.Parse).ToArray());

}
