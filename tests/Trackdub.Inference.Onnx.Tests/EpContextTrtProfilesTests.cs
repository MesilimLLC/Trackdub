using Microsoft.ML.OnnxRuntime;
using Trackdub.Inference.Onnx.DeepFilterNet;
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
    public void SortFormer_split_tail_resolves_production_profile_and_matches_compile_options_identity()
    {
        IReadOnlyDictionary<string, string>? resolved = EpContextTrtProfiles.Resolve(
            [SortFormerRtxSplit.EmbeddingsName, SortFormerRtxSplit.LengthsName, "spkcache", "spkcache_lengths", "fifo", "fifo_lengths"]);
        Assert.Same(SortFormerDiarizationEngine.SplitTailTrtOptions, resolved);

        string aotIdentity = EpContextArtifact.BuildCompileOptionsIdentity(
            OnnxExecutionSessionFactory.BuildTensorRtRtxOptions(resolved),
            embedEpContext: false);
        string prodIdentity = EpContextArtifact.BuildCompileOptionsIdentity(
            OnnxExecutionSessionFactory.BuildTensorRtRtxOptions(SortFormerDiarizationEngine.SplitTailTrtOptions),
            embedEpContext: false);

        Assert.Equal(prodIdentity, aotIdentity);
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
            File.WriteAllText(
                Path.Join(tempRoot, "preprocessor_config.json"),
                $$"""{"feature_size": {{melBins}}}""");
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
            WhisperSidecarCaches.Remove(tempRoot);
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
            WhisperSidecarCaches.Remove(tempRoot);
            Directory.Delete(tempRoot, recursive: true);
        }
    }

    [Theory]
    [InlineData(80, 128)]
    [InlineData(128, 80)]
    public void Whisper_encoder_static_mel_uses_the_sidecar_feature_size(
        int staticMelBins,
        int sidecarMelBins)
    {
        string tempRoot = Path.Join(Path.GetTempPath(), "trackdub-epc-whisper-static-sidecar-" + Guid.NewGuid().ToString("N"));
        string onnxDir = Path.Join(tempRoot, "onnx");
        Directory.CreateDirectory(onnxDir);
        string modelPath = Path.Join(onnxDir, "encoder_model.onnx");
        try
        {
            File.WriteAllText(
                Path.Join(tempRoot, "preprocessor_config.json"),
                $$"""{"feature_size": {{sidecarMelBins}}}""");
            File.WriteAllBytes(
                modelPath,
                TestOnnxModels.BuildUnaryModel("input_features", "last_hidden_state", [1, staticMelBins, 3000]));

            IReadOnlyDictionary<string, string>? resolved = EpContextTrtProfiles.Resolve(modelPath);

            Assert.NotNull(resolved);
            Assert.Equal(
                $"input_features:1x{sidecarMelBins}x3000",
                resolved["trt_profile_opt_shapes"]);
        }
        finally
        {
            WhisperSidecarCaches.Remove(tempRoot);
            Directory.Delete(tempRoot, recursive: true);
        }
    }

    [Fact]
    public void Whisper_encoder_static_mel_without_sidecar_reports_unresolved_profile_when_it_differs_from_production_default()
    {
        string tempRoot = Path.Join(Path.GetTempPath(), "trackdub-epc-whisper-static-no-sidecar-" + Guid.NewGuid().ToString("N"));
        string onnxDir = Path.Join(tempRoot, "onnx");
        Directory.CreateDirectory(onnxDir);
        string modelPath = Path.Join(onnxDir, "encoder_model.onnx");
        try
        {
            File.WriteAllBytes(modelPath, TestOnnxModels.BuildUnaryModel("input_features", "last_hidden_state", [1, 128, 3000]));

            IReadOnlyDictionary<string, string>? resolved = EpContextTrtProfiles.Resolve(modelPath, out string? failureReason);

            Assert.Null(resolved);
            Assert.NotNull(failureReason);
            Assert.Contains("preprocessor_config.json", failureReason, StringComparison.OrdinalIgnoreCase);
            Assert.Contains("production uses the default 80", failureReason, StringComparison.OrdinalIgnoreCase);
        }
        finally
        {
            WhisperSidecarCaches.Remove(tempRoot);
            Directory.Delete(tempRoot, recursive: true);
        }
    }

    [Fact]
    public void LatentSync_whisper_encoder_keeps_the_default_dynamic_profile()
    {
        string tempRoot = Path.Join(Path.GetTempPath(), "trackdub-epc-latentsync-" + Guid.NewGuid().ToString("N"));
        string onnxDir = Path.Join(tempRoot, "onnx");
        Directory.CreateDirectory(onnxDir);
        string modelPath = Path.Join(onnxDir, "whisper_encoder.onnx");
        try
        {
            File.WriteAllText(Path.Join(tempRoot, "preprocessor_config.json"), """{"feature_size": 80}""");
            File.WriteAllBytes(Path.Join(tempRoot, "unet.onnx"), []);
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
    public void LatentSync_root_layout_whisper_encoder_keeps_the_default_dynamic_profile()
    {
        string tempRoot = Path.Join(Path.GetTempPath(), "trackdub-epc-latentsync-root-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(tempRoot);
        string modelPath = Path.Join(tempRoot, "whisper_encoder.onnx");
        try
        {
            File.WriteAllText(Path.Join(tempRoot, "preprocessor_config.json"), """{"feature_size": 80}""");
            File.WriteAllBytes(Path.Join(tempRoot, "unet.onnx"), []);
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
    public void Standalone_whisper_encoder_export_outside_onnx_directory_resolves_production_profile()
    {
        string tempRoot = Path.Join(Path.GetTempPath(), "trackdub-epc-whisper-export-" + Guid.NewGuid().ToString("N"));
        string exportDir = Path.Join(tempRoot, "export");
        Directory.CreateDirectory(exportDir);
        string modelPath = Path.Join(exportDir, "encoder_model.onnx");
        try
        {
            File.WriteAllBytes(modelPath, TestOnnxModels.BuildUnaryModel("input_features", "last_hidden_state", [1, 80, 3000]));

            IReadOnlyDictionary<string, string>? resolved = EpContextTrtProfiles.Resolve(modelPath);

            Assert.NotNull(resolved);
            Assert.Equal("input_features:1x80x3000", resolved["trt_profile_opt_shapes"]);
        }
        finally
        {
            WhisperSidecarCaches.Remove(exportDir);
            Directory.Delete(tempRoot, recursive: true);
        }
    }

    [Theory]
    [InlineData(80, "{ not json")]
    [InlineData(-1, "{ not json")]
    [InlineData(80, "[]")]
    [InlineData(80, "{\"feature_size\":\"128\"}")]
    public void Whisper_encoder_with_malformed_preprocessor_config_reports_the_sidecar_failure(
        int melBins,
        string configContents)
    {
        string tempRoot = Path.Join(Path.GetTempPath(), "trackdub-epc-whisper-bad-" + Guid.NewGuid().ToString("N"));
        string onnxDir = Path.Join(tempRoot, "onnx");
        Directory.CreateDirectory(onnxDir);
        string modelPath = Path.Join(onnxDir, "encoder_model.onnx");
        try
        {
            File.WriteAllText(Path.Join(tempRoot, "preprocessor_config.json"), configContents);
            File.WriteAllBytes(modelPath, TestOnnxModels.BuildUnaryModel("input_features", "last_hidden_state", [1, melBins, 3000]));

            IReadOnlyDictionary<string, string>? resolved = EpContextTrtProfiles.Resolve(modelPath, out string? failureReason);

            Assert.Null(resolved);
            Assert.NotNull(failureReason);
            Assert.Contains("preprocessor_config.json", failureReason, StringComparison.OrdinalIgnoreCase);
        }
        finally
        {
            WhisperSidecarCaches.Remove(tempRoot);
            Directory.Delete(tempRoot, recursive: true);
        }
    }

    [Fact]
    public void TestOnnxModels_use_independent_symbols_for_dynamic_axes()
    {
        using var session = new InferenceSession(
            TestOnnxModels.BuildUnaryModel("input", "output", [1, -1, -1]));
        string[] inputSymbols = session.InputMetadata["input"].SymbolicDimensions!;
        string[] outputSymbols = session.OutputMetadata["output"].SymbolicDimensions!;

        Assert.NotEqual(inputSymbols[1], inputSymbols[2]);
        Assert.Equal(inputSymbols[1], outputSymbols[1]);
        Assert.Equal(inputSymbols[2], outputSymbols[2]);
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
    public void DeepFilterNet3_stateful_graphs_resolve_matching_profiles()
    {
        IReadOnlyDictionary<string, string>? enc = EpContextTrtProfiles.Resolve(["feat_erb", "feat_spec", "state_in_enc_0"]);
        IReadOnlyDictionary<string, string>? erb = EpContextTrtProfiles.Resolve(["emb", "e3", "e2", "e1", "e0", "state_in_erb_0", "state_in_erb_1"]);
        IReadOnlyDictionary<string, string>? df = EpContextTrtProfiles.Resolve(["emb", "c0", "state_in_df_0", "state_in_df_1"]);

        Assert.Same(DeepFilterNetTrtProfiles.Enc, enc);
        Assert.Same(DeepFilterNetTrtProfiles.ErbDec, erb);
        Assert.Same(DeepFilterNetTrtProfiles.DfDec, df);

        Assert.Contains("feat_erb:1x1x602x32", enc!["trt_profile_opt_shapes"], StringComparison.Ordinal);
        Assert.Contains("emb:1x600x512", erb!["trt_profile_opt_shapes"], StringComparison.Ordinal);
        Assert.Contains("c0:1x64x604x96", df!["trt_profile_opt_shapes"], StringComparison.Ordinal);
    }

    [Fact]
    public void Parakeet_predicate_requires_the_parakeet_file_name_not_just_the_shared_input_names()
    {
        string[] sharedDecoderInputs =
            ["encoder_outputs", "targets", "target_length", "input_states_1", "input_states_2"];

        // Nemotron's decoder_joint.onnx has the identical five inputs but empty production
        // decoder TRT options, so it must not receive Parakeet profile stamps.
        Assert.False(EpContextTrtProfiles.IsParakeetDecoderJoint(
            Path.Join("models", "nemotron", "decoder_joint.onnx"), sharedDecoderInputs));
        Assert.True(EpContextTrtProfiles.IsNemotronDecoderJoint(
            Path.Join("models", "nemotron", "decoder_joint.onnx"), sharedDecoderInputs));
        Assert.True(EpContextTrtProfiles.IsParakeetDecoderJoint(
            Path.Join("models", "parakeet", "decoder_joint-model.onnx"), sharedDecoderInputs));
        Assert.False(EpContextTrtProfiles.IsNemotronDecoderJoint(
            Path.Join("models", "parakeet", "decoder_joint-model.onnx"), sharedDecoderInputs));
        Assert.False(EpContextTrtProfiles.IsParakeetDecoderJoint(
            Path.Join("models", "parakeet", "decoder_joint-model.onnx"), ["encoder_outputs", "targets"]));
    }

    [Fact]
    public void Resolve_returns_null_for_an_unreadable_model_instead_of_throwing()
    {
        string missing = Path.Join(
            Path.GetTempPath(), $"trackdub-missing-{Guid.NewGuid():N}", "decoder_joint-model.onnx");

        Assert.Null(EpContextTrtProfiles.Resolve(missing));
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
