using Trackdub.Inference.Onnx.EpContext;
using Trackdub.Inference.Onnx.Qwen3Asr;

namespace Trackdub.Inference.Onnx.Tests;

public sealed class Qwen3AsrTrtProfilesTests
{
    [Fact]
    public void Resolve_maps_an_unknown_qwen_export_to_implicit_decoder_profiles()
    {
        string root = Path.Join("models", "qwen3-asr-0.6b-onnx");

        Assert.Same(Qwen3AsrTrtProfiles.Encoder, Qwen3AsrTrtProfiles.Resolve(Path.Join(root, "encoder.onnx")));
        Assert.Same(Qwen3AsrTrtProfiles.Decoder, Qwen3AsrTrtProfiles.Resolve(Path.Join(root, "decoder_init.onnx")));
        Assert.Same(Qwen3AsrTrtProfiles.Decoder, Qwen3AsrTrtProfiles.Resolve(Path.Join(root, "decoder_step.onnx")));
    }

    [Fact]
    public void Resolve_rejects_non_qwen3_paths()
    {
        Assert.Null(Qwen3AsrTrtProfiles.Resolve(Path.Join("models", "whisper", "encoder.onnx")));
        Assert.Null(Qwen3AsrTrtProfiles.Resolve(Path.Join("models", "qwen3-asr-0.6b-onnx", "embed_tokens.bin")));
    }

    [Fact]
    public void EpContext_resolve_returns_qwen3_profiles_without_opening_the_model()
    {
        // A missing export has no known decoder signature and keeps the implicit profile.
        string decoderStep = Path.Join("models", "qwen3-asr-0.6b-onnx", "decoder_step.onnx");
        Assert.Same(Qwen3AsrTrtProfiles.Decoder, EpContextTrtProfiles.Resolve(decoderStep));
    }

    [Fact]
    public void Encoder_keeps_bounded_mel_profile()
    {
        Assert.Equal("0", Qwen3AsrTrtProfiles.Encoder["enable_cuda_graph"]);
        Assert.Equal("mel:1x128x1", Qwen3AsrTrtProfiles.Encoder["trt_profile_min_shapes"]);
        Assert.Equal("mel:1x128x3000", Qwen3AsrTrtProfiles.Encoder["trt_profile_max_shapes"]);
        Assert.Equal("mel:1x128x3000", Qwen3AsrTrtProfiles.Encoder["trt_profile_opt_shapes"]);
    }

    [Fact]
    public void Unknown_decoder_opts_out_of_cuda_graph_without_shape_profiles()
    {
        Assert.Equal("0", Qwen3AsrTrtProfiles.Decoder["enable_cuda_graph"]);
        Assert.DoesNotContain(Qwen3AsrTrtProfiles.Decoder.Keys, static key => key.StartsWith("trt_profile_", StringComparison.Ordinal));
    }

    [Theory]
    [InlineData("decoder_init.onnx", "9d43df2bd332f039422bcf77b4ddfd09c8d15d334879d4ed316727b0eb06e57f",
        "input_ids:1x512", "audio_features:1x390x1024")]
    [InlineData("decoder_step.onnx", "c5bb74a3758cd2e2e1bbb0c0b075b368fcca900a087cf688cf7909576b6c497a",
        "input_embeds:1x1x1024", "past_values:28x1x8x880x128")]
    public void Bundled_decoder_profiles_match_their_own_inputs(string name, string hash, string input, string outputOfPrefill)
    {
        var profile = Qwen3AsrTrtProfiles.ResolveDecoderProfile(name, hash);
        Assert.Equal("0", profile["enable_cuda_graph"]);
        Assert.Contains(input, profile["trt_profile_max_shapes"]);
        Assert.Contains(outputOfPrefill, profile["trt_profile_max_shapes"]);

        string otherRole = name == "decoder_init.onnx" ? "decoder_step.onnx" : "decoder_init.onnx";
        Assert.Same(Qwen3AsrTrtProfiles.Decoder, Qwen3AsrTrtProfiles.ResolveDecoderProfile(otherRole, hash));
    }
}
