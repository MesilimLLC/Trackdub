using Trackdub.Inference.Onnx.NemotronAsr;

namespace Trackdub.Inference.Onnx.Tests;

public sealed class NemotronAsrSessionOptionsTests
{
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void Shared_runtime_and_smoke_options_opt_out_of_cuda_graphs_for_both_sessions(bool hasPromptInput)
    {
        NemotronAsrEncoderTrtProfiles.SessionOptions options =
            NemotronAsrEncoderTrtProfiles.BuildRuntimeOptions(hasPromptInput);

        Assert.Equal("0", OnnxExecutionSessionFactory.BuildTensorRtRtxOptions(options.Encoder)["enable_cuda_graph"]);
        Assert.Equal("0", OnnxExecutionSessionFactory.BuildTensorRtRtxOptions(options.Decoder)["enable_cuda_graph"]);
        foreach ((string name, string shape) in NemotronAsrEncoderTrtProfiles.BuildOptions(hasPromptInput))
        {
            Assert.Equal(shape, options.Encoder[name]);
        }

        Assert.Equal("0", options.Encoder["enable_cuda_graph"]);
        Assert.Equal("0", options.Decoder["enable_cuda_graph"]);
        Assert.Equal(
            "encoder_outputs:1x1024x1,targets:1x1,target_length:1,input_states_1:2x1x640,input_states_2:2x1x640",
            options.Decoder["trt_profile_max_shapes"]);
        Assert.Equal(
            options.Decoder["trt_profile_max_shapes"],
            options.Decoder["trt_profile_min_shapes"]);
        Assert.Equal(
            options.Decoder["trt_profile_max_shapes"],
            options.Decoder["trt_profile_opt_shapes"]);
    }

    [Fact]
    public void Benchmark_profiles_leave_capture_mode_under_caller_control() =>
        Assert.DoesNotContain("enable_cuda_graph", NemotronAsrEncoderTrtProfiles.BuildOptions(hasPromptInput: true).Keys);

    [Fact]
    public void Qwen3_asr_encoder_opts_out_of_the_cuda_graph_default() =>
        Assert.Equal(
            "0",
            OnnxExecutionSessionFactory.BuildTensorRtRtxOptionsWithOverride(
                Qwen3Asr.Qwen3AsrTrtProfiles.Encoder,
                OnnxExecutionSessionFactory.DefaultEnableCudaGraph,
                cudaGraphOverride: null)["enable_cuda_graph"]);
}
