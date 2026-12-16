using Trackdub.Contracts.ApplicationContracts;
using Trackdub.Domain;
using Trackdub.Inference.Onnx.Pool;

namespace Trackdub.Inference.Onnx.Tests;

public sealed class CudaSessionOptionsTests
{
    [Fact]
    public void BuildCudaOptions_SetsExpectedTuningDefaultsAndDisablesCudaGraphByDefault()
    {
        IReadOnlyDictionary<string, string> options = OnnxExecutionSessionFactory.BuildCudaOptions(
            additionalOptions: null,
            cudaGraphOverride: string.Empty);

        Assert.Equal("0", options["device_id"]);
        Assert.Equal("kNextPowerOfTwo", options["arena_extend_strategy"]);
        Assert.Equal("HEURISTIC", options["cudnn_conv_algo_search"]);
        Assert.Equal("1", options["cudnn_conv_use_max_workspace"]);
        Assert.Equal("1", options["do_copy_in_default_stream"]);
        Assert.Equal("0", options["enable_cuda_graph"]);
    }

    [Fact]
    public void BuildCudaOptions_FiltersTrtAndNvKeysAndAllowsCallerOptIn()
    {
        var callerOptions = new Dictionary<string, string>(StringComparer.Ordinal)
        {
            ["enable_cuda_graph"] = "1",
            ["trt_profile_min_shapes"] = "mel:1x128x1",
            ["nv_profile_max_shapes"] = "mel:1x128x3000",
            ["arena_extend_strategy"] = "kSameAsRequested",
        };

        IReadOnlyDictionary<string, string> options = OnnxExecutionSessionFactory.BuildCudaOptions(
            callerOptions,
            cudaGraphOverride: string.Empty);

        Assert.Equal("1", options["enable_cuda_graph"]);
        Assert.Equal("kSameAsRequested", options["arena_extend_strategy"]);
        Assert.False(options.ContainsKey("trt_profile_min_shapes"));
        Assert.False(options.ContainsKey("nv_profile_max_shapes"));
    }

    [Theory]
    [InlineData("on", "1")]
    [InlineData("off", "0")]
    [InlineData("true", "1")]
    [InlineData("false", "0")]
    public void BuildCudaOptions_EnvironmentOverrideWinsOverCallerOption(string overrideValue, string expected)
    {
        var callerOptions = new Dictionary<string, string>(StringComparer.Ordinal)
        {
            ["enable_cuda_graph"] = expected == "1" ? "0" : "1",
        };

        IReadOnlyDictionary<string, string> options = OnnxExecutionSessionFactory.BuildCudaOptions(
            callerOptions,
            cudaGraphOverride: overrideValue);

        Assert.Equal(expected, options["enable_cuda_graph"]);
    }

    [Fact]
    public void SessionOptionsFingerprint_DifferentiatesCudaGraphOptInForCudaProvider()
    {
        string offFingerprint = OnnxExecutionSessionFactory.BuildSessionOptionsFingerprintForTuning(
            ExecutionProviderKind.Cuda,
            WindowsMlExecutionDevicePolicy.Explicit,
            additionalTrtOptions: null,
            enableCudaGraph: false);

        string onFingerprint = OnnxExecutionSessionFactory.BuildSessionOptionsFingerprintForTuning(
            ExecutionProviderKind.Cuda,
            WindowsMlExecutionDevicePolicy.Explicit,
            additionalTrtOptions: new Dictionary<string, string>(StringComparer.Ordinal)
            {
                ["enable_cuda_graph"] = "1",
            },
            enableCudaGraph: false);

        Assert.NotEqual(offFingerprint, onFingerprint);
    }
}
