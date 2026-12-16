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
    public void BuildCudaOptions_FiltersTrtNvAndCudaGraphKeys()
    {
        // enable_cuda_graph is a TensorRT-RTX profile key in every caller today; it must not
        // leak into a native CUDA fallback session, whose dynamic-shape Run calls cannot
        // satisfy the graph replay contract. Native CUDA graphs are opted into only through
        // the override (environment variable in production, parameter in tests).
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

        Assert.Equal("0", options["enable_cuda_graph"]);
        Assert.Equal("kSameAsRequested", options["arena_extend_strategy"]);
        Assert.False(options.ContainsKey("trt_profile_min_shapes"));
        Assert.False(options.ContainsKey("nv_profile_max_shapes"));
    }

    [Theory]
    [InlineData("on", "1")]
    [InlineData("off", "0")]
    [InlineData("true", "1")]
    [InlineData("false", "0")]
    public void BuildCudaOptions_OverrideParameterSetsCudaGraph(string overrideValue, string expected)
    {
        IReadOnlyDictionary<string, string> options = OnnxExecutionSessionFactory.BuildCudaOptions(
            additionalOptions: null,
            cudaGraphOverride: overrideValue);

        Assert.Equal(expected, options["enable_cuda_graph"]);
    }

    [Fact]
    public void BuildCudaOptions_EnvironmentVariableIsReadWhenNoOverrideArgument()
    {
        // The module initializer clears the variable for the whole assembly, so this test owns
        // the only writer; tests within a class never run in parallel with each other.
        try
        {
            Environment.SetEnvironmentVariable(
                OnnxExecutionSessionFactory.CudaEpCudaGraphsOverrideEnvironmentVariable, "1");

            IReadOnlyDictionary<string, string> options = OnnxExecutionSessionFactory.BuildCudaOptions(
                additionalOptions: null,
                cudaGraphOverride: null);

            Assert.Equal("1", options["enable_cuda_graph"]);
        }
        finally
        {
            Environment.SetEnvironmentVariable(
                OnnxExecutionSessionFactory.CudaEpCudaGraphsOverrideEnvironmentVariable, null);
        }
    }

    [Fact]
    public void SessionOptionsFingerprint_DifferentiatesCudaGraphSettingForCudaProvider()
    {
        // A pool key must not pair a graph-capturing resident session with a non-capturing
        // request. The fingerprint resolves the same environment the session creation sees.
        string offFingerprint = OnnxExecutionSessionFactory.BuildSessionOptionsFingerprintForTuning(
            ExecutionProviderKind.Cuda,
            WindowsMlExecutionDevicePolicy.Explicit,
            additionalTrtOptions: null,
            enableCudaGraph: false);

        try
        {
            Environment.SetEnvironmentVariable(
                OnnxExecutionSessionFactory.CudaEpCudaGraphsOverrideEnvironmentVariable, "1");

            string onFingerprint = OnnxExecutionSessionFactory.BuildSessionOptionsFingerprintForTuning(
                ExecutionProviderKind.Cuda,
                WindowsMlExecutionDevicePolicy.Explicit,
                additionalTrtOptions: null,
                enableCudaGraph: false);

            Assert.NotEqual(offFingerprint, onFingerprint);
        }
        finally
        {
            Environment.SetEnvironmentVariable(
                OnnxExecutionSessionFactory.CudaEpCudaGraphsOverrideEnvironmentVariable, null);
        }
    }
}
