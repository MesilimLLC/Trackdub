using System.Runtime.InteropServices;
using Microsoft.ML.OnnxRuntime;
using Trackdub.Inference.Onnx;
using Trackdub.Inference.Onnx.WinMlCatalog;

namespace Trackdub.Inference.Onnx.Tests;

public sealed class OnnxModelBenchmarkRunnerAutoPolicyTests
{
    [Theory]
    [InlineData(true, Architecture.Arm64, true)]
    [InlineData(true, Architecture.X64, false)]
    [InlineData(false, Architecture.Arm64, false)]
    [InlineData(false, Architecture.X64, false)]
    public void ShouldPreferCpuInAutoBenchmark_ReturnsTrueOnlyOnWindowsArm64(
        bool isWindows,
        Architecture architecture,
        bool expected)
    {
        Assert.Equal(expected, OnnxModelBenchmarkRunner.ShouldPreferCpuInAutoBenchmark(isWindows, architecture));
    }

    [Fact]
    public void ProfileContainsExecutionProviderNode_ReturnsTrue_WhenQnnNodeExistsAlongsideCpuBoundary()
    {
        const string json = """
            [
              {"cat":"Node","name":"input.1_QuantizeLinear","args":{"provider":"CPUExecutionProvider"}},
              {"cat":"Node","name":"QNNExecutionProvider_subgraph_0","args":{"provider":"QNNExecutionProvider"}}
            ]
            """;

        Assert.True(OnnxModelBenchmarkRunner.ProfileContainsExecutionProviderNode(json, "QNNExecutionProvider"));
    }

    [Fact]
    public void ProfileContainsExecutionProviderNode_ReturnsFalse_WhenOnlyCpuNodesExist()
    {
        const string json = """
            [
              {"cat":"Session","name":"model_loading_uri","args":{"provider":"QNNExecutionProvider"}},
              {"cat":"Node","name":"Conv_0","args":{"provider":"CPUExecutionProvider"}}
            ]
            """;

        Assert.False(OnnxModelBenchmarkRunner.ProfileContainsExecutionProviderNode(json, "QNNExecutionProvider"));
    }

    [Theory]
    [InlineData("")]
    [InlineData("not-json")]
    public void ProfileContainsExecutionProviderNode_ReturnsFalse_OnEmptyOrMalformedJson(string json)
    {
        Assert.False(OnnxModelBenchmarkRunner.ProfileContainsExecutionProviderNode(json, "QNNExecutionProvider"));
    }

    [Fact]
    public void AnalyzeProfileExecutionProviderCoverage_ComputesNodeCountsAndDurations()
    {
        const string json = """
            [
              {"cat":"Node","dur":100,"name":"input.1_QuantizeLinear","args":{"provider":"CPUExecutionProvider"}},
              {"cat":"Node","dur":900,"name":"QNNExecutionProvider_subgraph_0","args":{"provider":"QNNExecutionProvider"}}
            ]
            """;

        var coverage = OnnxModelBenchmarkRunner.AnalyzeProfileExecutionProviderCoverage(json, "QNNExecutionProvider");

        Assert.Equal(1, coverage.TargetProviderNodeCount);
        Assert.Equal(1, coverage.CpuNodeCount);
        Assert.Equal(900, coverage.TargetProviderDurationUs);
        Assert.Equal(1000, coverage.TotalNodeDurationUs);
    }

    [Fact]
    public void BuildDefaultProviderOptions_SetsBurstAndOpt3_OnlyForQnnNpu()
    {
        var npuOptions = WinMlCatalogSessionOptionsExtensions.BuildDefaultProviderOptions(
            "QNNExecutionProvider",
            OrtHardwareDeviceType.NPU);

        Assert.NotNull(npuOptions);
        Assert.Equal("burst", npuOptions["htp_performance_mode"]);
        Assert.Equal("3", npuOptions["htp_graph_finalization_optimization_mode"]);

        Assert.Null(WinMlCatalogSessionOptionsExtensions.BuildDefaultProviderOptions(
            "QNNExecutionProvider",
            OrtHardwareDeviceType.GPU));
        Assert.Null(WinMlCatalogSessionOptionsExtensions.BuildDefaultProviderOptions(
            "OpenVINOExecutionProvider",
            OrtHardwareDeviceType.NPU));
        Assert.Null(WinMlCatalogSessionOptionsExtensions.BuildDefaultProviderOptions(
            "VitisAIExecutionProvider",
            OrtHardwareDeviceType.NPU));
    }
}
