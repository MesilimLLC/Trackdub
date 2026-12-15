using System.Runtime.InteropServices;
using Trackdub.Inference.Onnx;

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

    [Theory]
    [InlineData(true, Architecture.Arm64, false, true)]
    [InlineData(true, Architecture.Arm64, true, false)]
    [InlineData(true, Architecture.X64, false, false)]
    [InlineData(false, Architecture.Arm64, false, false)]
    public void ShouldUseCpuForAutoBenchmark_PreservesCatalogPolicyPrecedence(
        bool isWindows,
        Architecture architecture,
        bool catalogDevicePolicyActive,
        bool expected)
    {
        Assert.Equal(
            expected,
            OnnxModelBenchmarkRunner.ShouldUseCpuForAutoBenchmark(
                isWindows,
                architecture,
                catalogDevicePolicyActive));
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

}
