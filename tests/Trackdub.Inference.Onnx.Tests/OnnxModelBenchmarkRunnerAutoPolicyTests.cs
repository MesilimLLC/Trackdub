using System.Runtime.InteropServices;
using Trackdub.Contracts.ApplicationContracts;
using Trackdub.Inference.Onnx;
using Trackdub.Inference.Onnx.WindowsMl;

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
    [InlineData(true, Architecture.Arm64, WindowsMlExecutionDevicePolicy.Explicit, true)]
    [InlineData(true, Architecture.Arm64, WindowsMlExecutionDevicePolicy.PreferNpu, false)]
    [InlineData(true, Architecture.X64, WindowsMlExecutionDevicePolicy.Explicit, false)]
    [InlineData(false, Architecture.Arm64, WindowsMlExecutionDevicePolicy.Explicit, false)]
    public void ShouldUseCpuForAutoBenchmark_PreservesCatalogPolicyPrecedence(
        bool isWindows,
        Architecture architecture,
        WindowsMlExecutionDevicePolicy devicePolicy,
        bool expected)
    {
        Assert.Equal(
            expected,
            OnnxModelBenchmarkRunner.ShouldUseCpuForAutoBenchmark(
                isWindows,
                architecture,
                devicePolicy));
    }

    [Theory]
    [InlineData(true, WindowsMlExecutionDevicePolicy.Explicit, false)]
    [InlineData(true, WindowsMlExecutionDevicePolicy.MaxPerformance, true)]
    [InlineData(true, WindowsMlExecutionDevicePolicy.PreferNpu, true)]
    [InlineData(false, WindowsMlExecutionDevicePolicy.MaxPerformance, false)]
    public void ShouldUseCatalogDevicePolicyForAutoBenchmark_UsesActualPolicyState(
        bool isWindows,
        WindowsMlExecutionDevicePolicy devicePolicy,
        bool expected)
    {
        Assert.Equal(
            expected,
            OnnxModelBenchmarkRunner.ShouldUseCatalogDevicePolicyForAutoBenchmark(isWindows, devicePolicy));
    }

    [Theory]
    [InlineData(WindowsMlExecutionDevicePolicy.DefaultRender)]
    [InlineData(WindowsMlExecutionDevicePolicy.MinPower)]
    public void ShouldUseCatalogDevicePolicyForAutoBenchmark_RequiresMapperSupport(
        WindowsMlExecutionDevicePolicy devicePolicy)
    {
        Assert.Equal(
            WindowsMlExecutionDevicePolicyMapper.CanApply(devicePolicy),
            OnnxModelBenchmarkRunner.ShouldUseCatalogDevicePolicyForAutoBenchmark(true, devicePolicy));
    }

    [Fact]
    public void ResolveVerifiedQnnProviderLabel_RejectsCpuOnlyProfile()
    {
        const string cpuOnlyProfile = """
            [
              {"cat":"Node","dur":1000,"name":"Conv_0","args":{"provider":"CPUExecutionProvider"}}
            ]
            """;

        bool provesQnnExecution = OnnxModelBenchmarkRunner.ProfileContainsExecutionProviderNode(
            cpuOnlyProfile,
            "QNNExecutionProvider");

        Assert.Throws<InvalidOperationException>(
            () => OnnxModelBenchmarkRunner.ResolveVerifiedQnnProviderLabel("cpu", () => provesQnnExecution));
    }

    [Fact]
    public void ResolveVerifiedQnnProviderLabel_AcceptsQnnExecutionBehindCpuInputBoundary()
    {
        const string qnnBehindCpuBoundaryProfile = """
            [
              {"cat":"Node","dur":100,"name":"input.1_QuantizeLinear","args":{"provider":"CPUExecutionProvider"}},
              {"cat":"Node","dur":900,"name":"QNNExecutionProvider_subgraph_0","args":{"provider":"QNNExecutionProvider"}}
            ]
            """;

        bool provesQnnExecution = OnnxModelBenchmarkRunner.ProfileContainsExecutionProviderNode(
            qnnBehindCpuBoundaryProfile,
            "QNNExecutionProvider");

        Assert.Equal(
            "qnn",
            OnnxModelBenchmarkRunner.ResolveVerifiedQnnProviderLabel("cpu", () => provesQnnExecution));
    }

    [Fact]
    public void ResolveVerifiedQnnProviderLabel_KeepsQnnLabelWithoutRunningTheProbe()
    {
        bool probeRan = false;

        Assert.Equal(
            "qnn",
            OnnxModelBenchmarkRunner.ResolveVerifiedQnnProviderLabel("qnn", () =>
            {
                probeRan = true;
                return true;
            }));
        Assert.False(probeRan);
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
