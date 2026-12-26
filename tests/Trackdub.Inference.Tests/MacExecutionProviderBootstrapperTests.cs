using System.Runtime.Versioning;
using Trackdub.Domain;
using Trackdub.Inference.Onnx.ExecutionProviders.Mac;

namespace Trackdub.Inference.Tests;

/// <summary>
/// Tests for MacExecutionProviderBootstrapper: CoreML follows a real runtime readiness probe,
/// CPU always succeeds, and all non-macOS EPs fall back to CPU.
/// </summary>
[SupportedOSPlatform("macos10.15")]
public sealed class MacExecutionProviderBootstrapperTests
{
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public async Task CoreMl_follows_runtime_readiness_probe(bool isReady)
    {
        var probe = new StubCoreMlReadinessProbe(isReady);
        var bootstrapper = new MacExecutionProviderBootstrapper(probe);

        var result = await bootstrapper.BootstrapAsync(
            ExecutionProviderKind.CoreMl,
            allowDownloads: false,
            default);

        Assert.Equal(isReady, result.Succeeded);
        Assert.Equal(
            isReady ? ExecutionProviderKind.CoreMl : ExecutionProviderKind.Cpu,
            result.SelectedProvider);
        Assert.Equal(1, probe.CallCount);
        if (!isReady)
        {
            Assert.NotNull(result.FailureReason);
            Assert.Contains("fake Core ML probe", result.FailureReason, StringComparison.OrdinalIgnoreCase);
        }
    }

    [Fact]
    public async Task Cpu_always_succeeds()
    {
        var bootstrapper = new MacExecutionProviderBootstrapper();

        var result = await bootstrapper.BootstrapAsync(ExecutionProviderKind.Cpu, allowDownloads: false, default);

        Assert.True(result.Succeeded);
        Assert.Equal(ExecutionProviderKind.Cpu, result.SelectedProvider);
    }

    [Fact]
    public async Task DirectMl_falls_back_to_Cpu_on_macOS()
    {
        var bootstrapper = new MacExecutionProviderBootstrapper();

        var result = await bootstrapper.BootstrapAsync(ExecutionProviderKind.DirectMl, allowDownloads: false, default);

        Assert.False(result.Succeeded);
        Assert.Equal(ExecutionProviderKind.Cpu, result.SelectedProvider);
    }

    [Fact]
    public async Task TensorRTRtx_falls_back_to_Cpu_on_macOS()
    {
        var bootstrapper = new MacExecutionProviderBootstrapper();

        var result = await bootstrapper.BootstrapAsync(ExecutionProviderKind.TensorRTRtx, allowDownloads: false, default);

        Assert.False(result.Succeeded);
        Assert.Equal(ExecutionProviderKind.Cpu, result.SelectedProvider);
    }

    [Fact]
    public async Task Cuda_falls_back_to_Cpu_on_macOS()
    {
        var bootstrapper = new MacExecutionProviderBootstrapper();

        var result = await bootstrapper.BootstrapAsync(ExecutionProviderKind.Cuda, allowDownloads: false, default);

        Assert.False(result.Succeeded);
        Assert.Equal(ExecutionProviderKind.Cpu, result.SelectedProvider);
    }

    [Fact]
    public async Task TensorRt_falls_back_to_Cpu_on_macOS()
    {
        var bootstrapper = new MacExecutionProviderBootstrapper();

        var result = await bootstrapper.BootstrapAsync(ExecutionProviderKind.TensorRt, allowDownloads: false, default);

        Assert.False(result.Succeeded);
        Assert.Equal(ExecutionProviderKind.Cpu, result.SelectedProvider);
    }

    [Fact]
    public async Task CheckReadiness_returns_same_result_as_Bootstrap_for_CoreMl()
    {
        var bootstrapper = new MacExecutionProviderBootstrapper(new StubCoreMlReadinessProbe(isReady: true));

        var bootstrap = await bootstrapper.BootstrapAsync(ExecutionProviderKind.CoreMl, allowDownloads: false, default);
        var readiness = await bootstrapper.CheckReadinessAsync(ExecutionProviderKind.CoreMl, default);

        Assert.Equal(bootstrap.Succeeded, readiness.Succeeded);
        Assert.Equal(bootstrap.SelectedProvider, readiness.SelectedProvider);
    }

    [Theory]
    [InlineData(ExecutionProviderKind.DirectMl)]
    [InlineData(ExecutionProviderKind.TensorRTRtx)]
    [InlineData(ExecutionProviderKind.OpenVino)]
    [InlineData(ExecutionProviderKind.Cuda)]
    [InlineData(ExecutionProviderKind.TensorRt)]
    [InlineData(ExecutionProviderKind.Migraphx)]
    [InlineData(ExecutionProviderKind.Qnn)]
    [InlineData(ExecutionProviderKind.OpenVinoCatalog)]
    [InlineData(ExecutionProviderKind.VitisAi)]
    public async Task Failed_result_carries_non_null_failure_reason(ExecutionProviderKind provider)
    {
        var bootstrapper = new MacExecutionProviderBootstrapper();

        var result = await bootstrapper.BootstrapAsync(provider, allowDownloads: false, default);

        Assert.False(result.Succeeded);
        Assert.NotNull(result.FailureReason);
    }

    private sealed class StubCoreMlReadinessProbe(bool isReady) : ICoreMlReadinessProbe
    {
        public int CallCount { get; private set; }

        public Task<CoreMlReadinessReport> ProbeAsync(CancellationToken cancellationToken = default)
        {
            CallCount++;
            return Task.FromResult(new CoreMlReadinessReport(
                IsSupportedPlatform: true,
                IsOrtProviderListed: isReady,
                CanAppendSessionOptions: isReady,
                SmokeTestPassed: isReady,
                isReady ? CoreMlReadinessBlocker.None : CoreMlReadinessBlocker.SmokeSessionFailed,
                isReady ? "fake Core ML probe passed" : "fake Core ML probe failed"));
        }
    }
}