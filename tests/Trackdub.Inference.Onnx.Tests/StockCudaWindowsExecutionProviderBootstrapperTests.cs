using Trackdub.Domain;
using Trackdub.Inference.Onnx.ExecutionProviders;
using Trackdub.Inference.Onnx.ExecutionProviders.Windows;

namespace Trackdub.Inference.Onnx.Tests;

public sealed class StockCudaWindowsExecutionProviderBootstrapperTests
{
    [Fact]
    public async Task Cpu_provider_succeeds_without_native_probing()
    {
        var bootstrapper = new StockCudaWindowsExecutionProviderBootstrapper();

        ExecutionProviderBootstrapResult result = await bootstrapper.BootstrapAsync(
            ExecutionProviderKind.Cpu,
            allowDownloads: false,
            CancellationToken.None);

        Assert.True(result.Succeeded);
        Assert.Equal(ExecutionProviderKind.Cpu, result.SelectedProvider);
    }

    [Theory]
    [InlineData(ExecutionProviderKind.DirectMl)]
    [InlineData(ExecutionProviderKind.Qnn)]
    public async Task Catalog_provider_fails_closed(ExecutionProviderKind provider)
    {
        var bootstrapper = new StockCudaWindowsExecutionProviderBootstrapper();

        ExecutionProviderBootstrapResult result = await bootstrapper.BootstrapAsync(
            provider,
            allowDownloads: false,
            CancellationToken.None);

        Assert.False(result.Succeeded);
        Assert.Equal("windows-ml-unavailable-in-stock-host", result.FailureReason);
    }
}
