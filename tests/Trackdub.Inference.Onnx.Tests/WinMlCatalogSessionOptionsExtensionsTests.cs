using Microsoft.ML.OnnxRuntime;
using Trackdub.Inference.Onnx.WinMlCatalog;

namespace Trackdub.Inference.Onnx.Tests;

public sealed class WinMlCatalogSessionOptionsExtensionsTests
{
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
