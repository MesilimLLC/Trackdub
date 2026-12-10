using Trackdub.Contracts.Pipeline;
using Trackdub.Inference.Onnx.Madlad;

namespace Trackdub.Inference.Onnx.Tests;

public sealed class MadladExecutionSummaryTests
{
    private static readonly MadladSegmentExecution Gpu = new(
        "gpu text", new("TensorRTRtx", "TensorRTRtx", "gpu-id", "madlad400", "trt-fp16"), false);

    private static readonly MadladSegmentExecution CpuRetry = new(
        "cpu text", new("TensorRTRtx", "Cpu", "cpu-id", "madlad400", "quantized", "CPU lease detail."), true);

    [Fact]
    public void All_retried_segments_use_cpu_provider_and_model_metadata()
    {
        var execution = new MadladExecutionSummary();

        execution.Record(CpuRetry);
        execution.Record(CpuRetry);

        StageRuntimeExecutionSummary summary = Assert.IsType<StageRuntimeExecutionSummary>(execution.Summary);
        Assert.Equal("TensorRTRtx", summary.RequestedProvider);
        Assert.Equal("Cpu", summary.SelectedProvider);
        Assert.Equal("cpu-id", summary.ModelId);
        Assert.Equal("madlad400", summary.ModelAlias);
        Assert.Equal("quantized", summary.ModelVariant);
        Assert.Equal("MADLAD retried decoder overflow on Cpu (quantized). CPU lease detail.", summary.BootstrapDetail);
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void Mixed_providers_are_not_overwritten_by_later_gpu_segments(bool cpuFirst)
    {
        var execution = new MadladExecutionSummary();

        execution.Record(cpuFirst ? CpuRetry : Gpu);
        execution.Record(cpuFirst ? Gpu : CpuRetry);
        execution.Record(Gpu);

        StageRuntimeExecutionSummary summary = Assert.IsType<StageRuntimeExecutionSummary>(execution.Summary);
        Assert.Equal("TensorRTRtx", summary.RequestedProvider);
        Assert.Equal("mixed", summary.SelectedProvider);
        Assert.Equal("madlad400", summary.ModelAlias);
        Assert.Null(summary.ModelId);
        Assert.Null(summary.ModelVariant);
        Assert.Contains("decoder overflow on Cpu (quantized)", summary.BootstrapDetail);
    }

    [Fact]
    public void Gpu_only_execution_preserves_the_original_summary()
    {
        var execution = new MadladExecutionSummary();

        execution.Record(Gpu);
        execution.Record(Gpu);

        Assert.Equal(Gpu.Summary, execution.Summary);
    }
}
