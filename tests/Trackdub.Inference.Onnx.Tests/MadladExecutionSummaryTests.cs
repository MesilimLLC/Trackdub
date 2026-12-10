using Trackdub.Contracts.Pipeline;
using Trackdub.Inference.Onnx.Madlad;
using Trackdub.Inference.Onnx.Translation;

namespace Trackdub.Inference.Onnx.Tests;

public sealed class MadladExecutionSummaryTests
{
    private static readonly MadladSegmentExecution Gpu = new(
        "gpu text", new("TensorRTRtx", "Cuda", "gpu-id", "madlad400", "trt-fp16", "TensorRT RTX fell back to CUDA."));

    private static readonly StageRuntimeExecutionSummary Cpu = new(
        "TensorRTRtx", "Cpu", "cpu-id", "madlad400", "quantized", "CPU lease detail.");

    private static Task<MadladSegmentExecution> SuccessfulCpuRetryAsync() =>
        MadladSegmentRetry.CaptureCpuAttemptAsync(Cpu, () => Task.FromResult("cpu text"));

    [Fact]
    public async Task All_retried_segments_use_cpu_provider_and_model_metadata()
    {
        var execution = new MadladExecutionSummary();

        execution.Record(await SuccessfulCpuRetryAsync());
        execution.Record(await SuccessfulCpuRetryAsync());

        Assert.Equal(Cpu with
        {
            BootstrapDetail = "MADLAD retried decoder overflow on Cpu (quantized). CPU lease detail."
        }, execution.Summary);
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public async Task Mixed_providers_preserve_fallback_details_in_either_order(bool cpuFirst)
    {
        var execution = new MadladExecutionSummary();

        MadladSegmentExecution retry = await SuccessfulCpuRetryAsync();
        execution.Record(cpuFirst ? retry : Gpu);
        execution.Record(cpuFirst ? Gpu : retry);
        execution.Record(Gpu);

        StageRuntimeExecutionSummary summary = Assert.IsType<StageRuntimeExecutionSummary>(execution.Summary);
        Assert.Equal("TensorRTRtx", summary.RequestedProvider);
        Assert.Equal("mixed", summary.SelectedProvider);
        Assert.Equal("madlad400", summary.ModelAlias);
        Assert.Null(summary.ModelId);
        Assert.Null(summary.ModelVariant);
        Assert.Contains("decoder overflow on Cpu (quantized)", summary.BootstrapDetail);
        Assert.Contains("TensorRT RTX fell back to CUDA.", summary.BootstrapDetail);
    }

    [Fact]
    public async Task Failed_cpu_retry_keeps_cpu_metadata_when_source_text_is_retained()
    {
        var execution = new MadladExecutionSummary();
        MadladSegmentExecution result = await MadladSegmentRetry.CaptureCpuAttemptAsync(
            Cpu, () => Task.FromException<string>(new NonFiniteDecoderOutputException(2)));

        execution.Record(result);

        Assert.Empty(result.Text);
        StageRuntimeExecutionSummary summary = Assert.IsType<StageRuntimeExecutionSummary>(execution.Summary);
        Assert.Equal("Cpu", summary.SelectedProvider);
        Assert.Equal("quantized", summary.ModelVariant);
        Assert.Contains("retry also overflowed", summary.BootstrapDetail);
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
