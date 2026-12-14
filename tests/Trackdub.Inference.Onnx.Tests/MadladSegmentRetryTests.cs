using Trackdub.Contracts.Pipeline;
using Trackdub.Domain;
using Trackdub.Inference.Onnx.Madlad;
using Trackdub.Inference.Onnx.Translation;

namespace Trackdub.Inference.Onnx.Tests;

public sealed class MadladSegmentRetryTests
{
    [Fact]
    public async Task Accelerator_overflow_retries_once_and_returns_cpu_text()
    {
        var overflow = new NonFiniteDecoderOutputException(2);
        int calls = 0;

        MadladRetryOutcome outcome = await MadladSegmentRetry.RunAsync(
            ExecutionProviderKind.TensorRTRtx, () => Task.FromException<string>(overflow), failure =>
            {
                Assert.Same(overflow, failure);
                calls++;
                return Task.FromResult("bonjour");
            });

        Assert.Equal("bonjour", outcome.Text);
        Assert.Null(outcome.Detail);
        Assert.Equal(1, calls);
    }

    [Fact]
    public async Task Cpu_overflow_does_not_retry_even_when_the_plan_allows_it()
    {
        MadladRetryOutcome outcome = await MadladSegmentRetry.RunAsync(
            ExecutionProviderKind.Cpu, OverflowAsync,
            _ => throw new InvalidOperationException("CPU should not be retried"));

        AssertRetainedSource(outcome.Text, outcome.Detail);
    }

    [Fact]
    public async Task Required_accelerator_overflow_does_not_retry()
    {
        MadladRetryOutcome outcome = await MadladSegmentRetry.RunAsync(ExecutionProviderKind.TensorRTRtx, OverflowAsync, null);

        AssertRetainedSource(outcome.Text, outcome.Detail);
    }

    [Fact]
    public async Task Overflow_on_both_attempts_returns_empty()
    {
        MadladSegmentExecution result = await MadladSegmentRetry.RunWithCpuRetryAsync(
            ExecutionProviderKind.TensorRTRtx,
            OverflowAsync,
            new("TensorRTRtx", "TensorRTRtx", "gpu-id", "madlad400", "trt-fp16", null),
            _ => MadladSegmentRetry.CaptureCpuAttemptAsync(
                new("TensorRTRtx", "Cpu", "cpu-id", "madlad400", "quantized", "CPU lease detail."),
                OverflowAsync));

        var execution = new MadladExecutionSummary();
        execution.Record(result);

        AssertRetainedSource(result.Text, execution.Summary!.BootstrapDetail);
        Assert.Contains("retry also overflowed", execution.Summary!.BootstrapDetail);
    }

    [Fact]
    public async Task Other_cpu_retry_failures_are_not_hidden()
    {
        var failure = new InvalidOperationException("CPU model is missing");

        Assert.Same(failure, await Assert.ThrowsAsync<InvalidOperationException>(() =>
            MadladSegmentRetry.RunAsync(ExecutionProviderKind.TensorRTRtx, OverflowAsync,
                _ => Task.FromException<string>(failure))));
    }

    [Fact]
    public async Task Successful_first_decode_never_retries()
    {
        MadladRetryOutcome outcome = await MadladSegmentRetry.RunAsync(
            ExecutionProviderKind.TensorRTRtx, () => Task.FromResult("bonjour"),
            _ => throw new InvalidOperationException("Successful decode should not be retried"));

        Assert.Equal("bonjour", outcome.Text);
        Assert.Null(outcome.Detail);
    }

    [Fact]
    public async Task Cpu_overflow_records_retained_source_reason()
    {
        MadladRetryOutcome outcome = await MadladSegmentRetry.RunAsync(ExecutionProviderKind.Cpu, OverflowAsync, null);

        Assert.Empty(outcome.Text);
        Assert.Equal("MADLAD decoder overflowed on CPU; the source text was retained.", outcome.Detail);
    }

    [Fact]
    public async Task Required_accelerator_overflow_records_retained_source_reason()
    {
        MadladRetryOutcome outcome = await MadladSegmentRetry.RunAsync(ExecutionProviderKind.TensorRTRtx, OverflowAsync, null);

        Assert.Empty(outcome.Text);
        Assert.NotNull(outcome.Detail);
        Assert.Contains(nameof(ExecutionProviderKind.TensorRTRtx), outcome.Detail);
        Assert.Contains("CPU fallback is disabled", outcome.Detail);
        Assert.Contains("source text was retained", outcome.Detail);
    }

    [Theory]
    [InlineData("")]
    [InlineData("   ")]
    public async Task Empty_decoder_output_records_retained_source_reason(string text)
    {
        MadladRetryOutcome outcome = await MadladSegmentRetry.RunAsync(
            ExecutionProviderKind.TensorRTRtx, () => Task.FromResult(text), null);

        AssertRetainedSource(outcome.Text, outcome.Detail);
        Assert.Equal("MADLAD decoder returned no text; the source text was retained.", outcome.Detail);
    }

    [Fact]
    public async Task Empty_cpu_retry_records_retained_source_reason()
    {
        MadladRetryOutcome outcome = await MadladSegmentRetry.RunAsync(
            ExecutionProviderKind.TensorRTRtx, OverflowAsync, _ => Task.FromResult(" "));

        AssertRetainedSource(outcome.Text, outcome.Detail);
        Assert.Equal("MADLAD decoder returned no text; the source text was retained.", outcome.Detail);
    }

    [Fact]
    public async Task Empty_decoder_output_reason_reaches_the_final_stage_summary()
    {
        MadladSegmentExecution result = await MadladSegmentRetry.RunWithCpuRetryAsync(
            ExecutionProviderKind.TensorRTRtx,
            () => Task.FromResult(" "),
            new("TensorRTRtx", "TensorRTRtx", "gpu-id", "madlad400", "trt-fp16", null),
            null);
        var execution = new MadladExecutionSummary();

        execution.Record(result);

        AssertRetainedSource(result.Text, execution.Summary!.BootstrapDetail);
        Assert.Contains("decoder returned no text", execution.Summary.BootstrapDetail);
    }

    [Fact]
    public async Task Overlong_accelerator_segment_retries_on_cpu_and_reaches_the_final_summary()
    {
        var tooLong = new MadladSegmentTooLongException(600, 24, 512);
        int retryCount = 0;
        MadladSegmentExecution result = await MadladSegmentRetry.RunWithCpuRetryAsync(
            ExecutionProviderKind.TensorRTRtx,
            () => Task.FromException<string>(tooLong),
            new("TensorRTRtx", "TensorRTRtx", "gpu-id", "madlad400", "trt-fp16", null),
            async failure =>
            {
                Assert.Same(tooLong, failure);
                retryCount++;
                return await MadladSegmentRetry.CaptureCpuAttemptAsync(
                    new("TensorRTRtx", "Cpu", "cpu-id", "madlad400", "quantized", "CPU lease detail."),
                    () => Task.FromResult("bonjour"),
                    "MADLAD segment exceeded the TensorRT RTX 512-token profile; translated on CPU.",
                    "MADLAD segment exceeded the TensorRT RTX 512-token profile; CPU fallback did not produce text, so the source text was retained.");
            });

        var execution = new MadladExecutionSummary();
        execution.Record(result);

        Assert.Equal("bonjour", result.Text);
        Assert.Equal(1, retryCount);
        Assert.Equal("Cpu", execution.Summary!.SelectedProvider);
        Assert.Contains("translated on CPU", execution.Summary.BootstrapDetail);
        Assert.DoesNotContain("source text was retained", execution.Summary.BootstrapDetail);
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public async Task Overlong_cpu_fallback_failure_records_only_the_retained_source_reason(bool overflow)
    {
        Func<Task<string>> decodeCpu = overflow
            ? OverflowAsync
            : () => Task.FromResult(" ");
        const string successDetail = "MADLAD segment exceeded the TensorRT RTX 512-token profile; translated on CPU.";
        const string failureDetail = "MADLAD segment exceeded the TensorRT RTX 512-token profile; CPU fallback did not produce text, so the source text was retained.";

        MadladSegmentExecution result = await MadladSegmentRetry.RunWithCpuRetryAsync(
            ExecutionProviderKind.TensorRTRtx,
            () => Task.FromException<string>(new MadladSegmentTooLongException(600, 24, 512)),
            new("TensorRTRtx", "TensorRTRtx", "gpu-id", "madlad400", "trt-fp16", null),
            _ => MadladSegmentRetry.CaptureCpuAttemptAsync(
                new("TensorRTRtx", "Cpu", "cpu-id", "madlad400", "quantized", "CPU lease detail."),
                decodeCpu,
                successDetail,
                failureDetail));

        var execution = new MadladExecutionSummary();
        execution.Record(result);

        AssertRetainedSource(result.Text, execution.Summary!.BootstrapDetail);
        Assert.Contains(failureDetail, execution.Summary!.BootstrapDetail);
        Assert.DoesNotContain("translated on CPU", execution.Summary.BootstrapDetail);
    }

    private static void AssertRetainedSource(string text, string? detail)
    {
        Assert.Empty(text);
        Assert.Contains("source text was retained", Assert.IsType<string>(detail));
    }

    private static Task<string> OverflowAsync() => Task.FromException<string>(new NonFiniteDecoderOutputException(2));
}
