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

        Assert.Empty(outcome.Text);
        Assert.NotNull(outcome.Detail);
        Assert.Contains("source text was retained", outcome.Detail);
    }

    [Fact]
    public async Task Required_accelerator_overflow_does_not_retry()
    {
        MadladRetryOutcome outcome = await MadladSegmentRetry.RunAsync(ExecutionProviderKind.TensorRTRtx, OverflowAsync, null);

        Assert.Empty(outcome.Text);
        Assert.NotNull(outcome.Detail);
        Assert.Contains("source text was retained", outcome.Detail);
    }

    [Fact]
    public async Task Overflow_on_both_attempts_returns_empty()
    {
        int calls = 0;

        MadladRetryOutcome outcome = await MadladSegmentRetry.RunAsync(ExecutionProviderKind.TensorRTRtx, OverflowAsync, _ =>
        {
            calls++;
            return OverflowAsync();
        });

        Assert.Empty(outcome.Text);
        Assert.NotNull(outcome.Detail);
        Assert.Contains("source text was retained", outcome.Detail);
        Assert.Equal(1, calls);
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

    [Fact]
    public async Task Double_overflow_records_retained_source_reason()
    {
        MadladRetryOutcome outcome = await MadladSegmentRetry.RunAsync(
            ExecutionProviderKind.TensorRTRtx, OverflowAsync, _ => OverflowAsync());

        Assert.Empty(outcome.Text);
        Assert.Equal(
            "MADLAD decoder overflowed on the accelerator and on the CPU retry; the source text was retained.",
            outcome.Detail);
    }

    private static Task<string> OverflowAsync() => Task.FromException<string>(new NonFiniteDecoderOutputException(2));
}
