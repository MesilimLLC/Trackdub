using Trackdub.Contracts.Pipeline;
using Trackdub.Domain;
using Trackdub.Inference.Onnx.Translation;

namespace Trackdub.Inference.Onnx.Madlad;

/// <summary>Decoded text plus, when the source text was retained, the reason the stage summary should carry.</summary>
internal sealed record MadladRetryOutcome(string Text, string? Detail);

internal static class MadladSegmentRetry
{
    private const string EmptyOutputDetail = "MADLAD decoder returned no text; the source text was retained.";

    internal static async Task<MadladRetryOutcome> RunAsync(
        ExecutionProviderKind selectedProvider,
        Func<Task<string>> decode,
        Func<NonFiniteDecoderOutputException, Task<string>>? retryOnCpu)
    {
        try
        {
            return CreateOutcome(await decode().ConfigureAwait(false));
        }
        catch (NonFiniteDecoderOutputException failure)
        {
            // Empty output lets the translation pipeline retain the source text; the detail says why.
            if (selectedProvider == ExecutionProviderKind.Cpu)
            {
                return new MadladRetryOutcome(string.Empty,
                    "MADLAD decoder overflowed on CPU; the source text was retained.");
            }

            if (retryOnCpu is null)
            {
                return new MadladRetryOutcome(string.Empty,
                    $"MADLAD decoder overflowed on {selectedProvider} and CPU fallback is disabled because that provider is required; the source text was retained.");
            }

            try
            {
                return CreateOutcome(await retryOnCpu(failure).ConfigureAwait(false));
            }
            catch (NonFiniteDecoderOutputException)
            {
                return new MadladRetryOutcome(string.Empty,
                    "MADLAD decoder overflowed on the accelerator and on the CPU retry; the source text was retained.");
            }
        }
    }

    internal static async Task<MadladSegmentExecution> RunWithCpuRetryAsync(
        ExecutionProviderKind selectedProvider,
        Func<Task<string>> decode,
        StageRuntimeExecutionSummary summary,
        Func<Exception, Task<MadladSegmentExecution>>? retryOnCpu)
    {
        MadladSegmentExecution? cpuAttempt = null;
        MadladRetryOutcome outcome = await RunAsync(
            selectedProvider,
            DecodeWithCpuLengthFallbackAsync,
            retryOnCpu is null ? null : RetryOverflowOnCpuAsync).ConfigureAwait(false);

        if (cpuAttempt is not null)
        {
            return cpuAttempt;
        }

        if (outcome.Detail is not null)
        {
            summary = summary with { BootstrapDetail = $"{outcome.Detail} {summary.BootstrapDetail}".Trim() };
        }

        return new MadladSegmentExecution(outcome.Text, summary);

        async Task<string> DecodeWithCpuLengthFallbackAsync()
        {
            try
            {
                return await decode().ConfigureAwait(false);
            }
            catch (MadladSegmentTooLongException tooLong) when (retryOnCpu is not null)
            {
                cpuAttempt = await retryOnCpu(tooLong).ConfigureAwait(false);
                return cpuAttempt.Text;
            }
        }

        async Task<string> RetryOverflowOnCpuAsync(NonFiniteDecoderOutputException failure)
        {
            cpuAttempt = await retryOnCpu!(failure).ConfigureAwait(false);
            return cpuAttempt.Text;
        }
    }

    internal static async Task<MadladSegmentExecution> CaptureCpuAttemptAsync(
        StageRuntimeExecutionSummary summary,
        Func<Task<string>> decode,
        string? successDetail = null,
        string? failureDetail = null)
    {
        string attemptDetail = successDetail ??
            $"MADLAD retried decoder overflow on {summary.SelectedProvider} ({summary.ModelVariant ?? "variant unknown"}).";
        string successfulDetail = AppendBootstrapDetail(attemptDetail, summary.BootstrapDetail);
        try
        {
            string text = await decode().ConfigureAwait(false);
            if (string.IsNullOrWhiteSpace(text))
            {
                string detail = failureDetail ?? $"{attemptDetail} CPU retry returned no text, so the source text was retained.";
                return new MadladSegmentExecution(string.Empty,
                    summary with { BootstrapDetail = AppendBootstrapDetail(detail, summary.BootstrapDetail) });
            }

            return new MadladSegmentExecution(text, summary with { BootstrapDetail = successfulDetail });
        }
        catch (NonFiniteDecoderOutputException)
        {
            return new MadladSegmentExecution(string.Empty,
                summary with
                {
                    BootstrapDetail = AppendBootstrapDetail(
                        failureDetail ?? $"{attemptDetail} The retry also overflowed, so the source text was retained.",
                        summary.BootstrapDetail)
                });
        }
    }

    private static MadladRetryOutcome CreateOutcome(string text) =>
        string.IsNullOrWhiteSpace(text)
            ? new MadladRetryOutcome(string.Empty, EmptyOutputDetail)
            : new MadladRetryOutcome(text, null);

    private static string AppendBootstrapDetail(string detail, string? bootstrapDetail) =>
        $"{detail} {bootstrapDetail}".TrimEnd();
}
