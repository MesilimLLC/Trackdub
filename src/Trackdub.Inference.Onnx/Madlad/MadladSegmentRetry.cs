using Trackdub.Contracts.Pipeline;
using Trackdub.Domain;
using Trackdub.Inference.Onnx.Translation;

namespace Trackdub.Inference.Onnx.Madlad;

internal static class MadladSegmentRetry
{
    internal static async Task<string> RunAsync(
        ExecutionProviderKind selectedProvider,
        Func<Task<string>> decode,
        Func<NonFiniteDecoderOutputException, Task<string>>? retryOnCpu)
    {
        try
        {
            return await decode().ConfigureAwait(false);
        }
        catch (NonFiniteDecoderOutputException failure)
        {
            if (selectedProvider == ExecutionProviderKind.Cpu || retryOnCpu is null)
            {
                return string.Empty;
            }

            try
            {
                return await retryOnCpu(failure).ConfigureAwait(false);
            }
            catch (NonFiniteDecoderOutputException)
            {
                // Empty output lets the translation pipeline retain the source text.
                return string.Empty;
            }
        }
    }

    internal static async Task<MadladSegmentExecution> CaptureCpuAttemptAsync(
        StageRuntimeExecutionSummary summary,
        Func<Task<string>> decode)
    {
        string detail = $"MADLAD retried decoder overflow on {summary.SelectedProvider} ({summary.ModelVariant ?? "variant unknown"}).";
        detail = $"{detail} {summary.BootstrapDetail}".TrimEnd();
        try
        {
            string text = await decode().ConfigureAwait(false);
            return new MadladSegmentExecution(text, summary with { BootstrapDetail = detail });
        }
        catch (NonFiniteDecoderOutputException)
        {
            return new MadladSegmentExecution(string.Empty,
                summary with { BootstrapDetail = detail + " The retry also overflowed, so the source text was retained." });
        }
    }
}
