using Trackdub.Contracts.Pipeline;
using Trackdub.Domain;
using Trackdub.Inference.Onnx.Translation;

namespace Trackdub.Inference.Onnx.Madlad;

/// <summary>Decoded text plus, when the source text was retained, the reason the stage summary should carry.</summary>
internal sealed record MadladRetryOutcome(string Text, string? Detail);

internal static class MadladSegmentRetry
{
    internal static async Task<MadladRetryOutcome> RunAsync(
        ExecutionProviderKind selectedProvider,
        Func<Task<string>> decode,
        Func<NonFiniteDecoderOutputException, Task<string>>? retryOnCpu)
    {
        try
        {
            return new MadladRetryOutcome(await decode().ConfigureAwait(false), null);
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
                return new MadladRetryOutcome(await retryOnCpu(failure).ConfigureAwait(false), null);
            }
            catch (NonFiniteDecoderOutputException)
            {
                return new MadladRetryOutcome(string.Empty,
                    "MADLAD decoder overflowed on the accelerator and on the CPU retry; the source text was retained.");
            }
        }
    }

    internal static async Task<MadladSegmentExecution> CaptureCpuAttemptAsync(
        StageRuntimeExecutionSummary summary,
        Func<Task<string>> decode,
        string? reason = null)
    {
        string detail = reason ?? $"MADLAD retried decoder overflow on {summary.SelectedProvider} ({summary.ModelVariant ?? "variant unknown"}).";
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
