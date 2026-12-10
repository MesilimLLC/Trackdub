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
}
