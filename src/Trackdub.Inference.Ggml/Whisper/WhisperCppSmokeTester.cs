using Trackdub.Domain;
using Trackdub.Inference.Runtime.Planning;

namespace Trackdub.Inference.Ggml.Whisper;

/// <summary>
/// Smoke-tests the whisper.cpp lane by loading the planned ggml-whisper model and transcribing a short clip on the planned
/// Vulkan device. Other providers and engine families pass through unchanged.
/// </summary>
public sealed class WhisperCppSmokeTester : IExecutionProviderSmokeTester
{
    private const int ProbeSampleRate = 16000;

    private readonly IExecutionProviderSmokeTester inner;
    private readonly IWhisperCppRuntime runtime;

    public WhisperCppSmokeTester(IExecutionProviderSmokeTester inner, IWhisperCppRuntime runtime)
    {
        this.inner = inner ?? throw new ArgumentNullException(nameof(inner));
        this.runtime = runtime ?? throw new ArgumentNullException(nameof(runtime));
    }

    public Task<ExecutionProviderSmokeTestResult> SmokeTestAsync(
        ExecutionProviderSmokeTestRequest request,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(request);
        return request.ExecutionProvider is ExecutionProviderKind.Vulkan &&
            string.Equals(request.EngineFamily, WhisperCppAudioTranscriptionEngine.EngineFamilyName, StringComparison.OrdinalIgnoreCase)
            ? Task.Run(() => SmokeTestVulkanAsync(request, cancellationToken), cancellationToken)
            : inner.SmokeTestAsync(request, cancellationToken);
    }

    private async Task<ExecutionProviderSmokeTestResult> SmokeTestVulkanAsync(
        ExecutionProviderSmokeTestRequest request,
        CancellationToken cancellationToken)
    {
        try
        {
            using IWhisperCppSession session = await runtime
                .OpenAsync(request.EntryPath, request.DeviceIndex, request.StrictAdmission, cancellationToken)
                .ConfigureAwait(false);
            cancellationToken.ThrowIfCancellationRequested();
            _ = session.Transcribe(ProbeClip(), new WhisperCppOptions(Threads: 1), cancellationToken);
            cancellationToken.ThrowIfCancellationRequested();
            return new ExecutionProviderSmokeTestResult(
                true,
                $"whisper.cpp {session.LibraryVersion} loaded the model and transcribed a probe clip on {session.DeviceDescription}. " +
                "This proves selected-device execution, not per-operator GPU placement.");
        }
        catch (Exception ex) when (ex is InvalidOperationException or IOException or DllNotFoundException
            or BadImageFormatException or EntryPointNotFoundException or NotSupportedException)
        {
            return new ExecutionProviderSmokeTestResult(false, $"whisper.cpp on Vulkan failed: {ex.Message}");
        }
    }

    /// <summary>One second of a quiet 220 Hz tone.</summary>
    private static float[] ProbeClip() =>
        [.. Enumerable.Range(0, ProbeSampleRate)
            .Select(static i => 0.1f * MathF.Sin(2f * MathF.PI * 220f * i / ProbeSampleRate))];
}
