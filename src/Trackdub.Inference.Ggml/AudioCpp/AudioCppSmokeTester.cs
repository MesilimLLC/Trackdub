using Trackdub.Domain;
using Trackdub.Inference.Ggml.SamAudio;
using Trackdub.Inference.SamAudio;
using Trackdub.Inference.Runtime.Planning;

namespace Trackdub.Inference.Ggml.AudioCpp;

/// <summary>
/// Smoke-tests Vulkan by separating a short clip on audio.cpp, and passes every other provider to the ONNX Runtime
/// tester, which has no session to open for a GGUF model.
/// </summary>
public sealed class AudioCppSmokeTester : IExecutionProviderSmokeTester
{
    private const int ProbeSteps = 1;

    private readonly IExecutionProviderSmokeTester inner;
    private readonly ISamAudioCppRuntime runtime;

    internal AudioCppSmokeTester(IExecutionProviderSmokeTester inner, ISamAudioCppRuntime runtime)
    {
        this.inner = inner ?? throw new ArgumentNullException(nameof(inner));
        this.runtime = runtime ?? throw new ArgumentNullException(nameof(runtime));
    }

    public Task<ExecutionProviderSmokeTestResult> SmokeTestAsync(
        ExecutionProviderSmokeTestRequest request,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(request);
        return request.ExecutionProvider is ExecutionProviderKind.Vulkan
            ? Task.Run(() => SmokeTestVulkanAsync(request, cancellationToken), cancellationToken)
            : inner.SmokeTestAsync(request, cancellationToken);
    }

    private async Task<ExecutionProviderSmokeTestResult> SmokeTestVulkanAsync(
        ExecutionProviderSmokeTestRequest request, CancellationToken cancellationToken)
    {
        try
        {
            using ISamAudioCppSession session = await runtime
                .OpenAsync(request.EntryPath, request.DeviceIndex, request.StrictAdmission, cancellationToken)
                .ConfigureAwait(false);
            cancellationToken.ThrowIfCancellationRequested();
            float[] clip = ProbeClip();
            SamAudioCppStems stems = session.Separate(
                clip, new SamAudioCppSettings(SamAudioVulkanSeparator.Prompt, SamAudioConstants.Seed, ProbeSteps));
            cancellationToken.ThrowIfCancellationRequested();
            SamAudioVulkanSeparator.Usable(stems.Target, clip.Length);
            SamAudioVulkanSeparator.Usable(stems.Residual, clip.Length);
            return new ExecutionProviderSmokeTestResult(
                true, $"audio.cpp {session.LibraryVersion} separated a probe clip on {session.DeviceDescription}.");
        }
        catch (Exception ex) when (ex is InvalidOperationException or IOException or DllNotFoundException
            or BadImageFormatException or EntryPointNotFoundException or NotSupportedException)
        {
            return new ExecutionProviderSmokeTestResult(false, $"SAM-Audio on Vulkan failed: {ex.Message}");
        }
    }

    /// <summary>One second of a quiet 220 Hz tone.</summary>
    private static float[] ProbeClip() =>
        [.. Enumerable.Range(0, SamAudioConstants.SampleRate)
            .Select(static i => 0.1f * MathF.Sin(2f * MathF.PI * 220f * i / SamAudioConstants.SampleRate))];
}
