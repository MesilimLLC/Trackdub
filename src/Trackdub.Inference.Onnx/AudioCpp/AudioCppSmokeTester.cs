using Trackdub.Domain;
using Trackdub.Inference.Onnx.SamAudio;
using Trackdub.Inference.Runtime.Planning;

namespace Trackdub.Inference.Onnx.AudioCpp;

/// <summary>
/// Smoke-tests Vulkan by separating a short clip on audio.cpp, and passes every other provider to the ONNX Runtime
/// tester, which has no session to open for a GGUF model.
/// </summary>
public sealed class AudioCppSmokeTester : IExecutionProviderSmokeTester
{
    private const int ProbeSteps = 1;

    private readonly IExecutionProviderSmokeTester inner;
    private readonly ISamAudioCppRuntime runtime;

    public AudioCppSmokeTester(IExecutionProviderSmokeTester inner, string managedLibraryDirectory)
        : this(inner, new SamAudioCppRuntime(AudioCppLibraryLocator.FromEnvironment(managedLibraryDirectory)))
    {
    }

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
            ? Task.Run(() => SmokeTest(request.EntryPath, cancellationToken), cancellationToken)
            : inner.SmokeTestAsync(request, cancellationToken);
    }

    private ExecutionProviderSmokeTestResult SmokeTest(string modelPath, CancellationToken cancellationToken)
    {
        try
        {
            using ISamAudioCppSession session = runtime.Open(modelPath);
            cancellationToken.ThrowIfCancellationRequested();
            float[] clip = ProbeClip();
            SamAudioCppStems stems = session.Separate(
                clip, new SamAudioCppSettings(SamAudioVulkanSeparator.Prompt, SamAudioSeparationRunner.Seed, ProbeSteps));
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
        [.. Enumerable.Range(0, SamAudioModelConstants.SampleRate)
            .Select(static i => 0.1f * MathF.Sin(2f * MathF.PI * 220f * i / SamAudioModelConstants.SampleRate))];
}
