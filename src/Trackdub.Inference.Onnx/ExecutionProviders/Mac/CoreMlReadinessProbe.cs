using System.Runtime.Versioning;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;

namespace Trackdub.Inference.Onnx.ExecutionProviders.Mac;

public enum CoreMlReadinessBlocker
{
    None,
    UnsupportedPlatform,
    OrtProviderUnavailable,
    AppendFailed,
    SmokeSessionFailed,
}

public sealed record CoreMlReadinessReport(
    bool IsSupportedPlatform,
    bool IsOrtProviderListed,
    bool CanAppendSessionOptions,
    bool SmokeTestPassed,
    CoreMlReadinessBlocker Blocker,
    string Detail)
{
    public bool IsReady => Blocker == CoreMlReadinessBlocker.None;

    public static CoreMlReadinessReport UnsupportedPlatform(string detail) =>
        new(false, false, false, false, CoreMlReadinessBlocker.UnsupportedPlatform, detail);
}

public interface ICoreMlReadinessProbe
{
    Task<CoreMlReadinessReport> ProbeAsync(CancellationToken cancellationToken = default);
}

/// <summary>
/// Process-wide cached Core ML readiness probe. A macOS version check alone cannot prove that the
/// loaded ONNX Runtime exposes Core ML or can place a graph on it.
/// </summary>
[SupportedOSPlatform("macos10.15")]
public sealed class CoreMlReadinessProbe : ICoreMlReadinessProbe
{
    private static readonly Lazy<CoreMlReadinessReport> CachedReport = new(
        ProbeRuntime,
        LazyThreadSafetyMode.ExecutionAndPublication);

    public Task<CoreMlReadinessReport> ProbeAsync(CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();
        if (!OperatingSystem.IsMacOS())
        {
            return Task.FromResult(CoreMlReadinessReport.UnsupportedPlatform(
                "CoreML is macOS-only."));
        }

        return Task.FromResult(CachedReport.Value);
    }

    private static CoreMlReadinessReport ProbeRuntime()
    {
        IReadOnlyList<string> providers;
        try
        {
            providers = OrtEnv.Instance().GetAvailableProviders();
        }
        catch (Exception ex)
        {
            return new CoreMlReadinessReport(
                IsSupportedPlatform: true,
                IsOrtProviderListed: false,
                CanAppendSessionOptions: false,
                SmokeTestPassed: false,
                CoreMlReadinessBlocker.OrtProviderUnavailable,
                $"Could not query the loaded ONNX Runtime providers: {ex.Message}");
        }

        if (!providers.Contains(CoreMlExecutionProviderOptions.ExecutionProviderName, StringComparer.OrdinalIgnoreCase))
        {
            return new CoreMlReadinessReport(
                IsSupportedPlatform: true,
                IsOrtProviderListed: false,
                CanAppendSessionOptions: false,
                SmokeTestPassed: false,
                CoreMlReadinessBlocker.OrtProviderUnavailable,
                $"The loaded ONNX Runtime does not expose {CoreMlExecutionProviderOptions.ExecutionProviderName}; providers: {string.Join(", ", providers)}.");
        }

        var options = new SessionOptions();
        try
        {
            options.AppendExecutionProvider_CoreML(CoreMlExecutionProviderOptions.ResolveFlags());
        }
        catch (Exception ex)
        {
            options.Dispose();
            return new CoreMlReadinessReport(
                IsSupportedPlatform: true,
                IsOrtProviderListed: true,
                CanAppendSessionOptions: false,
                SmokeTestPassed: false,
                CoreMlReadinessBlocker.AppendFailed,
                $"Appending CoreMLExecutionProvider failed: {ex.Message}");
        }

        try
        {
            using (options)
            {
                // With only Core ML appended, disabling CPU fallback proves the smoke graph is
                // not silently executed by the default CPU EP after a successful append.
                options.AddSessionConfigEntry("session.disable_cpu_ep_fallback", "1");
                using var session = new InferenceSession(BuildMatMulOnnxModel(), options);
                using var outputs = session.Run(
                    [NamedOnnxValue.CreateFromTensor(
                        "x",
                        new DenseTensor<float>(new float[] { 2, 3 }, [1, 2]))]);
                float[] result = outputs.Single().AsTensor<float>().ToArray();
                if (!result.AsSpan().SequenceEqual(new float[] { 2, 3 }))
                {
                    return new CoreMlReadinessReport(
                        IsSupportedPlatform: true,
                        IsOrtProviderListed: true,
                        CanAppendSessionOptions: true,
                        SmokeTestPassed: false,
                        CoreMlReadinessBlocker.SmokeSessionFailed,
                        "Core ML smoke session ran but returned an unexpected MatMul result.");
                }
            }

            return new CoreMlReadinessReport(
                IsSupportedPlatform: true,
                IsOrtProviderListed: true,
                CanAppendSessionOptions: true,
                SmokeTestPassed: true,
                CoreMlReadinessBlocker.None,
                "CoreMLExecutionProvider is exposed and executed a MatMul with CPU fallback disabled.");
        }
        catch (Exception ex)
        {
            return new CoreMlReadinessReport(
                IsSupportedPlatform: true,
                IsOrtProviderListed: true,
                CanAppendSessionOptions: true,
                SmokeTestPassed: false,
                CoreMlReadinessBlocker.SmokeSessionFailed,
                $"Core ML smoke session failed: {ex.Message}");
        }
    }

    // Opset 13: float32 x[1,2] times a constant 2x2 identity matrix.
    internal static byte[] BuildMatMulOnnxModel() => Convert.FromBase64String(
        "CA06YAoRCgF4CgF3EgF5IgZNYXRNdWwSBHRlc3QqGwgCCAIQASIQAACAPwAAAAAAAAAAAACAP0IBd1oTCgF4Eg4KDAgBEggKAggBCgIIAmITCgF5Eg4KDAgBEggKAggBCgIIAkIECgAQDQ==");
}
