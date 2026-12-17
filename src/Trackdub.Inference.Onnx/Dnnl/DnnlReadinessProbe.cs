using System.Collections.Concurrent;
using System.Runtime.InteropServices;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using Trackdub.Contracts.ApplicationContracts;

namespace Trackdub.Inference.Onnx.Dnnl;

public sealed class DnnlReadinessProbe : IDnnlReadinessProbe
{
    public Task<DnnlReadinessReport> ProbeAsync(
        bool allowProviderDownloads,
        CancellationToken cancellationToken = default)
    {
        _ = allowProviderDownloads;
        cancellationToken.ThrowIfCancellationRequested();

        if (!IsSupportedRid(out string ridDetail))
        {
            return Task.FromResult(new DnnlReadinessReport(
                DnnlProviderIds.NativeOrt,
                DnnlReadinessBlocker.UnsupportedRid,
                IsSupportedRid: false,
                IsOrtProviderListed: false,
                CanAppendSessionOptions: false,
                SmokeTestPassed: false,
                Detail: ridDetail));
        }

        bool providerListed = DnnlOrtProbe.IsProviderListed();
        if (!providerListed)
        {
            return Task.FromResult(new DnnlReadinessReport(
                DnnlProviderIds.NativeOrt,
                DnnlReadinessBlocker.OrtProviderUnavailable,
                IsSupportedRid: true,
                IsOrtProviderListed: false,
                CanAppendSessionOptions: false,
                SmokeTestPassed: false,
                Detail: "DnnlExecutionProvider is not listed by loaded ONNX Runtime. Use Trackdub.OnnxRuntime.Dnnl.Native assets for this runtime flavor."));
        }

        using var options = new SessionOptions();
        if (!DnnlSessionOptionsExtensions.TryAppendDnnlProvider(options, out string? appendFailure))
        {
            return Task.FromResult(new DnnlReadinessReport(
                DnnlProviderIds.NativeOrt,
                DnnlReadinessBlocker.AppendFailed,
                IsSupportedRid: true,
                IsOrtProviderListed: true,
                CanAppendSessionOptions: false,
                SmokeTestPassed: false,
                Detail: $"AppendExecutionProvider_Dnnl failed: {appendFailure ?? "unknown failure"}"));
        }

        DnnlSmokeResult smoke = RunSmokeSession(options);
        return Task.FromResult(new DnnlReadinessReport(
            DnnlProviderIds.NativeOrt,
            smoke.Blocker,
            IsSupportedRid: true,
            IsOrtProviderListed: true,
            CanAppendSessionOptions: true,
            SmokeTestPassed: smoke.Succeeded,
            Detail: smoke.Detail));
    }

    private static readonly Lazy<bool> nodePlacementVerified = new(ComputeNodePlacementVerified);

    /// <summary>
    /// True when the loaded oneDNN provider executed a MatMul with CPU fallback disabled. Cached for
    /// the process; used to confirm placement on legacy builds without input-device metadata.
    /// </summary>
    internal static bool IsNodePlacementVerified() => nodePlacementVerified.Value;

    /// <summary>
    /// Creates the requested target model with CPU EP fallback disabled. Success is target-specific
    /// evidence that oneDNN can host the graph; failure means the graph needs CPU fallback (or the
    /// provider is unavailable). Used only when ORT exposes no input-device metadata.
    /// </summary>
    private static readonly ConcurrentDictionary<string, bool> modelNodePlacementVerified = new(
        OperatingSystem.IsWindows() ? StringComparer.OrdinalIgnoreCase : StringComparer.Ordinal);

    internal static bool IsModelNodePlacementVerified(string modelPath)
    {
        // Key includes size and mtime so replacing the model file at the same path re-probes it.
        string fullPath = Path.GetFullPath(modelPath);
        var info = new FileInfo(fullPath);
        string key = info.Exists
            ? $"{fullPath}|{info.Length}|{info.LastWriteTimeUtc.Ticks}"
            : fullPath;
        return modelNodePlacementVerified.GetOrAdd(key, _ => ComputeModelNodePlacementVerified(fullPath));
    }

    private static bool ComputeModelNodePlacementVerified(string modelPath)
    {
        try
        {
            using var options = new SessionOptions();
            if (!DnnlSessionOptionsExtensions.TryAppendDnnlProvider(options, out _))
            {
                return false;
            }

            options.AddSessionConfigEntry("session.disable_cpu_ep_fallback", "1");
            using var session = new InferenceSession(modelPath, options);
            return true;
        }
        catch (Exception ex) when (ex is OnnxRuntimeException
            or InvalidOperationException
            or DllNotFoundException
            or EntryPointNotFoundException)
        {
            return false;
        }
    }

    private static bool ComputeNodePlacementVerified()
    {
        try
        {
            using var options = new SessionOptions();
            return DnnlSessionOptionsExtensions.TryAppendDnnlProvider(options, out _)
                && RunSmokeSession(options).Succeeded;
        }
        catch (Exception ex) when (ex is OnnxRuntimeException
            or DllNotFoundException
            or EntryPointNotFoundException
            or BadImageFormatException)
        {
            return false;
        }
    }

    private static DnnlSmokeResult RunSmokeSession(SessionOptions options)
    {
        try
        {
            // Legacy DNNL does not necessarily expose an OrtEpDevice. A successful
            // run with CPU fallback disabled is stronger than input-device metadata.
            options.AddSessionConfigEntry("session.disable_cpu_ep_fallback", "1");
            using var session = new InferenceSession(BuildMatMulOnnxModel(), options);
            using var outputs = session.Run(
                [NamedOnnxValue.CreateFromTensor("x", new DenseTensor<float>(new float[] { 2, 3 }, [1, 2]))]);
            float[] result = outputs.Single().AsTensor<float>().ToArray();
            return result.AsSpan().SequenceEqual(new float[] { 2, 3 })
                ? new(true, DnnlReadinessBlocker.None, "oneDNN executed MatMul and returned the expected result with CPU fallback disabled.")
                : new(false, DnnlReadinessBlocker.SmokeSessionFailed, "oneDNN MatMul returned an unexpected result.");
        }
        catch (Exception ex) when (ex is OnnxRuntimeException
            or InvalidOperationException
            or DllNotFoundException
            or EntryPointNotFoundException
            or BadImageFormatException
            or FileLoadException)
        {
            return new DnnlSmokeResult(
                false,
                DnnlReadinessBlocker.SmokeSessionFailed,
                $"DNNL smoke session failed: {ex.Message}");
        }
    }

    private static bool IsSupportedRid(out string detail)
    {
        if (RuntimeInformation.ProcessArchitecture != Architecture.X64)
        {
            detail = $"DNNL native runtime initially supports x64 only; current process architecture is {RuntimeInformation.ProcessArchitecture}.";
            return false;
        }

        if (OperatingSystem.IsWindows() || OperatingSystem.IsLinux() || OperatingSystem.IsMacOS())
        {
            detail = "DNNL native runtime RID is supported.";
            return true;
        }

        detail = $"DNNL native runtime is not packaged for {RuntimeInformation.OSDescription}.";
        return false;
    }

    // Opset 13: float32 x[1,2] times a constant 2x2 identity matrix.
    internal static byte[] BuildMatMulOnnxModel() => Convert.FromBase64String(
        "CA06YAoRCgF4CgF3EgF5IgZNYXRNdWwSBHRlc3QqGwgCCAIQASIQAACAPwAAAAAAAAAAAACAP0IBd1oTCgF4Eg4KDAgBEggKAggBCgIIAmITCgF5Eg4KDAgBEggKAggBCgIIAkIECgAQDQ==");

    private sealed record DnnlSmokeResult(
        bool Succeeded,
        DnnlReadinessBlocker Blocker,
        string Detail);
}
