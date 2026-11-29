using Trackdub.Domain;
using Trackdub.Inference.Onnx.NativeCudaTensorRt;
using System.Runtime.Versioning;

namespace Trackdub.Inference.Onnx.ExecutionProviders.Windows;

/// <summary>
/// Bootstrapper for the stock-ORT CUDA inference worker. The worker ships stock ONNX Runtime
/// with the native CUDA EP and intentionally carries no Windows ML payload, so catalog EPs
/// (DirectML, OpenVINO, QNN, VitisAI, MIGraphX, TRT-RTX plugin) are unsupported here: native
/// CUDA/TensorRT bootstrap directly, CPU needs nothing, everything else fails closed.
/// </summary>
[SupportedOSPlatform("windows10.0.19041.0")]
public sealed class StockCudaWindowsExecutionProviderBootstrapper : IExecutionProviderBootstrapper
{
    public Task<ExecutionProviderBootstrapResult> BootstrapAsync(
        ExecutionProviderKind provider,
        bool allowDownloads,
        CancellationToken cancellationToken)
    {
        cancellationToken.ThrowIfCancellationRequested();
        return Task.FromResult(Bootstrap(provider));
    }

    public Task<ExecutionProviderBootstrapResult> CheckReadinessAsync(
        ExecutionProviderKind provider,
        CancellationToken cancellationToken)
    {
        cancellationToken.ThrowIfCancellationRequested();
        return Task.FromResult(Bootstrap(provider));
    }

    private static ExecutionProviderBootstrapResult Bootstrap(ExecutionProviderKind provider)
    {
        if (provider is ExecutionProviderKind.Cuda or ExecutionProviderKind.TensorRt)
        {
            ExecutionProviderBootstrapResult nativeResult = NativeCudaTensorRtWindowsBootstrap.Bootstrap(provider, allowDownloads: false);
            if (!nativeResult.Succeeded)
            {
                return nativeResult;
            }

            // Static probes only prove the binaries load. EP viability (cuDNN/CUDA/nvinfer
            // version pairing, driver, GPU) is proven by the sacrificial probe subprocess,
            // which turns a native crash during real session creation into a fail-closed
            // result here. Unlike the static-failure path, the probe failure must not report
            // the crashed provider as selected: session creation crashes natively instead of
            // throwing a managed exception, and session creation routing keys off
            // SelectedProvider (never Succeeded), so the selected provider must be one that
            // actually survives.
            NativeGpuProbeKind probeKind = provider == ExecutionProviderKind.Cuda
                ? NativeGpuProbeKind.Cuda
                : NativeGpuProbeKind.TensorRt;
            NativeEpProbeResult probe = NativeEpProbeRunner.Probe(probeKind);
            return probe.Success ? nativeResult : ProbeFailureResult(provider, probe);
        }

        if (provider == ExecutionProviderKind.Cpu)
        {
            return new ExecutionProviderBootstrapResult(
                ExecutionProviderKind.Cpu,
                ExecutionProviderKind.Cpu,
                Succeeded: true,
                Detail: "CPU execution needs no bootstrap.");
        }

        return FailClosedWindowsMl(provider);
    }

    private static ExecutionProviderBootstrapResult ProbeFailureResult(ExecutionProviderKind provider, NativeEpProbeResult probe)
    {
        // TensorRT is an acceleration layer over the same CUDA stack. When its probe fails but
        // the CUDA probe passes, CUDA is the honest degradation: the same models execute on the
        // probe-verified CUDA EP, strictly better than dropping to CPU.
        if (provider == ExecutionProviderKind.TensorRt
            && NativeEpProbeRunner.Probe(NativeGpuProbeKind.Cuda).Success)
        {
            return new ExecutionProviderBootstrapResult(
                provider,
                ExecutionProviderKind.Cuda,
                Succeeded: false,
                Detail: $"TensorRT probe failed; routing to the probe-verified CUDA provider instead. {probe.Detail}",
                FailureReason: "trt-ep-probe-failed");
        }

        return new ExecutionProviderBootstrapResult(
            provider,
            ExecutionProviderKind.Cpu,
            Succeeded: false,
            Detail: probe.Detail,
            FailureReason: provider == ExecutionProviderKind.Cuda ? "cuda-ep-probe-failed" : "trt-ep-probe-failed");
    }

    private static ExecutionProviderBootstrapResult FailClosedWindowsMl(ExecutionProviderKind provider) =>
        new(
            provider,
            provider,
            Succeeded: false,
            Detail: $"Provider {provider} requires Windows ML, which the stock CUDA worker does not carry.",
            FailureReason: "windows-ml-unavailable-in-stock-host");
}
