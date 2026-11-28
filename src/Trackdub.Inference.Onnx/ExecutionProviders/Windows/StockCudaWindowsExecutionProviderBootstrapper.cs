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
            if (!nativeResult.Succeeded || provider != ExecutionProviderKind.Cuda)
            {
                return nativeResult;
            }

            // Static probes only prove the binaries load. EP viability (cuDNN/CUDA version
            // pairing, driver, GPU) is proven by the sacrificial probe subprocess, which turns
            // a native crash during real session creation into a fail-closed result here.
            // Unlike the static-failure path, the probe failure must not report CUDA as the
            // selected provider: session creation with CUDA crashes natively instead of throwing
            // a managed exception, so the only survivable outcome is routing away from CUDA.
            // Session creation routing keys off SelectedProvider (never Succeeded), so CPU is
            // the only honest answer here.
            CudaEpProbeResult probe = CudaEpProbeRunner.Probe();
            return probe.Success
                ? nativeResult
                : new ExecutionProviderBootstrapResult(
                    provider,
                    ExecutionProviderKind.Cpu,
                    Succeeded: false,
                    Detail: probe.Detail,
                    FailureReason: "cuda-ep-probe-failed");
        }

        if (provider == ExecutionProviderKind.Cpu)
        {
            return new ExecutionProviderBootstrapResult(
                ExecutionProviderKind.Cpu,
                ExecutionProviderKind.Cpu,
                Succeeded: true,
                Detail: "CPU execution needs no bootstrap.");
        }

        return new ExecutionProviderBootstrapResult(
            provider,
            provider,
            Succeeded: false,
            Detail: $"Provider {provider} requires Windows ML, which the stock CUDA worker does not carry.",
            FailureReason: "windows-ml-unavailable-in-stock-host");
    }
}
