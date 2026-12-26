using Trackdub.Domain;
using Trackdub.Contracts.ApplicationContracts;
using Trackdub.Inference.Onnx.Dnnl;
using System.Runtime.Versioning;

namespace Trackdub.Inference.Onnx.ExecutionProviders.Mac;

/// <summary>
/// macOS-specific execution provider bootstrapper. Core ML is selected only after the loaded
/// ONNX Runtime exposes its EP and a CPU-fallback-disabled smoke graph succeeds.
/// </summary>
[SupportedOSPlatform("macos10.15")]
public sealed class MacExecutionProviderBootstrapper : IExecutionProviderBootstrapper
{
    private readonly IDnnlReadinessProbe _dnnlReadinessProbe;
    private readonly ICoreMlReadinessProbe _coreMlReadinessProbe;

    public MacExecutionProviderBootstrapper(
        ICoreMlReadinessProbe? coreMlReadinessProbe = null,
        IDnnlReadinessProbe? dnnlReadinessProbe = null)
    {
        _coreMlReadinessProbe = coreMlReadinessProbe ?? new CoreMlReadinessProbe();
        _dnnlReadinessProbe = dnnlReadinessProbe ?? new DnnlReadinessProbe();
    }

    public Task<ExecutionProviderBootstrapResult> BootstrapAsync(
        ExecutionProviderKind provider,
        bool allowDownloads,
        CancellationToken cancellationToken)
    {
        cancellationToken.ThrowIfCancellationRequested();

        if (provider is ExecutionProviderKind.Dnnl)
        {
            return ResolveDnnlAsync(provider, cancellationToken);
        }

        if (provider is ExecutionProviderKind.CoreMl)
        {
            return ResolveCoreMlAsync(provider, cancellationToken);
        }

        return Task.FromResult(provider switch
        {
            ExecutionProviderKind.Cpu =>
                new ExecutionProviderBootstrapResult(
                    provider, provider, Succeeded: true,
                    Detail: "CPU always available on macOS."),

            _ =>
                new ExecutionProviderBootstrapResult(
                    provider, ExecutionProviderKind.Cpu, Succeeded: false,
                    Detail: $"{provider} is not available on macOS. Falling back to CPU.",
                    FailureReason: $"{provider} not supported on macOS."),
        });
    }

    public Task<ExecutionProviderBootstrapResult> CheckReadinessAsync(
        ExecutionProviderKind provider,
        CancellationToken cancellationToken) =>
        BootstrapAsync(provider, allowDownloads: false, cancellationToken);

    private async Task<ExecutionProviderBootstrapResult> ResolveCoreMlAsync(
        ExecutionProviderKind provider,
        CancellationToken cancellationToken)
    {
        CoreMlReadinessReport report = await _coreMlReadinessProbe
            .ProbeAsync(cancellationToken)
            .ConfigureAwait(false);
        return report.IsReady
            ? new(provider, provider, Succeeded: true, Detail: report.Detail)
            : new(provider, ExecutionProviderKind.Cpu, Succeeded: false,
                Detail: $"{report.Detail} Falling back to CPU.",
                FailureReason: report.Detail);
    }

    private async Task<ExecutionProviderBootstrapResult> ResolveDnnlAsync(
        ExecutionProviderKind provider,
        CancellationToken cancellationToken)
    {
        DnnlReadinessReport report = await _dnnlReadinessProbe
            .ProbeAsync(allowProviderDownloads: false, cancellationToken)
            .ConfigureAwait(false);
        return report.IsReady
            ? new(provider, provider, Succeeded: true, Detail: report.Detail)
            : new(provider, ExecutionProviderKind.Cpu, Succeeded: false,
                Detail: $"{report.Detail} Falling back to CPU.",
                FailureReason: report.Detail);
    }
}
