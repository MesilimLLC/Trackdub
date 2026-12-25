using Trackdub.Contracts.ApplicationContracts;
using Trackdub.Domain;
using Trackdub.Inference.Onnx.Dnnl;
using Trackdub.Inference.Onnx.Runtime.Planning;
using Trackdub.Inference.Onnx.TensorRtRtx;
using Trackdub.Inference.Runtime.NativeCudaTensorRt;

namespace Trackdub.Inference.Onnx.ExecutionProviders;

public sealed class PortableExecutionProviderBootstrapper : IExecutionProviderBootstrapper
{
    private readonly ITensorRtRtxProviderBootstrap? _tensorRtRtxBootstrap;
    private readonly INativeCudaTensorRtWindowsPolicy? _nativeCudaTensorRtWindowsPolicy;

    public PortableExecutionProviderBootstrapper()
        : this(null, null)
    {
    }

    public PortableExecutionProviderBootstrapper(
        ITensorRtRtxProviderBootstrap? tensorRtRtxBootstrap,
        INativeCudaTensorRtWindowsPolicy? nativeCudaTensorRtWindowsPolicy = null)
    {
        _tensorRtRtxBootstrap = tensorRtRtxBootstrap;
        _nativeCudaTensorRtWindowsPolicy = nativeCudaTensorRtWindowsPolicy;
    }

    public async Task<ExecutionProviderBootstrapResult> BootstrapAsync(
        ExecutionProviderKind provider,
        bool allowDownloads,
        CancellationToken cancellationToken)
    {
        cancellationToken.ThrowIfCancellationRequested();

        if (provider is ExecutionProviderKind.Dnnl)
        {
            return await CheckDnnlAsync(cancellationToken).ConfigureAwait(false);
        }

        if (provider is ExecutionProviderKind.TensorRTRtx && CanBootstrapTensorRtRtx())
        {
            TensorRtRtxBootstrapResult bootstrap = await _tensorRtRtxBootstrap!
                .EnsureRegisteredAsync(allowDownloads, cancellationToken)
                .ConfigureAwait(false);
            return CreateTensorRtRtxResult(provider, bootstrap);
        }

        if (OperatingSystem.IsWindowsVersionAtLeast(10, 0, 19041)
            && provider is ExecutionProviderKind.Cuda or ExecutionProviderKind.TensorRt
            && _nativeCudaTensorRtWindowsPolicy is not null
            && await _nativeCudaTensorRtWindowsPolicy
                .IsNativeProvidersAllowedOnWindowsAsync(cancellationToken)
                .ConfigureAwait(false))
        {
            return BootstrapNativeWindowsProvider(provider);
        }

        return CreateResult(provider);
    }

    public async Task<ExecutionProviderBootstrapResult> CheckReadinessAsync(
        ExecutionProviderKind provider,
        CancellationToken cancellationToken)
    {
        cancellationToken.ThrowIfCancellationRequested();

        if (provider is ExecutionProviderKind.Dnnl)
        {
            return await CheckDnnlAsync(cancellationToken).ConfigureAwait(false);
        }

        if (provider is ExecutionProviderKind.TensorRTRtx && CanBootstrapTensorRtRtx())
        {
            TensorRtRtxBootstrapResult bootstrap = await _tensorRtRtxBootstrap!
                .EnsureRegisteredAsync(allowProviderDownloads: false, cancellationToken)
                .ConfigureAwait(false);
            return CreateTensorRtRtxResult(provider, bootstrap);
        }

        if (OperatingSystem.IsWindowsVersionAtLeast(10, 0, 19041)
            && provider is ExecutionProviderKind.Cuda or ExecutionProviderKind.TensorRt
            && _nativeCudaTensorRtWindowsPolicy is not null
            && await _nativeCudaTensorRtWindowsPolicy
                .IsNativeProvidersAllowedOnWindowsAsync(cancellationToken)
                .ConfigureAwait(false))
        {
            return BootstrapNativeWindowsProvider(provider);
        }

        return CreateResult(provider);
    }

    private static ExecutionProviderBootstrapResult BootstrapNativeWindowsProvider(ExecutionProviderKind provider)
    {
        if (provider == ExecutionProviderKind.Cuda)
        {
            if (!CudaOrtProbe.IsCudaProviderListed())
            {
                string detail = "CUDAExecutionProvider is not listed. "
                    + NativeCudaTensorRtWindowsProviderConstants.WindowsCudaInstallHint;
                return new(provider, provider, Succeeded: false, Detail: detail, FailureReason: detail);
            }

            if (!CudaOrtProbe.IsCuDnn9Available())
            {
                string detail = "cuDNN 9 (cudnn64_9.dll) not found. "
                    + NativeCudaTensorRtWindowsProviderConstants.WindowsCuDnn9InstallHint;
                return new(provider, provider, Succeeded: false, Detail: detail, FailureReason: detail);
            }

            return new(provider, provider, Succeeded: true,
                Detail: "Native ORT CUDA execution provider and cuDNN 9 are available.");
        }

        bool librariesPresent = NativeTensorRtLibraryProbe.IsNativeTensorRtAvailable();
        bool ortListed = TensorRtRtxOrtProbe.IsNativeTensorRtProviderListed();
        if (!librariesPresent || !ortListed)
        {
            string detail = !librariesPresent
                ? "nvinfer.dll was not found. " + NativeCudaTensorRtWindowsProviderConstants.WindowsTensorRtInstallHint
                : "TensorrtExecutionProvider is not listed. " + NativeCudaTensorRtWindowsProviderConstants.WindowsTensorRtInstallHint;
            return new(provider, provider, Succeeded: false, Detail: detail, FailureReason: detail);
        }

        return new(provider, provider, Succeeded: true,
            Detail: "Native ORT TensorRT execution provider libraries and EP are available.");
    }

    private bool CanBootstrapTensorRtRtx() =>
        _tensorRtRtxBootstrap is not null
        && (OperatingSystem.IsWindows() || OperatingSystem.IsLinux());

    private static async Task<ExecutionProviderBootstrapResult> CheckDnnlAsync(CancellationToken cancellationToken)
    {
        DnnlReadinessReport report = await new DnnlReadinessProbe()
            .ProbeAsync(allowProviderDownloads: false, cancellationToken).ConfigureAwait(false);
        return report.IsReady
            ? new(ExecutionProviderKind.Dnnl, ExecutionProviderKind.Dnnl, Succeeded: true, Detail: report.Detail)
            : new(ExecutionProviderKind.Dnnl, ExecutionProviderKind.Cpu, Succeeded: false,
                Detail: report.Detail, FailureReason: report.Detail);
    }

    private static ExecutionProviderBootstrapResult CreateTensorRtRtxResult(
        ExecutionProviderKind provider,
        TensorRtRtxBootstrapResult bootstrap) =>
        bootstrap.Succeeded
            ? new(provider, provider, Succeeded: true, Detail: bootstrap.Detail)
            : new(provider, ExecutionProviderKind.Cpu, Succeeded: false,
                Detail: bootstrap.Detail,
                FailureReason: $"TensorRT RTX bootstrap failed: {bootstrap.Detail}");

    private static ExecutionProviderBootstrapResult CreateResult(ExecutionProviderKind provider) =>
        provider switch
        {
            ExecutionProviderKind.Cpu =>
                new(provider, provider, Succeeded: true,
                    Detail: "CPU provider is available in the portable ONNX runtime build."),

            ExecutionProviderKind.DirectMl or
            ExecutionProviderKind.TensorRTRtx or
            ExecutionProviderKind.OpenVino or
            ExecutionProviderKind.OpenVinoCatalog or
            ExecutionProviderKind.CoreMl or
            ExecutionProviderKind.Cuda or
            ExecutionProviderKind.TensorRt or
            ExecutionProviderKind.Migraphx or
            ExecutionProviderKind.Qnn or
            ExecutionProviderKind.AmdGpu or
            ExecutionProviderKind.Vulkan or
            ExecutionProviderKind.VitisAi =>
                new(provider, ExecutionProviderKind.Cpu, Succeeded: false,
                    Detail: $"{provider} is not available in the portable net11.0 build. Falling back to CPU.",
                    FailureReason: $"{provider} unavailable in portable build; CPU fallback activated."),

            _ => throw new ArgumentOutOfRangeException(nameof(provider), provider, "Unsupported execution provider kind."),
        };
}
