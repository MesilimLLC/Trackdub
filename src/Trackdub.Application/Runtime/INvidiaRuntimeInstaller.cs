namespace Trackdub.Application.Runtime;

/// <summary>
/// Installs the user-local NVIDIA runtime stack (CUDA runtime, cuDNN, TensorRT) that the
/// TensorRT RTX and CUDA execution providers load on Windows.
/// </summary>
public interface INvidiaRuntimeInstaller
{
    /// <summary>Reports which components are installed without touching the network.</summary>
    NvidiaRuntimeStatus GetStatus();

    /// <summary>
    /// Downloads and installs each missing component in order, reporting human-readable status
    /// through <paramref name="progress"/>. Requires the stored NVIDIA runtime license acceptance.
    /// </summary>
    Task<NvidiaRuntimeInstallResult> EnsureInstalledAsync(
        IProgress<string> progress,
        CancellationToken cancellationToken = default);
}

/// <summary>Which NVIDIA runtime components are present on this machine.</summary>
public sealed record NvidiaRuntimeStatus(
    bool IsSupported,
    bool CudaRuntimeInstalled,
    bool CuDnnInstalled,
    bool TensorRtInstalled,
    string? InstallRoot,
    string Detail);

/// <summary>The outcome of an NVIDIA runtime install attempt.</summary>
public sealed record NvidiaRuntimeInstallResult(
    bool Succeeded,
    string? InstallRoot,
    string? FailureDetail = null);
