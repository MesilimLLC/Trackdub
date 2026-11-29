using Trackdub.Application.Runtime;
using Trackdub.Contracts;
using Trackdub.Contracts.ApplicationContracts;
using Trackdub.Inference.Onnx.Runtime;

namespace Trackdub.Composition.NvidiaRuntime;

/// <summary>One installable NVIDIA runtime component.</summary>
internal sealed record NvidiaRuntimePart(
    string DisplayName,
    Func<bool> IsInstalled,
    Func<bool, IProgress<string>, CancellationToken, Task<string>> EnsureAsync);

/// <summary>
/// Installs the CUDA runtime, cuDNN and TensorRT components in order after the NVIDIA runtime
/// license has been accepted. Components that are already installed are skipped.
/// </summary>
internal sealed class NvidiaRuntimeInstaller(
    IStudioSettingsService settingsService,
    Func<bool>? isWindows = null,
    Func<TensorRtRtxCudaVariantResolution>? resolveCudaVariant = null,
    IReadOnlyList<NvidiaRuntimePart>? parts = null) : INvidiaRuntimeInstaller
{
    private const string UnsupportedPlatformDetail =
        "The NVIDIA runtime install is only available on Windows.";

    private const string UnsupportedPlatformStatusDetail =
        "The NVIDIA runtime is only managed by Trackdub on Windows.";

    private const string LicenseNotAcceptedDetail =
        "The NVIDIA runtime license has not been accepted. Re-run with --accept-license after reviewing the NVIDIA license terms.";

    private readonly Func<bool> _isWindows = isWindows ?? OperatingSystem.IsWindows;

    private readonly Func<TensorRtRtxCudaVariantResolution> _resolveCudaVariant =
        resolveCudaVariant ?? (() => TensorRtRtxCudaVariantResolver.Resolution);

    private readonly IReadOnlyList<NvidiaRuntimePart> _parts = parts ?? DefaultParts;

    private static IReadOnlyList<NvidiaRuntimePart> DefaultParts { get; } =
    [
        FromGroup(WindowsNvidiaRuntimeAcquisition.CudaGroup),
        FromGroup(WindowsNvidiaRuntimeAcquisition.CuDnnGroup),
        FromGroup(WindowsNvidiaRuntimeAcquisition.TensorRtGroup),
    ];

    private static NvidiaRuntimePart FromGroup(WindowsNvidiaRuntimeAcquisition.Group group) =>
        new(
            group.DisplayName,
            () => group.IsInstalled,
            (licenseAccepted, progress, cancellationToken) =>
                WindowsNvidiaRuntimeAcquisition.EnsureGroupAsync(group, licenseAccepted, progress, cancellationToken));

    public NvidiaRuntimeStatus GetStatus()
    {
        if (!_isWindows())
        {
            return new NvidiaRuntimeStatus(false, false, false, false, null, UnsupportedPlatformStatusDetail);
        }

        return new NvidiaRuntimeStatus(
            true,
            WindowsNvidiaRuntimeAcquisition.IsCudaRuntimeInstalled,
            WindowsNvidiaRuntimeAcquisition.IsCuDnnInstalled,
            WindowsNvidiaRuntimeAcquisition.IsTensorRtInstalled,
            WindowsNvidiaRuntimeAcquisition.InstallRoot,
            WindowsNvidiaRuntimeAcquisition.DescribeMissingComponents());
    }

    public async Task<NvidiaRuntimeInstallResult> EnsureInstalledAsync(
        IProgress<string> progress,
        CancellationToken cancellationToken = default)
    {
        TensorRtRtxCudaVariantResolution cudaVariant = _resolveCudaVariant();
        if (await FindRefusalAsync(cudaVariant, cancellationToken).ConfigureAwait(false) is { } refusal)
        {
            return Failed(refusal);
        }

        progress.Report(cudaVariant.Detail);
        foreach (NvidiaRuntimePart part in _parts.Where(part => !part.IsInstalled()))
        {
            progress.Report($"Installing {part.DisplayName}…");
            if (await TryInstallAsync(part, progress, cancellationToken).ConfigureAwait(false) is { } failure)
            {
                return Failed(failure);
            }
        }

        return new NvidiaRuntimeInstallResult(true, WindowsNvidiaRuntimeAcquisition.InstallRoot);
    }

    private static NvidiaRuntimeInstallResult Failed(string detail) => new(false, null, detail);

    private async Task<string?> FindRefusalAsync(
        TensorRtRtxCudaVariantResolution cudaVariant,
        CancellationToken cancellationToken)
    {
        if (!_isWindows())
        {
            return UnsupportedPlatformDetail;
        }

        StudioSettings settings = await settingsService.LoadAsync(cancellationToken).ConfigureAwait(false);
        return settings.NvidiaRuntimeLicenseAccepted
            ? DescribeUnsupportedCudaLine(cudaVariant)
            : LicenseNotAcceptedDetail;
    }

    private static string? DescribeUnsupportedCudaLine(TensorRtRtxCudaVariantResolution resolution)
    {
        if (resolution.DriverCudaMajor is < 13)
        {
            return $"{resolution.Detail} The NVIDIA runtime install targets CUDA 13; update the NVIDIA driver to a CUDA 13 capable release and retry.";
        }

        return string.Equals(resolution.Variant, "cu12", StringComparison.OrdinalIgnoreCase)
            ? $"{resolution.Detail} The NVIDIA runtime install targets CUDA 13; unset {TensorRtRtxCudaVariantResolver.OverrideEnvironmentVariable} (or set it to cu13) and retry."
            : null;
    }

    private static async Task<string?> TryInstallAsync(
        NvidiaRuntimePart part,
        IProgress<string> progress,
        CancellationToken cancellationToken)
    {
        try
        {
            _ = await part.EnsureAsync(true, progress, cancellationToken).ConfigureAwait(false);
            return null;
        }
        catch (OperationCanceledException)
        {
            throw;
        }
        catch (Exception ex)
        {
            return $"{part.DisplayName} install failed: {ex.Message}";
        }
    }
}
