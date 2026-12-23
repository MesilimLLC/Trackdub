using System.Runtime.Versioning;
using LinML.Catalog;
using LinML.Contracts;
using Trackdub.Contracts.ApplicationContracts;
using Trackdub.Inference.Onnx.TensorRtRtx;
using Trackdub.Inference.Runtime.TensorRtRtx;

namespace Trackdub.Inference.Onnx.ExecutionProviders.LinMl;

/// <summary>
/// Linux TensorRT-RTX bootstrap: NVIDIA's EP ABI plugin, vendored and registered through the LinML
/// catalog like the OpenVINO and MIGraphX plugins. A plugin directory the user chose (the studio
/// setting or <c>TRACKDUB_TRT_RTX_EP_DIR</c>) still wins and keeps its own registration path.
/// </summary>
[SupportedOSPlatform("linux")]
internal sealed class LinMlTensorRtRtxBootstrap : ITensorRtRtxProviderBootstrap
{
    internal const string LicenseNotAcceptedDetail =
        "NVIDIA TensorRT RTX license not accepted. Accept the license in Model Manager before installing the plugin.";

    private readonly LinMlPluginCatalog _plugin;
    private readonly ITensorRtRtxProviderBootstrap _directoryBootstrap;
    private readonly Func<CancellationToken, ValueTask<string?>> _explicitPluginDirectory;
    private readonly Func<CancellationToken, ValueTask<bool>> _isLicenseAccepted;
    private readonly Func<(bool Eligible, TensorRtRtxReadinessBlocker Blocker, string Detail)> _hardwareGate;
    private readonly Func<string?, bool> _isOverrideUsable;
    private readonly LinMlWsl2TensorRtRtxPlugin _wsl2Plugin;
    private readonly Func<bool> _isPluginRegistered;

    public LinMlTensorRtRtxBootstrap(
        IExecutionProviderCatalog catalog,
        ITensorRtRtxProviderBootstrap directoryBootstrap,
        Func<CancellationToken, ValueTask<string?>> explicitPluginDirectory,
        Func<CancellationToken, ValueTask<bool>> isLicenseAccepted,
        Func<(bool Eligible, TensorRtRtxReadinessBlocker Blocker, string Detail)> hardwareGate,
        Func<string?, bool> isOverrideUsable,
        LinMlWsl2TensorRtRtxPlugin wsl2Plugin,
        Func<bool> isPluginRegistered)
    {
        _plugin = new LinMlPluginCatalog(
            catalog ?? throw new ArgumentNullException(nameof(catalog)),
            ProviderId.TensorrtRtx,
            "TensorRT-RTX");
        _directoryBootstrap = directoryBootstrap ?? throw new ArgumentNullException(nameof(directoryBootstrap));
        _explicitPluginDirectory = explicitPluginDirectory ?? throw new ArgumentNullException(nameof(explicitPluginDirectory));
        _isLicenseAccepted = isLicenseAccepted ?? throw new ArgumentNullException(nameof(isLicenseAccepted));
        _hardwareGate = hardwareGate ?? throw new ArgumentNullException(nameof(hardwareGate));
        _isOverrideUsable = isOverrideUsable ?? throw new ArgumentNullException(nameof(isOverrideUsable));
        _wsl2Plugin = wsl2Plugin ?? throw new ArgumentNullException(nameof(wsl2Plugin));
        _isPluginRegistered = isPluginRegistered ?? throw new ArgumentNullException(nameof(isPluginRegistered));
    }

    public static LinMlTensorRtRtxBootstrap Create(
        Func<CancellationToken, ValueTask<string?>> explicitPluginDirectory,
        Func<CancellationToken, ValueTask<bool>> isLicenseAccepted,
        Func<CancellationToken, ValueTask<string?>>? managedInstallDirectory = null)
    {
        ArgumentNullException.ThrowIfNull(explicitPluginDirectory);

        Func<CancellationToken, ValueTask<string?>> overrideDirectory = PinnedOverrideDirectory(
            explicitPluginDirectory,
            managedInstallDirectory,
            Environment.GetEnvironmentVariable);

        return new LinMlTensorRtRtxBootstrap(
            ExecutionProviderCatalog.GetDefault(),
            new TensorRtRtxPluginService(overrideDirectory, static _ => ValueTask.FromResult<string?>(null)),
            overrideDirectory,
            isLicenseAccepted,
            LinuxNvidiaHardwareGate.Evaluate,
            static directory => !string.IsNullOrWhiteSpace(directory)
                && TensorRtRtxPluginLocator.Resolve(directory).Succeeded,
            LinMlWsl2TensorRtRtxPlugin.CreateDefault(),
            TensorRtRtxOrtProbe.IsPluginProviderListed);
    }

    /// <summary>
    /// The setting's directory, else the environment variable's, skipping managed bundles of a version
    /// other than the pin. <paramref name="managedInstallDirectory"/> only names the pin: LinML, not that
    /// directory, supplies the plugin when neither override applies.
    /// </summary>
    internal static Func<CancellationToken, ValueTask<string?>> PinnedOverrideDirectory(
        Func<CancellationToken, ValueTask<string?>> explicitPluginDirectory,
        Func<CancellationToken, ValueTask<string?>>? managedInstallDirectory,
        Func<string, string?> getEnvironmentVariable) =>
        async cancellationToken =>
        {
            string? pin = managedInstallDirectory is null
                ? null
                : await managedInstallDirectory(cancellationToken).ConfigureAwait(false);
            string?[] candidates =
            [
                await explicitPluginDirectory(cancellationToken).ConfigureAwait(false),
                getEnvironmentVariable(TensorRtRtxProviderConstants.PluginDirectoryEnvironmentVariable),
            ];
            return candidates.FirstOrDefault(directory => !string.IsNullOrWhiteSpace(directory)
                && !TensorRtRtxProviderConstants.IsOtherVersionManagedInstallDirectory(directory, pin));
        };

    public async Task<TensorRtRtxBootstrapResult> EnsureRegisteredAsync(
        bool allowProviderDownloads,
        CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();

        // The catalog would download the plugin on any linux-x64 host and then expose no device, so
        // check for an NVIDIA driver before touching it.
        (bool eligible, TensorRtRtxReadinessBlocker hardwareBlocker, string hardwareDetail) = _hardwareGate();
        if (!eligible)
        {
            return Failure(hardwareBlocker, hardwareDetail);
        }

        string? explicitDirectory = await _explicitPluginDirectory(cancellationToken).ConfigureAwait(false);
        bool overrideUsable = _isOverrideUsable(explicitDirectory);

        // Another bootstrap in this process (for example the DI-wired one using the studio setting)
        // may already have registered the plugin; ORT keeps one registration per EP name.
        if (_isPluginRegistered())
        {
            // ORT cannot replace a registration, so an outdated runtime that is already loaded stays until restart.
            // What is loaded is the recorded registration; the override setting or the files on disk now say nothing
            // about it. Without a record, fall back to the stock runtime unless a usable override is configured.
            LinMlTensorRtRtxRegistration? registration = LinMlTensorRtRtxRegistrationRecord.Current;
            // Libraries retained by an earlier attempt stay loaded whichever directory registered afterwards.
            bool outdatedStockLoaded = LinMlTensorRtRtxRegistrationRecord.OutdatedStockLoaded
                || registration?.Source switch
                {
                    LinMlTensorRtRtxRegistrationSource.UserDirectory => false,
                    LinMlTensorRtRtxRegistrationSource.Stock => registration.StockRuntimeOutdated,
                    _ => !overrideUsable && _wsl2Plugin.HasOutdatedStockRuntime(),
                };

            if (allowProviderDownloads
                && outdatedStockLoaded
                && await _isLicenseAccepted(cancellationToken).ConfigureAwait(false))
            {
                return RestartRequired();
            }

            return new TensorRtRtxBootstrapResult(
                Succeeded: true,
                TensorRtRtxProviderIds.PluginEpAbi,
                Blocker: null,
                "TensorRT RTX EP ABI plugin is already registered in this process.");
        }

        if (overrideUsable)
        {
            TensorRtRtxBootstrapResult directory = await _directoryBootstrap
                .EnsureRegisteredAsync(allowProviderDownloads: false, cancellationToken)
                .ConfigureAwait(false);
            if (directory.Succeeded)
            {
                LinMlTensorRtRtxRegistrationRecord.RecordIfUnset(
                    new(LinMlTensorRtRtxRegistrationSource.UserDirectory, StockRuntimeOutdated: false));
                if (await RestartNeededAsync(allowProviderDownloads, cancellationToken).ConfigureAwait(false))
                {
                    return RestartRequired();
                }
            }

            return directory;
        }

        // An explicit install must reach the catalog before the outdated libraries are loaded, or it reports
        // success without upgrading. The catalog replaces the stock runtime and registers the WSL2 build.
        bool upgradeStock = allowProviderDownloads
            && _wsl2Plugin.HasOutdatedStockRuntime()
            && await _isLicenseAccepted(cancellationToken).ConfigureAwait(false);

        // WSL2 needs LinML's patched plugin, registered before the catalog registers the stock one.
        LinMlWsl2PluginResult wsl2 = upgradeStock
            ? new(LinMlWsl2PluginStatus.NotApplicable, "The stock TensorRT-RTX runtime is outdated.")
            : _wsl2Plugin.TryRegister();
        if (wsl2.Status is LinMlWsl2PluginStatus.Registered)
        {
            return await ReadyAsync(wsl2.Detail, allowProviderDownloads, cancellationToken).ConfigureAwait(false);
        }

        if (wsl2.Status is LinMlWsl2PluginStatus.Failed)
        {
            return Failure(TensorRtRtxReadinessBlocker.EpRegisterFailed, wsl2.Detail);
        }

        // The patched build links the stock plugin's libraries. With downloads allowed the catalog installs
        // them below (and registers the stock plugin, so the patched build takes over after a restart).
        if (wsl2.Status is LinMlWsl2PluginStatus.StockMissing && !allowProviderDownloads)
        {
            return Failure(TensorRtRtxReadinessBlocker.EpNotPresent, $"{wsl2.Detail} {wsl2.Hint}");
        }

        // The catalog downloads from PyPI without any license step, so the NVIDIA license gate
        // has to be applied here.
        bool allowDownloads = allowProviderDownloads
            && await _isLicenseAccepted(cancellationToken).ConfigureAwait(false);

        LinuxPluginCatalogResult catalog = await _plugin
            .EnsureReadyAsync(allowDownloads, cancellationToken)
            .ConfigureAwait(false);
        if (catalog.IsReady)
        {
            // The catalog's stock plugin is the one now registered; its runtime is whatever is on disk after the install.
            bool catalogOutdated = _wsl2Plugin.HasOutdatedStockRuntime();
            if (catalogOutdated)
            {
                LinMlTensorRtRtxRegistrationRecord.MarkOutdatedStockLoaded(_wsl2Plugin.StockRuntimeVersion());
            }

            LinMlTensorRtRtxRegistrationRecord.RecordIfUnset(
                new(LinMlTensorRtRtxRegistrationSource.Stock, catalogOutdated));
            return await ReadyAsync(catalog.Detail, allowProviderDownloads, cancellationToken).ConfigureAwait(false);
        }

        if (allowProviderDownloads && !allowDownloads && catalog.Status is LinuxPluginCatalogStatus.NotInstalled)
        {
            return Failure(TensorRtRtxReadinessBlocker.EpDownloadFailed, LicenseNotAcceptedDetail);
        }

        string detail = catalog.Status is LinuxPluginCatalogStatus.NoDevices && wsl2.Hint is not null
            ? $"{catalog.Detail} {wsl2.Hint}"
            : catalog.Detail;
        return Failure(MapBlocker(catalog.Status, allowDownloads), detail);
    }

    // An earlier failed attempt can leave outdated libraries loaded, so a registration that succeeds after the
    // files were updated still needs a restart before an explicit install can be reported as done.
    private async ValueTask<TensorRtRtxBootstrapResult> ReadyAsync(
        string detail,
        bool allowProviderDownloads,
        CancellationToken cancellationToken)
    {
        if (await RestartNeededAsync(allowProviderDownloads, cancellationToken).ConfigureAwait(false))
        {
            return RestartRequired();
        }

        return new TensorRtRtxBootstrapResult(
            Succeeded: true,
            TensorRtRtxProviderIds.PluginEpAbi,
            Blocker: null,
            detail);
    }

    private async ValueTask<bool> RestartNeededAsync(bool allowProviderDownloads, CancellationToken cancellationToken) =>
        allowProviderDownloads
        && LinMlTensorRtRtxRegistrationRecord.OutdatedStockLoaded
        && await _isLicenseAccepted(cancellationToken).ConfigureAwait(false);

    private static TensorRtRtxBootstrapResult RestartRequired() =>
        Failure(
            TensorRtRtxReadinessBlocker.EpRegisterFailed,
            "An outdated TensorRT-RTX runtime is already loaded in this process. Restart Trackdub and install again to upgrade it.");

    internal static TensorRtRtxReadinessBlocker MapBlocker(LinuxPluginCatalogStatus status, bool downloadsAllowed) =>
        status switch
        {
            LinuxPluginCatalogStatus.NotInstalled => TensorRtRtxReadinessBlocker.EpNotPresent,
            LinuxPluginCatalogStatus.NoDevices => TensorRtRtxReadinessBlocker.OrtProviderUnavailable,
            LinuxPluginCatalogStatus.Unsupported => TensorRtRtxReadinessBlocker.PlatformUnsupported,
            _ => downloadsAllowed
                ? TensorRtRtxReadinessBlocker.EpDownloadFailed
                : TensorRtRtxReadinessBlocker.EpRegisterFailed,
        };

    private static TensorRtRtxBootstrapResult Failure(TensorRtRtxReadinessBlocker blocker, string detail) =>
        new(Succeeded: false, TensorRtRtxProviderIds.PluginEpAbi, blocker, detail);
}
