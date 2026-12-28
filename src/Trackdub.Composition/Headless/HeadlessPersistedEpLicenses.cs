using Trackdub.Contracts;
using Trackdub.Infrastructure.Settings;

namespace Trackdub.Composition.Headless;

/// <summary>
/// Reads and writes vendor EP license flags on disk. Headless CLI hosts wrap
/// <see cref="IStudioSettingsService"/> with an in-memory overlay so process-local
/// hardware pins do not mutate studio settings; license acceptance still has to
/// survive to the next process.
/// </summary>
public static class HeadlessPersistedEpLicenses
{
    public static TrackdubStoragePaths ResolveStoragePaths(HeadlessTrackdubOptions options)
    {
        ArgumentNullException.ThrowIfNull(options);
        if (options.ModelDirectory is null &&
            options.ModelCacheDirectory is null &&
            options.LogDirectory is null)
        {
            return new TrackdubStoragePaths();
        }

        string userDataRoot = options.LogDirectory
            ?? options.ModelDirectory
            ?? options.ModelCacheDirectory!;
        string userCacheRoot = options.ModelDirectory
            ?? options.ModelCacheDirectory
            ?? options.LogDirectory!;

        return new TrackdubStoragePaths(
            new TrackdubStorageOptions(
                UserDataRoot: userDataRoot,
                UserCacheRoot: userCacheRoot,
                SharedAssetRoot: null,
                IsPortable: false,
                ExplicitModelCacheDirectory: options.ModelCacheDirectory ?? options.ModelDirectory,
                ExplicitEngineCacheDirectory: Environment.GetEnvironmentVariable(
                    TrackdubStoragePathResolver.EngineCacheRootEnvironmentVariable)));
    }

    public static StudioSettings Load(HeadlessTrackdubOptions options) =>
        Load(ResolveStoragePaths(options));

    public static StudioSettings Load(IAppStoragePaths storagePaths)
    {
        ArgumentNullException.ThrowIfNull(storagePaths);
        JsonStudioSettingsService disk = CreateDiskStore(storagePaths);
        return disk.LoadAsync(CancellationToken.None).ConfigureAwait(false).GetAwaiter().GetResult();
    }

    public static Task PersistNvidiaTensorRtRtxAcceptanceAsync(
        IAppStoragePaths storagePaths,
        CancellationToken cancellationToken) =>
        PersistAcceptanceAsync(
            storagePaths,
            settings => settings.NvidiaTensorRtRtxLicenseAccepted,
            settings => settings with { NvidiaTensorRtRtxLicenseAccepted = true },
            cancellationToken);

    public static Task PersistQualcommQnnAcceptanceAsync(
        IAppStoragePaths storagePaths,
        CancellationToken cancellationToken) =>
        PersistAcceptanceAsync(
            storagePaths,
            settings => settings.QualcommQnnLicenseAccepted,
            settings => settings with { QualcommQnnLicenseAccepted = true },
            cancellationToken);

    public static Task PersistAmdGpuAcceptanceAsync(
        IAppStoragePaths storagePaths,
        CancellationToken cancellationToken) =>
        PersistAcceptanceAsync(
            storagePaths,
            settings => settings.AmdGpuLicenseAccepted,
            settings => settings with { AmdGpuLicenseAccepted = true },
            cancellationToken);

    public static Task PersistNvidiaRuntimeAcceptanceAsync(
        IAppStoragePaths storagePaths,
        CancellationToken cancellationToken) =>
        PersistAcceptanceAsync(
            storagePaths,
            settings => settings.NvidiaRuntimeLicenseAccepted,
            settings => settings with { NvidiaRuntimeLicenseAccepted = true },
            cancellationToken);

    /// <summary>
    /// Records NVIDIA runtime license acceptance on disk for later processes and in
    /// <paramref name="settingsService"/> for the current one.
    /// </summary>
    public static async Task AcceptNvidiaRuntimeLicenseAsync(
        IStudioSettingsService settingsService,
        IAppStoragePaths storagePaths,
        CancellationToken cancellationToken)
    {
        ArgumentNullException.ThrowIfNull(settingsService);
        await PersistNvidiaRuntimeAcceptanceAsync(storagePaths, cancellationToken).ConfigureAwait(false);

        // The headless overlay is a snapshot taken at startup, so the disk write alone stays
        // invisible to the installer running in this process.
        StudioSettings current = await settingsService.LoadAsync(cancellationToken).ConfigureAwait(false);
        await settingsService
            .SaveAsync(current with { NvidiaRuntimeLicenseAccepted = true }, cancellationToken)
            .ConfigureAwait(false);
    }

    /// <summary>
    /// Records acceptance of a catalog license flag (for example <c>MaxineLipSyncLicenseAccepted</c>) on disk.
    /// Returns false when <paramref name="flagName"/> is not a known catalog license flag.
    /// </summary>
    public static async Task<bool> PersistCatalogLicenseAcceptanceAsync(
        IAppStoragePaths storagePaths,
        string flagName,
        CancellationToken cancellationToken)
    {
        if (!StudioSettings.Default.TryAcceptLicense(flagName, out _))
        {
            return false;
        }

        await PersistAcceptanceAsync(
            storagePaths,
            settings => settings.IsLicenseAccepted(flagName),
            settings => settings.TryAcceptLicense(flagName, out StudioSettings accepted) ? accepted : settings,
            cancellationToken).ConfigureAwait(false);
        return true;
    }

    private static async Task PersistAcceptanceAsync(
        IAppStoragePaths storagePaths,
        Func<StudioSettings, bool> isAccepted,
        Func<StudioSettings, StudioSettings> markAccepted,
        CancellationToken cancellationToken)
    {
        ArgumentNullException.ThrowIfNull(storagePaths);
        JsonStudioSettingsService disk = CreateDiskStore(storagePaths);
        StudioSettings current = await disk.LoadAsync(cancellationToken).ConfigureAwait(false);
        if (isAccepted(current))
        {
            return;
        }

        await disk.UpdateAsync(
            settings => isAccepted(settings) ? settings : markAccepted(settings),
            cancellationToken).ConfigureAwait(false);
    }

    private static JsonStudioSettingsService CreateDiskStore(IAppStoragePaths storagePaths) =>
        new(storagePaths);
}
