using Trackdub.Composition.Headless;
using Trackdub.Contracts;
using Trackdub.Infrastructure.Settings;

namespace Trackdub.Composition.Tests.Headless;

public sealed class HeadlessPersistedEpLicensesTests : IDisposable
{
    private readonly string _root = Path.Join(
        Path.GetTempPath(),
        "TrackdubTests",
        "ep-license-" + Guid.NewGuid().ToString("N"));

    public HeadlessPersistedEpLicensesTests()
    {
        Directory.CreateDirectory(_root);
    }

    public void Dispose()
    {
        try
        {
            if (Directory.Exists(_root))
            {
                Directory.Delete(_root, recursive: true);
            }
        }
        catch (IOException)
        {
            // Best-effort temp cleanup.
        }
        catch (UnauthorizedAccessException)
        {
            // Best-effort temp cleanup.
        }
    }

    [Fact]
    public async Task Concurrent_license_acceptances_preserve_each_other()
    {
        var paths = new TrackdubStoragePaths(
            new TrackdubStorageOptions(_root, _root, SharedAssetRoot: null, IsPortable: false));
        CancellationToken cancellationToken = TestContext.Current.CancellationToken;

        await Task.WhenAll(
            HeadlessPersistedEpLicenses.PersistNvidiaTensorRtRtxAcceptanceAsync(paths, cancellationToken),
            HeadlessPersistedEpLicenses.PersistQualcommQnnAcceptanceAsync(paths, cancellationToken),
            HeadlessPersistedEpLicenses.PersistAmdGpuAcceptanceAsync(paths, cancellationToken),
            HeadlessPersistedEpLicenses.PersistNvidiaRuntimeAcceptanceAsync(paths, cancellationToken));

        StudioSettings settings = HeadlessPersistedEpLicenses.Load(paths);
        Assert.True(settings.NvidiaTensorRtRtxLicenseAccepted);
        Assert.True(settings.QualcommQnnLicenseAccepted);
        Assert.True(settings.AmdGpuLicenseAccepted);
        Assert.True(settings.NvidiaRuntimeLicenseAccepted);
    }

    [Fact]
    public async Task PersistNvidiaLicense_survives_a_fresh_headless_load()
    {
        var paths = new TrackdubStoragePaths(
            new TrackdubStorageOptions(_root, _root, SharedAssetRoot: null, IsPortable: false));

        await HeadlessPersistedEpLicenses.PersistNvidiaTensorRtRtxAcceptanceAsync(
            paths,
            TestContext.Current.CancellationToken);

        StudioSettings reloaded = HeadlessPersistedEpLicenses.Load(paths);
        Assert.True(reloaded.NvidiaTensorRtRtxLicenseAccepted);

        var options = new HeadlessTrackdubOptions
        {
            ModelDirectory = _root,
            ModelCacheDirectory = _root,
        };
        var inMemory = new InMemoryStudioSettingsService(options, HeadlessPersistedEpLicenses.Load(options));
        StudioSettings seeded = await inMemory.LoadAsync(TestContext.Current.CancellationToken);
        Assert.True(seeded.NvidiaTensorRtRtxLicenseAccepted);
    }

    [Fact]
    public async Task Persisted_nvidia_runtime_acceptance_is_visible_to_the_headless_overlay()
    {
        var paths = new TrackdubStoragePaths(
            new TrackdubStorageOptions(_root, _root, SharedAssetRoot: null, IsPortable: false));

        await HeadlessPersistedEpLicenses.PersistNvidiaRuntimeAcceptanceAsync(
            paths,
            TestContext.Current.CancellationToken);

        StudioSettings reloaded = HeadlessPersistedEpLicenses.Load(paths);
        Assert.True(reloaded.NvidiaRuntimeLicenseAccepted);

        var options = new HeadlessTrackdubOptions
        {
            ModelDirectory = _root,
            ModelCacheDirectory = _root,
        };
        var inMemory = new InMemoryStudioSettingsService(
            options,
            HeadlessPersistedEpLicenses.Load(options),
            getEnvironmentVariable: static _ => null);
        StudioSettings seeded = await inMemory.LoadAsync(TestContext.Current.CancellationToken);
        Assert.True(seeded.NvidiaRuntimeLicenseAccepted);
        Assert.False(seeded.NvidiaTensorRtRtxLicenseAccepted);
        Assert.False(reloaded.NvidiaTensorRtRtxLicenseAccepted);
    }
}
