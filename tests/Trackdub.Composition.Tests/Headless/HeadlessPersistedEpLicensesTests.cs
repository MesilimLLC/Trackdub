using Trackdub.Composition.Headless;
using Trackdub.Contracts;
using Trackdub.Contracts.Diagnostics;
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

    [Fact]
    public async Task Headless_settings_preserve_and_publish_saved_inference_tuning()
    {
        var persisted = StudioSettings.Default with
        {
            WarmEnginesAfterModelInstall = false,
            UseEcoQos = true,
            CpuInferenceMaxConcurrency = 4,
            EnableCpuMemoryArena = false,
            EnableTensorRtRtxCudaGraphs = true,
        };
        var options = new HeadlessTrackdubOptions
        {
            ModelDirectory = _root,
            ModelCacheDirectory = _root,
        };

        try
        {
            var service = new InMemoryStudioSettingsService(options, persisted);
            StudioSettings loaded = await service.LoadAsync(TestContext.Current.CancellationToken);

            Assert.Equal(InferenceTuningValues.From(persisted), InferenceTuning.Current);
            Assert.False(loaded.WarmEnginesAfterModelInstall);
            Assert.True(loaded.UseEcoQos);
            Assert.Equal(4, loaded.CpuInferenceMaxConcurrency);
            Assert.False(loaded.EnableCpuMemoryArena);
            Assert.True(loaded.EnableTensorRtRtxCudaGraphs);
        }
        finally
        {
            InferenceTuning.Reset();
        }
    }
}
