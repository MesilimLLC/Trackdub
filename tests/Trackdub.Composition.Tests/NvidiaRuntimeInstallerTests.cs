using Microsoft.Extensions.DependencyInjection;
using Trackdub.Application.Runtime;
using Trackdub.Composition.Headless;
using Trackdub.Composition.NvidiaRuntime;
using Trackdub.Contracts;
using Trackdub.Contracts.ApplicationContracts;
using Trackdub.Infrastructure.Settings;
using Trackdub.TestDoubles;

namespace Trackdub.Composition.Tests;

public sealed class NvidiaRuntimeInstallerTests
{
    private static readonly TensorRtRtxCudaVariantResolution Cu13 =
        new("cu13", 13, "NVIDIA driver supports CUDA 13.0; selected cu13.");

    [Fact]
    public Task Refuses_on_non_windows() =>
        AssertRefusedAsync(parts => CreateAsync(parts, isWindows: () => false), "Windows");

    [Fact]
    public Task Refuses_without_license() =>
        AssertRefusedAsync(parts => CreateAsync(parts, licenseAccepted: false), "--accept-license");

    [Fact]
    public Task Refuses_on_a_cuda_12_driver() =>
        AssertRefusedAsync(
            parts => CreateAsync(
                parts,
                resolution: new TensorRtRtxCudaVariantResolution("cu12", 12, "NVIDIA driver supports CUDA 12.8; selected cu12.")),
            "CUDA 12.8",
            "CUDA 13",
            "update the NVIDIA driver");

    [Fact]
    public Task Refuses_when_cu12_is_forced_without_a_driver_reading() =>
        AssertRefusedAsync(
            parts => CreateAsync(
                parts,
                resolution: new TensorRtRtxCudaVariantResolution("cu12", null, "Variant forced to cu12 by TRACKDUB_TRT_RTX_CUDA_VARIANT.")),
            "forced to cu12",
            "CUDA 13",
            "unset " + TensorRtRtxCudaVariantResolver.OverrideEnvironmentVariable);

    [Fact]
    public async Task Forced_cu12_refusal_does_not_blame_the_driver()
    {
        var parts = new FakeParts(3);
        NvidiaRuntimeInstaller installer = await CreateAsync(
            parts,
            resolution: new TensorRtRtxCudaVariantResolution("cu12", null, "Variant forced to cu12 by TRACKDUB_TRT_RTX_CUDA_VARIANT."));

        NvidiaRuntimeInstallResult result = await installer.EnsureInstalledAsync(new Progress<string>(), TestContext.Current.CancellationToken);

        Assert.DoesNotContain("update the NVIDIA driver", result.FailureDetail, StringComparison.Ordinal);
    }

    [Fact]
    public async Task Status_on_non_windows_does_not_mention_install()
    {
        NvidiaRuntimeInstaller installer = await CreateAsync(new FakeParts(3), isWindows: () => false);

        NvidiaRuntimeStatus status = installer.GetStatus();

        Assert.False(status.IsSupported);
        Assert.Contains("Windows", status.Detail, StringComparison.Ordinal);
        Assert.DoesNotContain("install", status.Detail, StringComparison.OrdinalIgnoreCase);
    }

    [Fact]
    public async Task Reports_the_cuda_assumption_when_the_driver_is_unknown()
    {
        var parts = new FakeParts(3);
        var resolution = new TensorRtRtxCudaVariantResolution(
            "cu13", null, "NVIDIA driver CUDA version could not be queried; assuming cu13. Set an override to change it.");
        NvidiaRuntimeInstaller installer = await CreateAsync(parts, resolution: resolution);
        var progress = new RecordingProgress();

        NvidiaRuntimeInstallResult result = await installer.EnsureInstalledAsync(progress, TestContext.Current.CancellationToken);

        Assert.True(result.Succeeded);
        Assert.Contains(resolution.Detail, progress.Messages);
    }

    [Fact]
    public async Task Installs_parts_in_order_and_skips_installed_ones()
    {
        var parts = new FakeParts(3);
        parts.MarkInstalled(0);
        NvidiaRuntimeInstaller installer = await CreateAsync(parts);

        NvidiaRuntimeInstallResult result = await installer.EnsureInstalledAsync(new Progress<string>(), TestContext.Current.CancellationToken);

        Assert.True(result.Succeeded);
        Assert.Equal([(1, true), (2, true)], parts.Calls);
    }

    [Fact]
    public async Task Later_failure_keeps_earlier_parts_and_reports_the_part()
    {
        var parts = new FakeParts(3);
        parts.FailWith(1, new InvalidDataException("SHA-256 mismatch for x"));
        NvidiaRuntimeInstaller installer = await CreateAsync(parts);

        NvidiaRuntimeInstallResult result = await installer.EnsureInstalledAsync(new Progress<string>(), TestContext.Current.CancellationToken);

        Assert.False(result.Succeeded);
        Assert.Contains("cuDNN", result.FailureDetail, StringComparison.Ordinal);
        Assert.Contains("SHA-256 mismatch", result.FailureDetail, StringComparison.Ordinal);
        Assert.Equal([(0, true), (1, true)], parts.Calls);
    }

    [Fact]
    public async Task Cancellation_propagates()
    {
        var parts = new FakeParts(3);
        parts.FailWith(0, new OperationCanceledException());
        NvidiaRuntimeInstaller installer = await CreateAsync(parts);

        await Assert.ThrowsAnyAsync<OperationCanceledException>(
            () => installer.EnsureInstalledAsync(new Progress<string>(), TestContext.Current.CancellationToken));
    }

    [Fact]
    public async Task Headless_acceptance_lets_the_same_process_install()
    {
        string root = Path.Join(Path.GetTempPath(), "TrackdubTests", "nv-accept-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(root);
        try
        {
            var paths = new TrackdubStoragePaths(
                new TrackdubStorageOptions(root, root, SharedAssetRoot: null, IsPortable: false));
            var settings = new InMemoryStudioSettingsService(
                new HeadlessTrackdubOptions { ModelDirectory = root },
                StudioSettings.Default,
                _ => null);
            var parts = new FakeParts(3);
            var installer = new NvidiaRuntimeInstaller(settings, () => true, () => Cu13, parts.Parts);

            await HeadlessPersistedEpLicenses.AcceptNvidiaRuntimeLicenseAsync(
                settings,
                paths,
                TestContext.Current.CancellationToken);
            NvidiaRuntimeInstallResult result = await installer.EnsureInstalledAsync(
                new Progress<string>(),
                TestContext.Current.CancellationToken);

            Assert.True(result.Succeeded, result.FailureDetail);
            Assert.Equal([(0, true), (1, true), (2, true)], parts.Calls);
            Assert.True(HeadlessPersistedEpLicenses.Load(paths).NvidiaRuntimeLicenseAccepted);
        }
        finally
        {
            Directory.Delete(root, recursive: true);
        }
    }

    [Fact]
    public void Registered_in_composition()
    {
        var services = new ServiceCollection();
        services.AddSingleton<IStudioSettingsService>(new FakeStudioSettingsService());
        services.AddTrackdub();
        using ServiceProvider provider = services.BuildServiceProvider(new ServiceProviderOptions
        {
            ValidateOnBuild = true,
            ValidateScopes = true
        });

        Assert.NotNull(provider.GetRequiredService<INvidiaRuntimeInstaller>());
    }

    private static async Task AssertRefusedAsync(
        Func<FakeParts, Task<NvidiaRuntimeInstaller>> createInstaller,
        params string[] expectedFragments)
    {
        var parts = new FakeParts(3);
        NvidiaRuntimeInstaller installer = await createInstaller(parts);

        NvidiaRuntimeInstallResult result = await installer.EnsureInstalledAsync(new Progress<string>(), TestContext.Current.CancellationToken);

        Assert.False(result.Succeeded);
        Assert.All(expectedFragments, fragment => Assert.Contains(fragment, result.FailureDetail, StringComparison.Ordinal));
        Assert.Empty(parts.Calls);
    }

    private static async Task<NvidiaRuntimeInstaller> CreateAsync(
        FakeParts parts,
        bool licenseAccepted = true,
        Func<bool>? isWindows = null,
        TensorRtRtxCudaVariantResolution? resolution = null)
    {
        var settings = new FakeStudioSettingsService();
        await settings.SaveAsync(
            StudioSettings.Default with { NvidiaRuntimeLicenseAccepted = licenseAccepted },
            CancellationToken.None);
        TensorRtRtxCudaVariantResolution resolved = resolution ?? Cu13;
        return new NvidiaRuntimeInstaller(
            settings,
            isWindows ?? (() => true),
            () => resolved,
            parts.Parts);
    }

    private sealed class RecordingProgress : IProgress<string>
    {
        public List<string> Messages { get; } = [];

        public void Report(string value) => Messages.Add(value);
    }

    private sealed class FakeParts
    {
        private static readonly string[] Names = ["CUDA runtime", "cuDNN", "TensorRT"];
        private readonly bool[] installed;
        private readonly Exception?[] failures;

        public FakeParts(int count)
        {
            installed = new bool[count];
            failures = new Exception?[count];
            Parts = Enumerable.Range(0, count).Select(CreatePart).ToList();
        }

        public List<NvidiaRuntimePart> Parts { get; }

        public List<(int Index, bool LicenseAccepted)> Calls { get; } = [];

        public void MarkInstalled(int index) => installed[index] = true;

        public void FailWith(int index, Exception exception) => failures[index] = exception;

        private NvidiaRuntimePart CreatePart(int index) =>
            new(
                Names[index],
                () => installed[index],
                (licenseAccepted, _, _) =>
                {
                    Calls.Add((index, licenseAccepted));
                    return failures[index] is { } failure
                        ? Task.FromException<string>(failure)
                        : Task.FromResult(@"C:\fake\" + Names[index]);
                });
    }
}
