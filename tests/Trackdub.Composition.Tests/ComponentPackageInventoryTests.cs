using System.Text.Json;
using Trackdub.Contracts;
using Trackdub.Composition.LipSynthesis;
using Trackdub.Domain;
using Trackdub.Infrastructure.Components;
using Trackdub.Media.LipSynthesis.NvidiaMaxine;

namespace Trackdub.Composition.Tests;

public sealed class ComponentPackageInventoryTests
{
    private static CancellationToken Ct => TestContext.Current.CancellationToken;

    private static async Task<ModelInventoryEntry> LipSyncAsync(ComponentPackageHarness harness) =>
        (await harness.Inventory.GetByModelIdAsync(ComponentPackageHarness.LipSyncModelId, Ct))!;

    [Fact]
    public async Task Missing_with_published_pins_is_downloadable_and_flagged_as_a_component_package()
    {
        using var harness = ComponentPackageHarness.Create();

        ModelInventoryEntry entry = await LipSyncAsync(harness);

        Assert.Equal(ModelCacheState.Missing, entry.State);
        Assert.True(entry.CanAutoDownload);
        Assert.Null(entry.FailureReason);
        Assert.True(entry.IsComponentPackage);
        Assert.Equal("MaxineLipSyncLicenseAccepted", entry.LicenseAcceptanceSetting);
        Assert.Contains("nvidia-maxine-lipsync", entry.Aliases);
        Assert.True(entry.CommercialClearance);
    }

    [Fact]
    public async Task Missing_with_placeholder_pins_is_not_downloadable_and_says_why()
    {
        using var harness = ComponentPackageHarness.Create(publishedPins: false);

        ModelInventoryEntry entry = await LipSyncAsync(harness);

        Assert.Equal(ModelCacheState.Missing, entry.State);
        Assert.False(entry.CanAutoDownload);
        Assert.Contains("not yet published", entry.FailureReason, StringComparison.Ordinal);
    }

    [Fact]
    public async Task Installed_reads_installed_after_a_real_install()
    {
        using var harness = ComponentPackageHarness.Create();
        await harness.AcceptLipSyncLicenseAsync();
        await harness.Orchestrator.DownloadAsync(ComponentPackageHarness.LipSyncModelId, cancellationToken: Ct);

        ModelInventoryEntry entry = await LipSyncAsync(harness);

        Assert.Equal(ModelCacheState.Installed, entry.State);
        Assert.Null(entry.FailureReason);
        Assert.Equal(harness.Store.GetComponentDirectory("maxine-arsdk-lipsync"), entry.ModelRootPath);
    }

    [Fact]
    public async Task Corrupt_when_a_required_path_is_missing()
    {
        using var harness = ComponentPackageHarness.Create();
        await harness.AcceptLipSyncLicenseAsync();
        await harness.Orchestrator.DownloadAsync(ComponentPackageHarness.LipSyncModelId, cancellationToken: Ct);
        Directory.Delete(Path.Join(harness.Store.GetComponentDirectory("maxine-arsdk-lipsync"), "bin", "models"), recursive: true);

        ModelInventoryEntry entry = await LipSyncAsync(harness);
        ModelVerificationResult verified = await harness.Orchestrator.VerifyAsync(ComponentPackageHarness.LipSyncModelId, Ct);

        Assert.Equal(ModelCacheState.Corrupt, entry.State);
        Assert.Contains("bin/models", entry.FailureReason, StringComparison.Ordinal);
        Assert.False(verified.HashMatch);
    }

    [Fact]
    public async Task Corrupt_when_the_installed_hash_differs_from_the_catalog()
    {
        using var harness = ComponentPackageHarness.Create();
        await harness.AcceptLipSyncLicenseAsync();
        await harness.Orchestrator.DownloadAsync(ComponentPackageHarness.LipSyncModelId, cancellationToken: Ct);
        string sidecarPath = Path.Join(
            harness.Store.GetComponentDirectory("maxine-arsdk-lipsync"), ComponentPackageDownloader.SidecarFileName);
        string json = await File.ReadAllTextAsync(sidecarPath, Ct);
        using JsonDocument document = JsonDocument.Parse(json);
        string firstSha = document.RootElement.GetProperty("Packages")[0].GetProperty("Sha256").GetString()!;
        await File.WriteAllTextAsync(sidecarPath, json.Replace(firstSha, new string('b', 64), StringComparison.Ordinal), Ct);

        ModelInventoryEntry entry = await LipSyncAsync(harness);

        Assert.Equal(ModelCacheState.Corrupt, entry.State);
        Assert.Contains("does not match the catalog", entry.FailureReason, StringComparison.Ordinal);
    }

    [Fact]
    public async Task Corrupt_when_the_install_record_is_missing()
    {
        using var harness = ComponentPackageHarness.Create();
        string directory = harness.Store.EnsureComponentDirectory("maxine-arsdk-lipsync");
        await File.WriteAllTextAsync(Path.Join(directory, "stray.txt"), "x", Ct);
        harness.Store.MarkInstalled("maxine-arsdk-lipsync");

        ModelInventoryEntry entry = await LipSyncAsync(harness);

        Assert.Equal(ModelCacheState.Corrupt, entry.State);
    }

    [Fact]
    public async Task No_package_for_the_detected_gpu_is_not_downloadable()
    {
        using var harness = ComponentPackageHarness.Create(sms: [120]);

        ModelInventoryEntry entry = await LipSyncAsync(harness);

        Assert.False(entry.CanAutoDownload);
        Assert.Contains("120", entry.FailureReason, StringComparison.Ordinal);
    }

    [Fact]
    public async Task No_nvidia_gpu_detected_is_not_downloadable()
    {
        using var harness = ComponentPackageHarness.Create(sms: []);

        ModelInventoryEntry entry = await LipSyncAsync(harness);

        Assert.False(entry.CanAutoDownload);
        Assert.Contains("No NVIDIA GPU", entry.FailureReason, StringComparison.Ordinal);
    }

    [Fact]
    public async Task Unsupported_operating_system_is_not_downloadable()
    {
        using var harness = ComponentPackageHarness.Create(host: new HostPlatform("macos", "arm64"));

        ModelInventoryEntry entry = await LipSyncAsync(harness);

        Assert.False(entry.CanAutoDownload);
        Assert.Contains("operating system", entry.FailureReason, StringComparison.Ordinal);
    }

    [Fact]
    public async Task Inventory_lists_both_component_entries_without_touching_the_file_cache()
    {
        using var harness = ComponentPackageHarness.Create();

        IReadOnlyList<ModelInventoryEntry> all = await harness.Inventory.GetAllAsync(Ct);

        Assert.All(all, entry => Assert.True(entry.IsComponentPackage));
        Assert.Equal(
            [ComponentPackageHarness.StudioVoiceModelId, ComponentPackageHarness.LipSyncModelId],
            all.Select(entry => entry.ModelId).Order(StringComparer.Ordinal));
        ModelInventoryEntry studio = all.Single(entry => entry.ModelId == ComponentPackageHarness.StudioVoiceModelId);
        Assert.Equal("NvidiaAfxLicenseAccepted", studio.LicenseAcceptanceSetting);
        Assert.True(studio.CanAutoDownload);
        Assert.Empty(await harness.CacheStore.LoadAsync(Ct));
    }

    [Fact]
    public void ResolveMaxineOptions_prefers_settings_then_environment_then_the_installed_component()
    {
        string root = Path.Join(Path.GetTempPath(), $"trackdub-mx-{Guid.NewGuid():N}");
        try
        {
            string installed = Path.Join(root, "installed");
            Directory.CreateDirectory(Trackdub.Media.LipSynthesis.NvidiaMaxine.NvidiaMaxineArSdkLayout.ModelDirectory(installed, OperatingSystem.IsWindows()));
            string host = Path.Join(installed, OperatingSystem.IsWindows() ? "trackdub-maxine-lipsync-host.exe" : "trackdub-maxine-lipsync-host");
            File.WriteAllText(host, "exe");

            NvidiaMaxineLipSyncOptions fallbackOnly = NvidiaMaxineLipSyncOptions.Resolve(
                null, null, null, static _ => null, installed, host);
            Assert.Equal(installed, fallbackOnly.ArSdkRoot);
            Assert.Equal(host, fallbackOnly.HostExecutablePath);

            NvidiaMaxineLipSyncOptions envWins = NvidiaMaxineLipSyncOptions.Resolve(
                null, null, null,
                name => name == NvidiaMaxineLipSyncOptions.ArSdkRootEnvironmentVariable ? "/env/root" : null,
                installed, host);
            Assert.Equal("/env/root", envWins.ArSdkRoot);
            Assert.Equal(host, envWins.HostExecutablePath);

            NvidiaMaxineLipSyncOptions settingsWin = NvidiaMaxineLipSyncOptions.Resolve(
                "/settings/host", "/settings/root", null,
                static _ => "/env/value", installed, host);
            Assert.Equal("/settings/root", settingsWin.ArSdkRoot);
            Assert.Equal("/settings/host", settingsWin.HostExecutablePath);
        }
        finally
        {
            if (Directory.Exists(root))
            {
                Directory.Delete(root, recursive: true);
            }
        }
    }

    [Fact]
    public void ResolveMaxineOptions_uses_the_component_store_when_settings_and_environment_are_empty()
    {
        Assert.SkipWhen(
            !string.IsNullOrWhiteSpace(Environment.GetEnvironmentVariable(NvidiaMaxineLipSyncOptions.ArSdkRootEnvironmentVariable)),
            "TRACKDUB_MAXINE_ARSDK_ROOT is set on this machine.");
        string root = Path.Join(Path.GetTempPath(), $"trackdub-mx-{Guid.NewGuid():N}");
        try
        {
            var store = new ComponentStore(root, new QuietLogger());
            string installed = store.EnsureComponentDirectory("maxine-arsdk-lipsync");
            Directory.CreateDirectory(Trackdub.Media.LipSynthesis.NvidiaMaxine.NvidiaMaxineArSdkLayout.ModelDirectory(installed, OperatingSystem.IsWindows()));
            store.MarkInstalled("maxine-arsdk-lipsync");

            NvidiaMaxineLipSyncOptions options = LatentSyncLipSynthesisRegistration.ResolveMaxineOptions(
                new Trackdub.TestDoubles.FakeStudioSettingsService(), store);

            Assert.Equal(installed, options.ArSdkRoot);
        }
        finally
        {
            if (Directory.Exists(root))
            {
                Directory.Delete(root, recursive: true);
            }
        }
    }

    private sealed class QuietLogger : IApplicationLogger
    {
        public void LogDebug(string message) { }
        public void LogInformation(string message) { }
        public void LogWarning(string message, Exception? exception = null) { }
        public void LogError(string message, Exception? exception = null) { }
    }
}
