using Trackdub.Composition.Components;
using Trackdub.Composition.Runtime;
using Trackdub.Contracts;
using Trackdub.Domain;
using Trackdub.Infrastructure.Components;
using Trackdub.Infrastructure.Components.NvidiaAfx;
using Trackdub.Inference.Runtime.ModelManifest;

namespace Trackdub.Composition.Tests;

public sealed class ComponentPackageOrchestratorTests
{
    private static CancellationToken Ct => TestContext.Current.CancellationToken;

    [Fact]
    public async Task LipSync_with_published_pins_downloads_and_ends_installed()
    {
        using var harness = ComponentPackageHarness.Create();
        await harness.AcceptLipSyncLicenseAsync();
        var changes = new List<ModelStateChange>();
        using IDisposable subscription = harness.Orchestrator.StateChanges.Subscribe(new ListObserver(changes));

        ModelDownloadResult result = await harness.Orchestrator.DownloadAsync(
            ComponentPackageHarness.LipSyncAlias, cancellationToken: Ct);

        Assert.True(result.Success, result.FailureReason);
        Assert.Equal(ModelCacheState.Installed, result.NewState);
        Assert.Equal(ComponentPackageHarness.LipSyncModelId, result.ModelId);
        Assert.True(harness.Store.IsInstalled("maxine-arsdk-lipsync"));
        string root = harness.Store.GetComponentDirectory("maxine-arsdk-lipsync");
        Assert.True(File.Exists(Path.Join(root, "bin", "libs.txt")));
        Assert.True(File.Exists(Path.Join(root, "bin", "models", "m.bin")));
        Assert.Equal(
            ["https://downloads.test/libs-linux-x64.zip", "https://downloads.test/models-linux-x64-sm86.zip"],
            harness.Http.Requested);
        Assert.Equal(0, harness.ModelDownloader.Calls);
        Assert.Empty(await harness.CacheStore.LoadAsync(Ct));
        Assert.Contains(changes, c => c.PreviousState == ModelCacheState.Missing && c.NewState == ModelCacheState.Downloading);
        Assert.Contains(changes, c => c.PreviousState == ModelCacheState.Downloading && c.NewState == ModelCacheState.Installed);

        ModelInventoryEntry entry = (await harness.Inventory.GetByModelIdAsync(ComponentPackageHarness.LipSyncModelId, Ct))!;
        Assert.Equal(ModelCacheState.Installed, entry.State);
        ModelVerificationResult verified = await harness.Orchestrator.VerifyAsync(ComponentPackageHarness.LipSyncModelId, Ct);
        Assert.True(verified.HashMatch);
    }

    [Fact]
    public async Task LipSync_with_placeholder_pins_refuses_honestly_with_no_network()
    {
        using var harness = ComponentPackageHarness.Create(publishedPins: false);
        await harness.AcceptLipSyncLicenseAsync();

        ModelDownloadResult result = await harness.Orchestrator.DownloadAsync(
            ComponentPackageHarness.LipSyncAlias, cancellationToken: Ct);

        Assert.False(result.Success);
        Assert.Equal(ModelCacheState.Missing, result.NewState);
        Assert.Contains("not yet published", result.FailureReason, StringComparison.Ordinal);
        Assert.Empty(harness.Http.Requested);
        Assert.False(harness.Store.IsInstalled("maxine-arsdk-lipsync"));
    }

    [Fact]
    public async Task Offline_mode_refuses_before_any_network()
    {
        using var harness = ComponentPackageHarness.Create();
        await harness.AcceptLipSyncLicenseAsync();
        await harness.Settings.SaveAsync(harness.Settings.CurrentSettings with { OfflineMode = true }, Ct);

        ModelDownloadResult result = await harness.Orchestrator.DownloadAsync(
            ComponentPackageHarness.LipSyncModelId, cancellationToken: Ct);

        Assert.False(result.Success);
        Assert.Contains("Offline mode prevents downloading model files", result.FailureReason, StringComparison.Ordinal);
        Assert.Empty(harness.Http.Requested);
    }

    [Fact]
    public async Task Missing_license_acceptance_refuses_before_any_network_and_names_the_cli_flag()
    {
        using var harness = ComponentPackageHarness.Create();

        ModelDownloadResult result = await harness.Orchestrator.DownloadAsync(
            ComponentPackageHarness.LipSyncAlias, cancellationToken: Ct);

        Assert.False(result.Success);
        Assert.Contains("--accept-license", result.FailureReason, StringComparison.Ordinal);
        Assert.Contains("trackdub models download nvidia-maxine-lipsync", result.FailureReason, StringComparison.Ordinal);
        Assert.Empty(harness.Http.Requested);
        Assert.False(harness.Store.IsInstalled("maxine-arsdk-lipsync"));
    }

    [Fact]
    public async Task No_package_for_the_detected_gpu_refuses_with_the_available_sms_and_no_network()
    {
        using var harness = ComponentPackageHarness.Create(sms: [120]);
        await harness.AcceptLipSyncLicenseAsync();

        ModelDownloadResult result = await harness.Orchestrator.DownloadAsync(
            ComponentPackageHarness.LipSyncAlias, cancellationToken: Ct);

        Assert.False(result.Success);
        Assert.Contains("120", result.FailureReason, StringComparison.Ordinal);
        Assert.Contains("75, 86", result.FailureReason, StringComparison.Ordinal);
        Assert.Empty(harness.Http.Requested);
    }

    [Fact]
    public async Task Hash_mismatch_fails_and_leaves_nothing_installed()
    {
        using var harness = ComponentPackageHarness.Create();
        await harness.AcceptLipSyncLicenseAsync();
        harness.Http.Map["https://downloads.test/models-linux-x64-sm86.zip"] = [.. harness.ModelsZip, 0];

        ModelDownloadResult result = await harness.Orchestrator.DownloadAsync(
            ComponentPackageHarness.LipSyncAlias, cancellationToken: Ct);

        Assert.False(result.Success);
        Assert.Equal(ModelCacheState.Missing, result.NewState);
        Assert.False(harness.Store.IsInstalled("maxine-arsdk-lipsync"));
    }

    [Fact]
    public async Task Uninstall_removes_the_component()
    {
        using var harness = ComponentPackageHarness.Create();
        await harness.AcceptLipSyncLicenseAsync();
        await harness.Orchestrator.DownloadAsync(ComponentPackageHarness.LipSyncAlias, cancellationToken: Ct);
        Assert.True(harness.Store.IsInstalled("maxine-arsdk-lipsync"));
        var changes = new List<ModelStateChange>();
        using IDisposable subscription = harness.Orchestrator.StateChanges.Subscribe(new ListObserver(changes));

        bool uninstalled = await harness.Orchestrator.UninstallAsync(ComponentPackageHarness.LipSyncModelId, Ct);

        Assert.True(uninstalled);
        Assert.False(harness.Store.IsInstalled("maxine-arsdk-lipsync"));
        Assert.False(Directory.Exists(harness.Store.GetComponentDirectory("maxine-arsdk-lipsync")));
        Assert.Contains(changes, c => c.PreviousState == ModelCacheState.Installed && c.NewState == ModelCacheState.Missing);
    }

    [Fact]
    public async Task Studio_voice_installs_through_the_AFX_installer_and_leaves_its_manifest_untouched()
    {
        using var harness = ComponentPackageHarness.Create();
        byte[] manifestBefore = await File.ReadAllBytesAsync(harness.AfxManifestPath, Ct);
        await harness.Settings.SaveAsync(
            harness.Settings.CurrentSettings with { NvidiaAfxLicenseAccepted = true }, Ct);

        ModelDownloadResult result = await harness.Orchestrator.DownloadAsync(
            ComponentPackageHarness.StudioVoiceAlias, cancellationToken: Ct);

        Assert.True(result.Success, result.FailureReason);
        Assert.Equal(["https://downloads.test/afx.zip"], harness.Http.Requested);
        Assert.True(harness.Store.IsInstalled(NvidiaAfxRuntimeDownloader.ComponentId));
        Assert.True(NvidiaAfxRuntimeLayout.HasNativeLibrary(harness.Store.GetComponentDirectory(NvidiaAfxRuntimeDownloader.ComponentId)));
        Assert.Equal(manifestBefore, await File.ReadAllBytesAsync(harness.AfxManifestPath, Ct));
        Assert.False(File.Exists(Path.Join(
            harness.Store.GetComponentDirectory(NvidiaAfxRuntimeDownloader.ComponentId),
            ComponentPackageDownloader.SidecarFileName)));
    }

    [Fact]
    public async Task Studio_voice_missing_a_model_reads_corrupt_and_a_download_reinstalls_it()
    {
        using var harness = ComponentPackageHarness.Create();
        await harness.Settings.SaveAsync(
            harness.Settings.CurrentSettings with { NvidiaAfxLicenseAccepted = true }, Ct);
        Assert.True((await harness.Orchestrator.DownloadAsync(ComponentPackageHarness.StudioVoiceAlias, cancellationToken: Ct)).Success);
        string model = Path.Join(
            harness.Store.GetComponentDirectory(NvidiaAfxRuntimeDownloader.ComponentId),
            ComponentPackageHarness.AfxModelRelativePath);
        File.Delete(model);

        ModelVerificationResult verified = await harness.Orchestrator.VerifyAsync(ComponentPackageHarness.StudioVoiceModelId, Ct);
        ModelInventoryEntry entry = (await harness.Inventory.GetByModelIdAsync(ComponentPackageHarness.StudioVoiceModelId, Ct))!;
        ModelDownloadResult repaired = await harness.Orchestrator.DownloadAsync(
            ComponentPackageHarness.StudioVoiceAlias, cancellationToken: Ct);

        Assert.False(verified.HashMatch);
        Assert.Equal(ModelCacheState.Corrupt, entry.State);
        Assert.Contains("denoiser_48k.nvam", entry.FailureReason, StringComparison.Ordinal);
        Assert.True(repaired.Success, repaired.FailureReason);
        Assert.Equal(2, harness.Http.Requested.Count);
        Assert.True(File.Exists(model));
    }

    [Fact]
    public async Task LipSync_installed_for_another_gpu_reads_corrupt_and_a_download_installs_this_gpus_models()
    {
        using var harness = ComponentPackageHarness.Create(sms: [86]);
        await harness.AcceptLipSyncLicenseAsync();
        Assert.True((await harness.Orchestrator.DownloadAsync(ComponentPackageHarness.LipSyncAlias, cancellationToken: Ct)).Success);

        (ComponentPackageService service, ModelDownloadOrchestrator orchestrator) = harness.WithGpu(75);
        BundledModelManifestEntry lipSync = harness.Entry(ComponentPackageHarness.LipSyncModelId);
        ComponentPackageInspection before = service.Inspect(lipSync);
        ModelDownloadResult result = await orchestrator.DownloadAsync(ComponentPackageHarness.LipSyncAlias, cancellationToken: Ct);
        ComponentPackageInspection after = service.Inspect(lipSync);

        Assert.Equal(ModelCacheState.Corrupt, before.State);
        Assert.Contains("models-linux-x64-sm86", before.Reason, StringComparison.Ordinal);
        Assert.Contains("models-linux-x64-sm75", before.Reason, StringComparison.Ordinal);
        Assert.True(result.Success, result.FailureReason);
        Assert.Equal("https://downloads.test/models-linux-x64-sm75.zip", harness.Http.Requested[^1]);
        Assert.Equal(ModelCacheState.Installed, after.State);
        Assert.Equal(ModelCacheState.Corrupt, harness.Service.Inspect(lipSync).State);
    }

    [Theory]
    [InlineData(ComponentPackageHarness.LipSyncAlias)]
    [InlineData(ComponentPackageHarness.StudioVoiceAlias)]
    public async Task A_variant_request_for_a_component_package_is_refused_with_no_network(string alias)
    {
        using var harness = ComponentPackageHarness.Create();
        await harness.AcceptLipSyncLicenseAsync();
        await harness.Settings.SaveAsync(
            harness.Settings.CurrentSettings with { NvidiaAfxLicenseAccepted = true }, Ct);

        ModelDownloadResult result = await harness.Orchestrator.DownloadAsync(alias, "fp16", null, Ct);

        Assert.False(result.Success);
        Assert.Contains("has no variant 'fp16'", result.FailureReason, StringComparison.Ordinal);
        Assert.Empty(harness.Http.Requested);
        Assert.False(harness.Store.IsInstalled("maxine-arsdk-lipsync"));
        Assert.False(harness.Store.IsInstalled(NvidiaAfxRuntimeDownloader.ComponentId));
    }

    [Fact]
    public async Task Studio_voice_without_license_refuses_with_no_network()
    {
        using var harness = ComponentPackageHarness.Create();

        ModelDownloadResult result = await harness.Orchestrator.DownloadAsync(
            ComponentPackageHarness.StudioVoiceAlias, cancellationToken: Ct);

        Assert.False(result.Success);
        Assert.Contains("--accept-license", result.FailureReason, StringComparison.Ordinal);
        Assert.Empty(harness.Http.Requested);
    }

    [Fact]
    public async Task Studio_voice_with_unpublished_AFX_package_refuses_with_the_installer_reason()
    {
        using var harness = ComponentPackageHarness.Create(afxPublished: false);
        await harness.Settings.SaveAsync(
            harness.Settings.CurrentSettings with { NvidiaAfxLicenseAccepted = true }, Ct);

        ModelDownloadResult result = await harness.Orchestrator.DownloadAsync(
            ComponentPackageHarness.StudioVoiceAlias, cancellationToken: Ct);

        Assert.False(result.Success);
        Assert.False(string.IsNullOrWhiteSpace(result.FailureReason));
        Assert.Empty(harness.Http.Requested);
    }

    [Fact]
    public async Task Studio_voice_legacy_install_without_a_sidecar_reads_installed()
    {
        using var harness = ComponentPackageHarness.Create();
        string directory = harness.Store.EnsureComponentDirectory(NvidiaAfxRuntimeDownloader.ComponentId);
        await File.WriteAllTextAsync(
            Path.Join(directory, NvidiaAfxRuntimeLayout.NativeLibraryFileNames[0]), "dll", Ct);
        Directory.CreateDirectory(Path.Join(directory, "models"));
        await File.WriteAllTextAsync(Path.Join(directory, ComponentPackageHarness.AfxModelRelativePath), "model", Ct);
        harness.Store.MarkInstalled(NvidiaAfxRuntimeDownloader.ComponentId);

        ComponentPackageInspection inspection = harness.Service.Inspect(harness.Entry(ComponentPackageHarness.StudioVoiceModelId));
        ModelDownloadResult download = await harness.Orchestrator.DownloadAsync(
            ComponentPackageHarness.StudioVoiceModelId, cancellationToken: Ct);

        Assert.Equal(ModelCacheState.Installed, inspection.State);
        Assert.True(download.Success);
        Assert.Empty(harness.Http.Requested);
    }

    [Fact]
    public void The_shipped_catalog_lists_both_entries_and_refuses_lipsync_download_while_pins_are_placeholders()
    {
        Assert.True(BundledModelManifestRegistry.TryLoadDefault(out BundledModelManifestRegistry? registry, out string? error), error);
        BundledModelManifestEntry lipSync = registry!.Entries.Single(e => e.ModelId == ComponentPackageHarness.LipSyncModelId);
        BundledModelManifestEntry studioVoice = registry.Entries.Single(e => e.ModelId == ComponentPackageHarness.StudioVoiceModelId);

        Assert.Equal("variant-archives", lipSync.ComponentPackage!.Installer);
        Assert.Equal(15, lipSync.ComponentPackage.Packages.Count);
        Assert.Equal("MaxineLipSyncLicenseAccepted", lipSync.ComponentPackage.LicenseSetting);
        Assert.Contains("nvidia-maxine-lipsync", lipSync.Aliases);
        Assert.Contains("maxine-lipsync", lipSync.Aliases);
        Assert.Equal("nvidia-afx-runtime", studioVoice.ComponentPackage!.Installer);
        Assert.Contains("nvidia-afx-studio-voice", studioVoice.Aliases);
        Assert.True(lipSync.CommercialUseVerified);

        foreach (HostPlatform host in new[] { new HostPlatform("windows", "x64"), new HostPlatform("linux", "x64") })
        {
            ComponentPackageResolution resolution = ComponentPackageResolver.Resolve(lipSync.ComponentPackage.Packages, host, [86]);
            Assert.True(resolution.IsSuccess);
            ComponentPackageFile blocked = resolution.Packages.First(p => !ComponentPackageGates.IsDownloadable(p));
            Assert.Equal(ComponentPackageGates.NotPublishedReason, ComponentPackageGates.DescribeBlocker(blocked));
        }
    }

    private sealed class ListObserver(List<ModelStateChange> changes) : IObserver<ModelStateChange>
    {
        public void OnCompleted() { }

        public void OnError(Exception error) { }

        public void OnNext(ModelStateChange value) => changes.Add(value);
    }
}
