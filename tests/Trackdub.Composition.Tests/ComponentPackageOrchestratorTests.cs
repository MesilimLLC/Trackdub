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
    public void The_shipped_core_catalog_carries_no_vendor_component_packages()
    {
        // Vendor packages (URLs, hashes, NGC refs) ship from the host that distributes them, as a
        // manifest fragment; core keeps only the component-package contract.
        Assert.True(BundledModelManifestRegistry.TryLoadDefault(out BundledModelManifestRegistry? registry, out string? error), error);
        Assert.DoesNotContain(registry!.Entries, e => e.ModelId == ComponentPackageHarness.LipSyncModelId);
        Assert.DoesNotContain(registry.Entries, e => e.ModelId == ComponentPackageHarness.StudioVoiceModelId);
        Assert.DoesNotContain(registry.Entries, e => e.ComponentPackage is not null);
    }

    [Fact]
    public async Task LipSync_with_distribution_disabled_refuses_with_the_blocker_and_no_network()
    {
        using var harness = ComponentPackageHarness.Create(distribution: "disabled");
        await harness.AcceptLipSyncLicenseAsync();

        ComponentPackageInspection inspection = harness.Service.Inspect(harness.Entry(ComponentPackageHarness.LipSyncModelId));
        ModelDownloadResult result = await harness.Orchestrator.DownloadAsync(
            ComponentPackageHarness.LipSyncAlias, cancellationToken: Ct);

        Assert.False(inspection.Downloadable);
        Assert.Contains(ComponentPackageGates.DistributionDisabledReason, inspection.Reason, StringComparison.Ordinal);
        Assert.False(result.Success);
        Assert.Contains(ComponentPackageGates.DistributionDisabledReason, result.FailureReason, StringComparison.Ordinal);
        Assert.Empty(harness.Http.Requested);
        Assert.False(harness.Store.IsInstalled("maxine-arsdk-lipsync"));
    }

    [Fact]
    public async Task LipSync_installs_from_the_urls_a_registered_authorizer_returns()
    {
        var authorizer = new RedirectingAuthorizer("https://signed.test/");
        using var harness = ComponentPackageHarness.Create(authorizer: authorizer);
        await harness.AcceptLipSyncLicenseAsync();
        harness.Http.Map["https://signed.test/libs-linux-x64?sig=1"] = harness.LibsZip;
        harness.Http.Map["https://signed.test/models-linux-x64-sm86?sig=1"] = harness.ModelsZip;

        ModelDownloadResult result = await harness.Orchestrator.DownloadAsync(
            ComponentPackageHarness.LipSyncAlias, cancellationToken: Ct);

        Assert.True(result.Success, result.FailureReason);
        Assert.Equal(
            ["https://signed.test/libs-linux-x64?sig=1", "https://signed.test/models-linux-x64-sm86?sig=1"],
            harness.Http.Requested);
        Assert.Equal(["libs-linux-x64", "models-linux-x64-sm86"], authorizer.Requests.Select(r => r.PackageId));
        Assert.All(authorizer.Requests, r => Assert.Equal("maxine-arsdk-lipsync", r.ComponentId));
        Assert.True(harness.Store.IsInstalled("maxine-arsdk-lipsync"));
    }

    [Fact]
    public async Task Authorizer_refusal_surfaces_its_code_and_installs_nothing()
    {
        var authorizer = new RefusingAuthorizer("feature_not_enabled");
        using var harness = ComponentPackageHarness.Create(authorizer: authorizer);
        await harness.AcceptLipSyncLicenseAsync();

        ModelDownloadResult lipSync = await harness.Orchestrator.DownloadAsync(
            ComponentPackageHarness.LipSyncAlias, cancellationToken: Ct);
        await harness.Settings.SaveAsync(harness.Settings.CurrentSettings with { NvidiaAfxLicenseAccepted = true }, Ct);
        ModelDownloadResult studioVoice = await harness.Orchestrator.DownloadAsync(
            ComponentPackageHarness.StudioVoiceModelId, cancellationToken: Ct);

        Assert.False(lipSync.Success);
        Assert.Contains("(feature_not_enabled)", lipSync.FailureReason, StringComparison.Ordinal);
        Assert.False(studioVoice.Success);
        Assert.Contains("(feature_not_enabled)", studioVoice.FailureReason, StringComparison.Ordinal);
        Assert.Empty(harness.Http.Requested);
        Assert.False(harness.Store.IsInstalled("maxine-arsdk-lipsync"));
        Assert.False(harness.Store.IsInstalled(NvidiaAfxRuntimeDownloader.ComponentId));
    }

    [Fact]
    public async Task Missing_afx_manifest_reports_a_manifest_error_instead_of_throwing()
    {
        using var harness = ComponentPackageHarness.Create(afxManifestPresent: false);
        await harness.Settings.SaveAsync(harness.Settings.CurrentSettings with { NvidiaAfxLicenseAccepted = true }, Ct);

        ComponentPackageInspection inspection = harness.Service.Inspect(harness.Entry(ComponentPackageHarness.StudioVoiceModelId));
        ComponentPackageInstallResult install = await harness.Service.InstallAsync(
            harness.Entry(ComponentPackageHarness.StudioVoiceModelId), progress: null, Ct);

        Assert.Equal(ModelCacheState.Missing, inspection.State);
        Assert.False(inspection.Downloadable);
        Assert.Contains("manifest error", inspection.Reason, StringComparison.OrdinalIgnoreCase);
        Assert.False(install.Succeeded);
        Assert.Contains("manifest error", install.FailureReason, StringComparison.OrdinalIgnoreCase);
        Assert.Empty(harness.Http.Requested);
    }

    private sealed class RedirectingAuthorizer(string baseUrl) : IComponentPackageAuthorizer
    {
        public List<ComponentPackageAuthorizationRequest> Requests { get; } = [];

        public Task<ComponentPackageAuthorization> AuthorizeAsync(
            ComponentPackageAuthorizationRequest request, CancellationToken cancellationToken)
        {
            Requests.Add(request);
            ComponentPackagePartLocation[] parts =
                [.. Enumerable.Range(1, request.PartCount).Select(i => new ComponentPackagePartLocation(i, new Uri($"{baseUrl}{request.PackageId}?sig={i}")))];
            return Task.FromResult(new ComponentPackageAuthorization(parts, DateTimeOffset.UtcNow.AddMinutes(30)));
        }
    }

    private sealed class RefusingAuthorizer(string code) : IComponentPackageAuthorizer
    {
        public Task<ComponentPackageAuthorization> AuthorizeAsync(
            ComponentPackageAuthorizationRequest request, CancellationToken cancellationToken) =>
            throw new ComponentPackageAuthorizationException(code, retryable: false, $"Refused '{request.PackageId}'.");
    }

    private sealed class ListObserver(List<ModelStateChange> changes) : IObserver<ModelStateChange>
    {
        public void OnCompleted() { }

        public void OnError(Exception error) { }

        public void OnNext(ModelStateChange value) => changes.Add(value);
    }
}
