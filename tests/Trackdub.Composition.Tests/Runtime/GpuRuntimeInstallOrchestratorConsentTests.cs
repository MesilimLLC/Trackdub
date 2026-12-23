using Trackdub.Application.Runtime;
using Trackdub.Composition.Headless;
using Trackdub.Composition.Runtime;
using Trackdub.Contracts;
using Trackdub.Contracts.ApplicationContracts;
using Trackdub.Contracts.StarterPacks;

namespace Trackdub.Composition.Tests.Runtime;

public sealed class GpuRuntimeInstallOrchestratorConsentTests
{
    [Theory]
    [InlineData(false, 0)]
    [InlineData(true, 1)]
    public async Task Catalog_bundle_installs_tensorrt_rtx_only_with_the_nvidia_license(
        bool licenseAccepted,
        int expectedInstalls)
    {
        if (!OperatingSystem.IsWindows())
        {
            return;
        }

        var installer = new CountingTrtRtxInstaller(licenseAccepted);
        var orchestrator = new GpuRuntimeInstallOrchestrator(
            trtRtxEpInstaller: installer,
            certifiedCatalogInstaller: new SucceedingCatalogInstaller(),
            tensorRtRtxReadiness: new MissingPluginReadiness(),
            studioSettings: new InMemoryStudioSettingsService(
                new HeadlessTrackdubOptions { NvidiaTensorRtRtxLicenseAccepted = licenseAccepted },
                getEnvironmentVariable: static _ => null));

        GpuRuntimeInstallResult result = await orchestrator.InstallAsync(
            StarterPackGpuRuntimeKind.WindowsMlCatalogBundle,
            new Progress<string>(),
            CancellationToken.None);

        Assert.True(result.Succeeded, result.FailureDetail);
        Assert.Equal(expectedInstalls, installer.Calls);
        Assert.Equal(
            !licenseAccepted,
            result.Detail!.Contains("NVIDIA license was not accepted", StringComparison.Ordinal));
    }

    [Fact]
    public async Task Catalog_bundle_skips_tensorrt_rtx_when_the_license_cannot_be_verified()
    {
        if (!OperatingSystem.IsWindows())
        {
            return;
        }

        var installer = new CountingTrtRtxInstaller(licenseAccepted: false);
        var orchestrator = new GpuRuntimeInstallOrchestrator(
            trtRtxEpInstaller: installer,
            certifiedCatalogInstaller: new SucceedingCatalogInstaller(),
            tensorRtRtxReadiness: new MissingPluginReadiness());

        GpuRuntimeInstallResult result = await orchestrator.InstallAsync(
            StarterPackGpuRuntimeKind.WindowsMlCatalogBundle,
            new Progress<string>(),
            CancellationToken.None);

        Assert.True(result.Succeeded, result.FailureDetail);
        Assert.Equal(0, installer.Calls);
    }

    [Fact]
    public async Task Catalog_bundle_skips_tensorrt_rtx_when_settings_cannot_be_read()
    {
        if (!OperatingSystem.IsWindows())
        {
            return;
        }

        var installer = new CountingTrtRtxInstaller(licenseAccepted: false);
        var orchestrator = new GpuRuntimeInstallOrchestrator(
            trtRtxEpInstaller: installer,
            certifiedCatalogInstaller: new SucceedingCatalogInstaller(),
            tensorRtRtxReadiness: new MissingPluginReadiness(),
            studioSettings: new UnreadableStudioSettingsService());

        GpuRuntimeInstallResult result = await orchestrator.InstallAsync(
            StarterPackGpuRuntimeKind.WindowsMlCatalogBundle,
            new Progress<string>(),
            CancellationToken.None);

        Assert.True(result.Succeeded, result.FailureDetail);
        Assert.Equal(0, installer.Calls);
        Assert.Contains("license could not be checked", result.Detail, StringComparison.Ordinal);
    }

    private sealed class UnreadableStudioSettingsService : IStudioSettingsService
    {
        public Task<StudioSettings> LoadAsync(CancellationToken cancellationToken) =>
            Task.FromException<StudioSettings>(new IOException("settings file is locked"));

        public Task SaveAsync(StudioSettings settings, CancellationToken cancellationToken) =>
            throw new NotSupportedException();

        public Task<StudioSettings> TouchRecentProjectAsync(
            string projectPath,
            string projectName,
            CancellationToken cancellationToken) =>
            throw new NotSupportedException();
    }

    private sealed class CountingTrtRtxInstaller(bool licenseAccepted) : ITrtRtxEpInstaller
    {
        public int Calls { get; private set; }

        public Task<TrtRtxEpInstallResult> EnsureInstalledAsync(
            IProgress<string> progress,
            CancellationToken cancellationToken = default)
        {
            Calls++;
            return Task.FromResult(new TrtRtxEpInstallResult(
                Succeeded: licenseAccepted,
                FailureDetail: licenseAccepted ? null : "License has not been accepted."));
        }
    }

    private sealed class SucceedingCatalogInstaller : IWindowsMlCertifiedCatalogInstaller
    {
        public Task<WindowsMlCertifiedCatalogInstallResult> EnsureAllCertifiedAsync(
            IProgress<string> progress,
            CancellationToken cancellationToken = default) =>
            Task.FromResult(new WindowsMlCertifiedCatalogInstallResult(true, "Catalog providers registered."));
    }

    private sealed class MissingPluginReadiness : ITensorRtRtxRuntimeReadinessService
    {
        public Task<TensorRtRtxRuntimeReadinessSnapshot> ProbeAsync(
            bool allowProviderDownloads,
            CancellationToken cancellationToken = default) =>
            Task.FromResult(new TensorRtRtxRuntimeReadinessSnapshot(
                IsSupportedPlatform: true,
                IsReady: false,
                ProviderId: null,
                RouteDisplay: "Windows (EP ABI plugin)",
                StatusLabel: "Plugin missing",
                Blocker: TensorRtRtxReadinessBlocker.EpNotPresent,
                Detail: "not installed",
                IsHardwareEligible: true,
                IsOrtProviderListed: false,
                IsRegisteredWithOrt: false,
                CanInstallWinMlProvider: true,
                InstallHint: null));
    }
}
