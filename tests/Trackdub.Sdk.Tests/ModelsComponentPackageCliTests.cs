using System.CommandLine;
using Trackdub.Cli;
using Trackdub.Cli.Handlers;
using Trackdub.Contracts;
using Trackdub.Domain;

namespace Trackdub.Sdk.Tests;

public sealed class ModelsComponentPackageCliTests
{
    [Fact]
    public void ModelsDownload_AcceptLicense_ParsesWithAModelId()
    {
        RootCommand rootCommand = Program.BuildRootCommand(isSetupInteractive: () => false);

        ParseResult parseResult = rootCommand.Parse(["models", "download", "nvidia-maxine-lipsync", "--accept-license"]);

        Assert.Empty(parseResult.Errors);
    }

    [Fact]
    public void AllMissing_never_selects_component_packages_even_when_they_are_downloadable()
    {
        ModelInventoryEntry plain = Entry("example/plain", isComponentPackage: false);
        ModelInventoryEntry component = Entry("nvidia/maxine-arsdk-lipsync", isComponentPackage: true);

        IReadOnlyList<ModelInventoryEntry> targets = ModelsHandler.SelectAllMissingTargets([plain, component]);
        IReadOnlyList<ModelInventoryEntry> skipped = ModelsHandler.SelectSkippedComponentPackages([plain, component]);

        Assert.Equal([plain], targets);
        Assert.Equal([component], skipped);
    }

    [Fact]
    public void Installed_component_packages_are_not_reported_as_skipped()
    {
        ModelInventoryEntry installed = Entry("nvidia/maxine-arsdk-lipsync", isComponentPackage: true, ModelCacheState.Installed);

        Assert.Empty(ModelsHandler.SelectSkippedComponentPackages([installed]));
    }

    [Fact]
    public void TryAcceptLicense_sets_only_the_named_catalog_flag()
    {
        Assert.True(StudioSettings.Default.TryAcceptLicense("MaxineLipSyncLicenseAccepted", out StudioSettings lipSync));
        Assert.True(lipSync.MaxineLipSyncLicenseAccepted);
        Assert.False(lipSync.NvidiaAfxLicenseAccepted);

        Assert.True(StudioSettings.Default.TryAcceptLicense("NvidiaAfxLicenseAccepted", out StudioSettings afx));
        Assert.True(afx.NvidiaAfxLicenseAccepted);
        Assert.False(afx.MaxineLipSyncLicenseAccepted);

        Assert.False(StudioSettings.Default.TryAcceptLicense("NoSuchFlag", out StudioSettings unchanged));
        Assert.Equal(StudioSettings.Default, unchanged);
    }

    private static ModelInventoryEntry Entry(
        string modelId,
        bool isComponentPackage,
        ModelCacheState state = ModelCacheState.Missing) =>
        new(
            ModelId: modelId,
            DisplayName: modelId,
            Task: "lip-synthesis",
            EngineFamily: "test",
            License: "custom",
            CommercialAllowed: true,
            CommercialUseVerified: true,
            State: state,
            FileSizeBytes: null,
            CachedAtUtc: null,
            FailureReason: null,
            CanAutoDownload: true,
            IsComponentPackage: isComponentPackage);
}
