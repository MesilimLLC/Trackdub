using Trackdub.Domain;
using Trackdub.Inference.Runtime.ModelManifest;
using Trackdub.Inference.Runtime.Planning;

namespace Trackdub.Inference.Tests;

public sealed class ModelManifestComponentPackageTests : IDisposable
{
    private const string ZeroSha256 = "0000000000000000000000000000000000000000000000000000000000000000";

    private const string AfxComponentEntry =
        """
        {
          "model_id": "test/synthetic-vendor-audio-runtime",
          "task": "speech-enhancement",
          "engine_family": "nvidia-afx",
          "capabilities": [ "speech-enhancement" ],
          "license": "custom",
          "commercial_allowed": true,
          "redistribution_allowed": true,
          "requires_attribution": true,
          "requires_user_consent": false,
          "voice_cloning": false,
          "commercial_use_verified": true,
          "aliases": [ "synthetic-audio-runtime" ],
          "hash_verification": { "mode": "none", "algorithm": "SHA-256" },
          "component_package": {
            "component_id": "nvidia-afx-runtime",
            "installer": "nvidia-afx-runtime",
            "license_setting": "NvidiaAfxLicenseAccepted"
          }
        }
        """;

    private const string FileBackedLipSynthesisEntry =
        """
        {
          "model_id": "example/file-backed-lipsync",
          "task": "lip-synthesis",
          "engine_family": "latentsync",
          "capabilities": [ "lip-synthesis" ],
          "license": "MIT",
          "commercial_allowed": true,
          "redistribution_allowed": true,
          "requires_attribution": false,
          "requires_user_consent": false,
          "voice_cloning": false,
          "aliases": [ "file-backed-lipsync" ],
          "root_path": "models/file-backed-lipsync",
          "benchmark_entry": "model.onnx",
          "download_files": [ "model.onnx" ],
          "hash_verification": { "mode": "none", "algorithm": "SHA-256" }
        }
        """;

    private readonly string tempDirectory = Path.Join(Path.GetTempPath(), $"component-package-{Guid.NewGuid():N}");

    public ModelManifestComponentPackageTests() => Directory.CreateDirectory(tempDirectory);

    public void Dispose()
    {
        if (Directory.Exists(tempDirectory))
        {
            Directory.Delete(tempDirectory, recursive: true);
        }
    }

    [Fact]
    public void LoadCatalog_ParsesAfxComponentEntryWithoutDownloadFilesOrRoot()
    {
        ModelManifest manifest = Assert.Single(LoadEntries(AfxComponentEntry).Models);

        ComponentPackageSpec spec = Assert.IsType<ComponentPackageSpec>(manifest.ComponentPackage);
        Assert.Equal("nvidia-afx-runtime", spec.ComponentId);
        Assert.Equal(ComponentPackageSpec.NvidiaAfxRuntimeInstaller, spec.Installer);
        Assert.Equal("NvidiaAfxLicenseAccepted", spec.LicenseSetting);
        Assert.Empty(spec.Packages);
        Assert.Empty(manifest.DownloadFiles);
        Assert.Null(manifest.RootPath);
        Assert.Null(manifest.BenchmarkEntry);
        Assert.True(manifest.CommercialUseVerified);
    }

    [Fact]
    public void LoadCatalog_ParsesVariantArchivesEntry()
    {
        ModelManifest manifest = Assert.Single(LoadEntries(VariantArchivesEntry(BothPackages())).Models);

        ComponentPackageSpec spec = Assert.IsType<ComponentPackageSpec>(manifest.ComponentPackage);
        Assert.Equal("synthetic-vendor-lipsync", spec.ComponentId);
        Assert.Equal(ComponentPackageSpec.VariantArchivesInstaller, spec.Installer);
        Assert.Equal(["bin/models"], spec.RequiredPaths);
        Assert.Equal(2, spec.Packages.Count);

        ComponentPackageFile libs = spec.Packages[0];
        Assert.Equal("lib-windows-x64", libs.PackageId);
        Assert.Equal(ComponentPackageFile.LibsRole, libs.Role);
        Assert.Equal("windows", libs.Os);
        Assert.Equal("x64", libs.Arch);
        Assert.Null(libs.Sm);
        Assert.Equal(1, libs.PartCount);
        Assert.Equal(ZeroSha256, libs.Sha256);
        Assert.Equal(0, libs.SizeBytes);
        Assert.Equal("vendor/catalog/lipsync:1.2.1.0_lib_windows", libs.NgcRef);

        ComponentPackageFile models = spec.Packages[1];
        Assert.Equal(ComponentPackageFile.ModelsRole, models.Role);
        Assert.Equal(86, models.Sm);
        Assert.Equal(3, models.PartCount);
        Assert.Equal("1.2.1.0", models.RuntimeVersion);
    }

    [Fact]
    public void LoadCatalog_EntriesWithoutComponentPackageHaveNullSpec()
    {
        ModelManifest manifest = Assert.Single(LoadEntries(FileBackedLipSynthesisEntry).Models);

        Assert.Null(manifest.ComponentPackage);
    }

    [Fact]
    public void LoadCatalog_StillRequiresHashEvidenceForVerifiedFileBackedEntries()
    {
        string entry = FileBackedLipSynthesisEntry.Replace(
            "\"voice_cloning\": false,",
            "\"voice_cloning\": false, \"commercial_use_verified\": true,",
            StringComparison.Ordinal);

        var exception = Assert.Throws<ModelManifestValidationException>(() => LoadEntries(entry));
        Assert.Contains("commercial_use_verified", exception.Message, StringComparison.Ordinal);
    }

    [Theory]
    [InlineData("\"installer\": \"variant-archives\"", "\"installer\": \"zip\"", "installer")]
    [InlineData("\"component_id\": \"synthetic-vendor-lipsync\"", "\"component_id\": \"\"", "component_id")]
    [InlineData("\"role\": \"models\"", "\"role\": \"weights\"", "role")]
    [InlineData("\"os\": \"windows\"", "\"os\": \"macos\"", "os")]
    [InlineData("\"arch\": \"x64\"", "\"arch\": \"x86\"", "arch")]
    [InlineData("\"sm\": 86", "\"sm\": 0", "sm")]
    [InlineData("\"sm\": 86", "\"sm\": \"86\"", "sm")]
    [InlineData("\"part_count\": 3", "\"part_count\": 0", "part_count")]
    [InlineData("\"size_bytes\": 0", "\"size_bytes\": -1", "size_bytes")]
    [InlineData("\"sha256\": \"" + ZeroSha256 + "\"", "\"sha256\": \"abc\"", "sha256")]
    [InlineData("\"download_url\": \"https://packages.test/vendor-lipsync/1.2.1.0/models-windows-sm86.zip\"", "\"download_url\": \"http://packages.test/x.zip\"", "download_url")]
    [InlineData("\"required_paths\": [ \"bin/models\" ]", "\"required_paths\": [ \"../escape\" ]", "required_paths")]
    public void LoadCatalog_RejectsInvalidComponentPackageShapes(string original, string replacement, string expectedField)
    {
        string entry = VariantArchivesEntry(BothPackages());
        Assert.Contains(original, entry, StringComparison.Ordinal);
        string invalid = ReplaceFirst(entry, original, replacement);

        var exception = Assert.Throws<ModelManifestValidationException>(() => LoadEntries(invalid));
        Assert.Contains(expectedField, exception.Message, StringComparison.Ordinal);
    }

    [Fact]
    public void LoadCatalog_RejectsDuplicatePackageIds()
    {
        string entry = VariantArchivesEntry(BothPackages().Replace(
            "\"package_id\": \"models-windows-x64-sm86\"",
            "\"package_id\": \"lib-windows-x64\"",
            StringComparison.Ordinal));

        var exception = Assert.Throws<ModelManifestValidationException>(() => LoadEntries(entry));
        Assert.Contains("duplicate package_id 'lib-windows-x64'", exception.Message, StringComparison.Ordinal);
    }

    [Theory]
    [InlineData("libs")]
    [InlineData("models")]
    public void LoadCatalog_RejectsVariantArchivesMissingARole(string missingRole)
    {
        string packages = missingRole == "libs" ? ModelsPackage : LibsPackage;

        var exception = Assert.Throws<ModelManifestValidationException>(() => LoadEntries(VariantArchivesEntry(packages)));
        Assert.Contains($"at least one '{missingRole}' package", exception.Message, StringComparison.Ordinal);
    }

    [Fact]
    public void LoadCatalog_RejectsNvidiaAfxRuntimeWithInlinePackages()
    {
        string entry = AfxComponentEntry.Replace(
            "\"license_setting\": \"NvidiaAfxLicenseAccepted\"",
            $"\"license_setting\": \"NvidiaAfxLicenseAccepted\", \"packages\": [ {LibsPackage} ]",
            StringComparison.Ordinal);

        var exception = Assert.Throws<ModelManifestValidationException>(() => LoadEntries(entry));
        Assert.Contains("must be omitted for installer 'nvidia-afx-runtime'", exception.Message, StringComparison.Ordinal);
    }

    [Fact]
    public void Registry_LoadsComponentEntriesWithNonExistentSentinelRoot()
    {
        BundledModelManifestRegistry registry = LoadRegistry(AfxComponentEntry, VariantArchivesEntry(BothPackages()));

        BundledModelManifestEntry afx = Assert.Single(registry.Entries, entry => entry.ModelId == "test/synthetic-vendor-audio-runtime");
        Assert.True(afx.IsComponentPackage);
        Assert.Equal("nvidia-afx-runtime", afx.ComponentPackage!.ComponentId);
        Assert.Contains(".component-package", afx.RootDirectory, StringComparison.Ordinal);
        Assert.StartsWith(Path.GetFullPath(tempDirectory), afx.RootDirectory, StringComparison.OrdinalIgnoreCase);
        Assert.False(Directory.Exists(afx.RootDirectory));
        Assert.False(File.Exists(afx.DefaultBenchmarkEntryPath));

        BundledModelManifestEntry lipSync = Assert.Single(registry.Entries, entry => entry.ModelId == "test/synthetic-vendor-lipsync");
        Assert.True(lipSync.IsComponentPackage);
        Assert.Equal(2, lipSync.ComponentPackage!.Packages.Count);
        Assert.NotEqual(afx.RootDirectory, lipSync.RootDirectory);
    }

    [Fact]
    public void RankEntries_NeverReturnsComponentEntries()
    {
        BundledModelManifestRegistry registry = LoadRegistry(VariantArchivesEntry(BothPackages()), FileBackedLipSynthesisEntry);
        var strategy = new RuntimePlannerRankingStrategy(registry);
        var requirements = new StageRuntimeRequirements(
            RuntimeStage.LipSynthesis,
            ModelTask.LipSynthesis,
            PreferredModelAliases: ["synthetic-lipsync"],
            AllowedProvidersThisMilestone: [ExecutionProviderKind.Cpu],
            PreferredGpuVariants: [],
            PreferredCpuVariants: []);

        RankedManifestEntry[] ranked = strategy.RankEntries(
            new StageRuntimePlanningRequest(RuntimeStage.LipSynthesis, PreferredModelAlias: "synthetic-lipsync"),
            requirements);

        RankedManifestEntry only = Assert.Single(ranked);
        Assert.Equal("example/file-backed-lipsync", only.Entry.ModelId);
    }

    [Fact]
    public async Task ArtifactContributor_SkipsComponentEntries()
    {
        BundledModelManifestRegistry registry = LoadRegistry(AfxComponentEntry, VariantArchivesEntry(BothPackages()), FileBackedLipSynthesisEntry);
        var contributor = new ManifestFileModelArtifactContributor(registry, new EmptyModelCacheInventory());

        IReadOnlyList<RuntimeModelArtifactDescriptor> artifacts =
            await contributor.GetArtifactsAsync(TestContext.Current.CancellationToken);

        RuntimeModelArtifactDescriptor only = Assert.Single(artifacts);
        Assert.Equal("example/file-backed-lipsync", only.ModelId);
    }

    // Published-shape entries (real-looking hashes, multi-part) as a packaging tool emits them, so a
    // generated snippet pasted into a catalog or fragment is known to load.
    private const string PublishedPackages =
        """
        {
          "package_id": "libs-linux-x64",
          "role": "libs",
          "os": "linux",
          "arch": "x64",
          "download_url": "https://packages.test/vendor-lipsync/1.2.1.0/libs-linux-x64.zip",
          "sha256": "8f151b4884a8b91bbde8fabeb45641c9034281d9e45cc4a9ef7f75030d3804f3",
          "size_bytes": 12135,
          "part_count": 3,
          "runtime_version": "1.2.1.0",
          "license_url": "https://license.test/model-terms",
          "ngc_ref": "vendor/catalog/lipsync:1.2.1.0_lib_linux"
        },
        {
          "package_id": "models-linux-x64-sm86",
          "role": "models",
          "os": "linux",
          "arch": "x64",
          "sm": 86,
          "download_url": "https://packages.test/vendor-lipsync/1.2.1.0/models-linux-x64-sm86.zip",
          "sha256": "d155f076be633b52cf1e490963b86962dcb5ee51242c87eec6fcd344c49d6acd",
          "size_bytes": 12153,
          "part_count": 3,
          "runtime_version": "1.2.1.0",
          "license_url": "https://license.test/model-terms",
          "ngc_ref": "vendor/catalog/lipsync:1.2.1.0_models_linux_sm86"
        }
        """;

    [Fact]
    public void LoadCatalog_ParsesCompatibleSms()
    {
        string packages = BothPackages().Replace("\"sm\": 86,", "\"sm\": 86,\n  \"compatible_sms\": [ 120 ],", StringComparison.Ordinal);

        ModelManifest manifest = Assert.Single(LoadEntries(VariantArchivesEntry(packages)).Models);

        ComponentPackageFile models = manifest.ComponentPackage!.Packages.Single(p => p.Role == ComponentPackageFile.ModelsRole);
        Assert.Equal([120], models.CompatibleSms);
        Assert.True(models.Serves(120));
        Assert.True(models.Serves(86));
        Assert.False(models.Serves(89));
    }

    [Theory]
    [InlineData("[ 0 ]")]
    [InlineData("[ \"120\" ]")]
    [InlineData("120")]
    public void LoadCatalog_RejectsInvalidCompatibleSms(string value)
    {
        string packages = BothPackages().Replace("\"sm\": 86,", $"\"sm\": 86,\n  \"compatible_sms\": {value},", StringComparison.Ordinal);

        ModelManifestValidationException ex = Assert.Throws<ModelManifestValidationException>(
            () => LoadEntries(VariantArchivesEntry(packages)));

        Assert.Contains("compatible_sms", ex.Message, StringComparison.Ordinal);
    }

    [Fact]
    public void LoadCatalog_AcceptsPublishedPackageEntries()
    {
        ModelManifest manifest = Assert.Single(LoadEntries(VariantArchivesEntry(PublishedPackages)).Models);

        ComponentPackageSpec spec = Assert.IsType<ComponentPackageSpec>(manifest.ComponentPackage);
        Assert.Collection(
            spec.Packages,
            libs =>
            {
                Assert.Equal("libs-linux-x64", libs.PackageId);
                Assert.Null(libs.Sm);
                Assert.Equal(12135, libs.SizeBytes);
                Assert.Equal(3, libs.PartCount);
            },
            models =>
            {
                Assert.Equal("models-linux-x64-sm86", models.PackageId);
                Assert.Equal(86, models.Sm);
                Assert.Equal("d155f076be633b52cf1e490963b86962dcb5ee51242c87eec6fcd344c49d6acd", models.Sha256);
                Assert.Equal(3, models.PartCount);
            });
    }

    [Fact]
    public void LoadCatalog_DistributionDefaultsToDisabledAndParsesEnabled()
    {
        string packages = BothPackages().Replace(
            "\"package_id\": \"lib-windows-x64\",",
            "\"package_id\": \"lib-windows-x64\", \"distribution\": \"enabled\",",
            StringComparison.Ordinal);
        ModelManifest manifest = Assert.Single(LoadEntries(VariantArchivesEntry(packages)).Models);
        ComponentPackageFile libs = manifest.ComponentPackage!.Packages[0];
        ComponentPackageFile models = manifest.ComponentPackage.Packages[1];
        Assert.Equal(ComponentPackageFile.DistributionEnabled, libs.Distribution);
        Assert.True(libs.IsDistributionEnabled);
        Assert.Equal(ComponentPackageFile.DistributionDisabled, models.Distribution);
        Assert.False(models.IsDistributionEnabled);
    }

    [Fact]
    public void LoadCatalog_RejectsUnknownDistribution()
    {
        string packages = BothPackages().Replace(
            "\"package_id\": \"lib-windows-x64\",",
            "\"package_id\": \"lib-windows-x64\", \"distribution\": \"public\",",
            StringComparison.Ordinal);
        var exception = Assert.Throws<ModelManifestValidationException>(() => LoadEntries(VariantArchivesEntry(packages)));
        Assert.Contains("distribution", exception.Message, StringComparison.Ordinal);
    }

    [Fact]
    public void Fragment_WithOnlyComponentPackageEntries_MergesIntoTheBaseCatalogAndResolvesByAlias()
    {
        // A host (for example the desktop app) adds vendor component packages as a manifest fragment;
        // the entries need no root_path or benchmark_entry and must not disturb the base entries.
        string basePath = WriteManifest([FileBackedLipSynthesisEntry]);
        string fragments = Path.Join(tempDirectory, "fragments");
        Directory.CreateDirectory(fragments);
        File.WriteAllText(
            Path.Join(fragments, "vendor.manifest.json"),
            $$"""{ "models": [ {{AfxComponentEntry}}, {{VariantArchivesEntry(BothPackages())}} ] }""");

        BundledModelManifestRegistry registry = BundledModelManifestRegistry.LoadWithFragments(basePath, fragments);

        Assert.Equal(3, registry.Entries.Count);
        Assert.True(registry.TryResolve("synthetic-lipsync", out BundledModelManifestResolution? lipSync));
        Assert.True(lipSync!.Entry.IsComponentPackage);
        Assert.Equal("synthetic-vendor-lipsync", lipSync.Entry.ComponentPackage!.ComponentId);
        Assert.True(registry.TryResolve("synthetic-audio-runtime", out BundledModelManifestResolution? runtime));
        Assert.Equal(ComponentPackageSpec.NvidiaAfxRuntimeInstaller, runtime!.Entry.ComponentPackage!.Installer);
        Assert.True(registry.TryResolve("file-backed-lipsync", out BundledModelManifestResolution? fileBacked));
        Assert.False(fileBacked!.Entry.IsComponentPackage);
    }

    private const string LibsPackage =
        """
        {
          "package_id": "lib-windows-x64",
          "role": "libs",
          "os": "windows",
          "arch": "x64",
          "download_url": "https://packages.test/vendor-lipsync/1.2.1.0/lib-windows-x64.zip",
          "sha256": "0000000000000000000000000000000000000000000000000000000000000000",
          "size_bytes": 0,
          "runtime_version": "1.2.1.0",
          "license_url": "https://license.test/software-terms",
          "ngc_ref": "vendor/catalog/lipsync:1.2.1.0_lib_windows"
        }
        """;

    private const string ModelsPackage =
        """
        {
          "package_id": "models-windows-x64-sm86",
          "role": "models",
          "os": "windows",
          "arch": "x64",
          "sm": 86,
          "download_url": "https://packages.test/vendor-lipsync/1.2.1.0/models-windows-sm86.zip",
          "sha256": "0000000000000000000000000000000000000000000000000000000000000000",
          "size_bytes": 0,
          "part_count": 3,
          "runtime_version": "1.2.1.0",
          "license_url": "https://license.test/model-terms",
          "ngc_ref": "vendor/catalog/lipsync:1.2.1.0_models_windows_sm86"
        }
        """;

    private static string BothPackages() => $"{LibsPackage}, {ModelsPackage}";

    private static string VariantArchivesEntry(string packages) =>
        $$"""
        {
          "model_id": "test/synthetic-vendor-lipsync",
          "task": "lip-synthesis",
          "engine_family": "synthetic-vendor-lipsync",
          "capabilities": [ "lip-synthesis" ],
          "license": "custom",
          "commercial_allowed": true,
          "redistribution_allowed": true,
          "requires_attribution": true,
          "requires_user_consent": false,
          "voice_cloning": false,
          "commercial_use_verified": true,
          "aliases": [ "synthetic-lipsync" ],
          "hash_verification": { "mode": "none", "algorithm": "SHA-256" },
          "component_package": {
            "component_id": "synthetic-vendor-lipsync",
            "installer": "variant-archives",
            "license_setting": "MaxineLipSyncLicenseAccepted",
            "required_paths": [ "bin/models" ],
            "packages": [ {{packages}} ]
          }
        }
        """;

    private static string ReplaceFirst(string value, string original, string replacement)
    {
        int index = value.IndexOf(original, StringComparison.Ordinal);
        return string.Concat(value.AsSpan(0, index), replacement, value.AsSpan(index + original.Length));
    }

    private ModelManifestCatalog LoadEntries(params string[] entries) =>
        ModelManifestLoader.LoadCatalog(WriteManifest(entries));

    private BundledModelManifestRegistry LoadRegistry(params string[] entries) =>
        BundledModelManifestRegistry.Load(WriteManifest(entries));

    private string WriteManifest(string[] entries)
    {
        string manifestPath = Path.Join(tempDirectory, $"{Guid.NewGuid():N}.json");
        File.WriteAllText(manifestPath, $$"""{ "models": [ {{string.Join(", ", entries)}} ] }""");
        return manifestPath;
    }

    private sealed class EmptyModelCacheInventory : IModelCacheInventory
    {
        public Task<IReadOnlyList<LocalModelCacheRecord>> LoadAsync(CancellationToken cancellationToken = default) =>
            Task.FromResult<IReadOnlyList<LocalModelCacheRecord>>([]);
    }
}
