using System.IO.Compression;
using System.Net;
using System.Security.Cryptography;
using System.Text;
using Trackdub.Composition.Components;
using Trackdub.Composition.NvidiaAfx;
using Trackdub.Composition.Runtime;
using Trackdub.Contracts;
using Trackdub.Infrastructure.Components;
using Trackdub.Infrastructure.Components.NvidiaAfx;
using Trackdub.Infrastructure.Persistence.Repositories;
using Trackdub.Infrastructure.Settings;
using Trackdub.Inference.Runtime.ModelManifest;
using Trackdub.TestDoubles;

namespace Trackdub.Composition.Tests;

/// <summary>
/// Builds a real <see cref="ModelDownloadOrchestrator"/> + <see cref="ModelInventoryService"/> over a temp manifest that
/// holds the two Maxine component-package entries, with fake HTTP in place of the network.
/// </summary>
internal sealed class ComponentPackageHarness : IDisposable
{
    public const string LipSyncModelId = "nvidia/maxine-arsdk-lipsync";
    public const string LipSyncAlias = "nvidia-maxine-lipsync";
    public const string StudioVoiceModelId = "nvidia/maxine-afx-studio-voice-high-quality";
    public const string StudioVoiceAlias = "nvidia-afx-studio-voice";
    public const string LibsText = "libs";
    public const string ModelsText = "models";
    /// <summary>The model file the fake AFX manifest's package requires, as the hosted archives ship it.</summary>
    public const string AfxModelRelativePath = "models/denoiser_48k.nvam";

    private const string Zero = "0000000000000000000000000000000000000000000000000000000000000000";
    private readonly HttpClient httpClient;
    private readonly HostPlatform host;
    private readonly List<ModelDownloadOrchestrator> extraOrchestrators = [];
    private readonly IComponentPackageAuthorizer? authorizer;

    private ComponentPackageHarness(
        string root,
        bool publishedPins,
        HostPlatform host,
        int[] sms,
        bool afxPublished,
        string distribution,
        IComponentPackageAuthorizer? authorizer,
        bool afxManifestPresent)
    {
        Root = root;
        this.host = host;
        Directory.CreateDirectory(root);
        Paths = new TrackdubStoragePaths(Path.Join(root, "data"));
        Store = new ComponentStore(Path.Join(root, "components"), new NoopLogger());
        Settings = new FakeStudioSettingsService();
        Http = new MapHandler();
        httpClient = new HttpClient(Http);

        LibsZip = Zip(("bin/libs.txt", LibsText));
        ModelsZip = Zip(("bin/models/m.bin", ModelsText));
        AfxZip = Zip(
            (NvidiaAfxRuntimeLayout.NativeLibraryFileNames[0], "dll"),
            (AfxModelRelativePath, "model"));
        Http.Map["https://downloads.test/libs-linux-x64.zip"] = LibsZip;
        Http.Map["https://downloads.test/models-linux-x64-sm86.zip"] = ModelsZip;
        Http.Map["https://downloads.test/models-linux-x64-sm75.zip"] = ModelsZip;
        Http.Map["https://downloads.test/afx.zip"] = AfxZip;

        AfxManifestPath = Path.Join(root, "afx.manifest.json");
        if (afxManifestPresent)
        {
            File.WriteAllText(AfxManifestPath, AfxManifestJson(afxPublished, AfxZip));
        }

        ManifestPath = Path.Join(root, "manifest", "bundled.json");
        Directory.CreateDirectory(Path.GetDirectoryName(ManifestPath)!);
        File.WriteAllText(ManifestPath, ManifestJson(publishedPins, LibsZip, ModelsZip, distribution));
        Registry = BundledModelManifestRegistry.Load(ManifestPath);

        this.authorizer = authorizer;
        var downloader = new ComponentPackageDownloader(Store, httpClient, new NoopLogger(), authorizer);
        var afxInstaller = new NvidiaAfxRuntimeInstaller(
            new NvidiaAfxRuntimeDownloader(Store, httpClient, new NoopLogger(), authorizer: authorizer),
            Settings,
            new FixedArchitecture(),
            AfxManifestPath,
            isStubbed: static () => false);
        Service = new ComponentPackageService(
            Store,
            downloader,
            () => afxInstaller,
            () => new FixedArchitecture(),
            new FixedProbe(sms),
            AfxManifestPath,
            host,
            isAfxStubbed: static () => false);
        CacheStore = new LocalModelCacheRecordStore(Paths);
        ModelDownloader = new RecordingModelDownloader();
        Orchestrator = new ModelDownloadOrchestrator(
            Registry,
            CacheStore,
            ModelDownloader,
            Paths,
            settingsService: Settings,
            componentPackageService: Service);
        Inventory = new ModelInventoryService(Registry, CacheStore, Paths, componentPackageService: Service);
    }

    public string Root { get; }
    public string ManifestPath { get; }
    public string AfxManifestPath { get; }
    public TrackdubStoragePaths Paths { get; }
    public ComponentStore Store { get; }
    public FakeStudioSettingsService Settings { get; }
    public MapHandler Http { get; }
    public BundledModelManifestRegistry Registry { get; }
    public ComponentPackageService Service { get; }
    public LocalModelCacheRecordStore CacheStore { get; }
    public RecordingModelDownloader ModelDownloader { get; }
    public ModelDownloadOrchestrator Orchestrator { get; }
    public ModelInventoryService Inventory { get; }
    public byte[] LibsZip { get; }
    public byte[] ModelsZip { get; }
    public byte[] AfxZip { get; }

    public static ComponentPackageHarness Create(
        bool publishedPins = true,
        HostPlatform? host = null,
        int[]? sms = null,
        bool afxPublished = true,
        string distribution = "enabled",
        IComponentPackageAuthorizer? authorizer = null,
        bool afxManifestPresent = true) =>
        new(
            Path.Join(Path.GetTempPath(), $"trackdub-cpo-{Guid.NewGuid():N}"),
            publishedPins,
            host ?? new HostPlatform("linux", "x64"),
            sms ?? [86],
            afxPublished,
            distribution,
            authorizer,
            afxManifestPresent);

    /// <summary>
    /// A service and orchestrator over the same component store and settings, on a machine whose
    /// GPU now reports <paramref name="sms"/>; simulates a GPU swap after an install.
    /// </summary>
    public (ComponentPackageService Service, ModelDownloadOrchestrator Orchestrator) WithGpu(params int[] sms)
    {
        var afxInstaller = new NvidiaAfxRuntimeInstaller(
            new NvidiaAfxRuntimeDownloader(Store, httpClient, new NoopLogger(), authorizer: authorizer),
            Settings,
            new FixedArchitecture(),
            AfxManifestPath,
            isStubbed: static () => false);
        var service = new ComponentPackageService(
            Store,
            new ComponentPackageDownloader(Store, httpClient, new NoopLogger(), authorizer),
            () => afxInstaller,
            () => new FixedArchitecture(),
            new FixedProbe(sms),
            AfxManifestPath,
            host,
            isAfxStubbed: static () => false);
        var orchestrator = new ModelDownloadOrchestrator(
            Registry, CacheStore, ModelDownloader, Paths, settingsService: Settings, componentPackageService: service);
        extraOrchestrators.Add(orchestrator);
        return (service, orchestrator);
    }

    public BundledModelManifestEntry Entry(string modelId) =>
        Registry.Entries.Single(entry => entry.ModelId == modelId);

    public async Task AcceptLipSyncLicenseAsync() =>
        await Settings.SaveAsync(
            Settings.CurrentSettings with { MaxineLipSyncLicenseAccepted = true },
            CancellationToken.None);

    public void Dispose()
    {
        Orchestrator.Dispose();
        foreach (ModelDownloadOrchestrator orchestrator in extraOrchestrators)
        {
            orchestrator.Dispose();
        }
        httpClient.Dispose();
        if (Directory.Exists(Root))
        {
            Directory.Delete(Root, recursive: true);
        }
    }

    private static string Hex(byte[] data) => Convert.ToHexString(SHA256.HashData(data)).ToLowerInvariant();

    private static string Package(string id, string role, string arch, int? sm, string sha, long size, string distribution) =>
        $$"""
        {
          "package_id": "{{id}}", "role": "{{role}}", "os": "linux", "arch": "{{arch}}",
          {{(sm is null ? string.Empty : $"\"sm\": {sm},")}}
          "download_url": "https://downloads.test/{{id}}.zip",
          "sha256": "{{sha}}", "size_bytes": {{size}}, "part_count": 1,
          "runtime_version": "1.2.1.0",
          "license_url": "https://license.test/vendor-terms",
          "distribution": "{{distribution}}"
        }
        """;

    private static string ManifestJson(bool published, byte[] libs, byte[] models, string distribution)
    {
        string libsSha = published ? Hex(libs) : Zero;
        string modelsSha = published ? Hex(models) : Zero;
        long libsSize = published ? libs.Length : 0;
        long modelsSize = published ? models.Length : 0;
        string packages = string.Join(
            ",\n",
            Package("libs-linux-x64", "libs", "x64", null, libsSha, libsSize, distribution),
            Package("models-linux-x64-sm86", "models", "x64", 86, modelsSha, modelsSize, distribution),
            Package("models-linux-x64-sm75", "models", "x64", 75, modelsSha, modelsSize, distribution));
        return $$"""
        {
          "models": [
            {
              "model_id": "{{StudioVoiceModelId}}",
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
              "aliases": [ "{{StudioVoiceAlias}}" ],
              "hash_verification": { "mode": "none", "algorithm": "SHA-256" },
              "component_package": {
                "component_id": "nvidia-afx-runtime",
                "installer": "nvidia-afx-runtime",
                "license_setting": "NvidiaAfxLicenseAccepted"
              }
            },
            {
              "model_id": "{{LipSyncModelId}}",
              "task": "lip-synthesis",
              "engine_family": "nvidia-maxine-arsdk",
              "capabilities": [ "lip-synthesis" ],
              "license": "custom",
              "commercial_allowed": true,
              "redistribution_allowed": true,
              "requires_attribution": true,
              "requires_user_consent": false,
              "voice_cloning": false,
              "commercial_use_verified": true,
              "aliases": [ "{{LipSyncAlias}}", "maxine-lipsync" ],
              "hash_verification": { "mode": "none", "algorithm": "SHA-256" },
              "component_package": {
                "component_id": "maxine-arsdk-lipsync",
                "installer": "variant-archives",
                "license_setting": "MaxineLipSyncLicenseAccepted",
                "required_paths": [ "bin/models" ],
                "packages": [ {{packages}} ]
              }
            }
          ]
        }
        """;
    }

    private static string AfxManifestJson(bool published, byte[] archive) =>
        $$"""
        {
          "manifestVersion": "1.0.0",
          "packages": [
            {
              "architecture": "ada",
              "downloadUrl": "{{(published ? "https://downloads.test/afx.zip" : "https://example.invalid/afx.zip")}}",
              "sha256": "{{(published ? Hex(archive) : Zero)}}",
              "sizeBytes": {{(published ? archive.Length : 0)}},
              "runtimeVersion": "1.0.0",
              "licenseUrl": "https://example.com/license",
              "modelRelativePaths": [ "{{AfxModelRelativePath}}" ],
              "distribution": "enabled"
            }
          ]
        }
        """;

    private static byte[] Zip(params (string Name, string Content)[] files)
    {
        using var stream = new MemoryStream();
        using (var zip = new ZipArchive(stream, ZipArchiveMode.Create, leaveOpen: true))
        {
            foreach ((string name, string content) in files)
            {
                using var writer = new StreamWriter(zip.CreateEntry(name).Open(), Encoding.UTF8);
                writer.Write(content);
            }
        }

        return stream.ToArray();
    }

    public sealed class MapHandler : HttpMessageHandler
    {
        public Dictionary<string, byte[]> Map { get; } = [];
        public List<string> Requested { get; } = [];

        protected override Task<HttpResponseMessage> SendAsync(HttpRequestMessage request, CancellationToken cancellationToken)
        {
            string url = request.RequestUri!.AbsoluteUri;
            Requested.Add(url);
            return Task.FromResult(Map.TryGetValue(url, out byte[]? content)
                ? new HttpResponseMessage(HttpStatusCode.OK) { Content = new ByteArrayContent(content) }
                : new HttpResponseMessage(HttpStatusCode.NotFound));
        }
    }

    /// <summary>The file-model downloader must never be used for component packages.</summary>
    public sealed class RecordingModelDownloader : Trackdub.Contracts.Licensing.IModelDownloaderContract
    {
        public int Calls { get; private set; }

        public Task<bool> DownloadAsync(
            string modelId, string fileName, string destinationPath,
            IProgress<Trackdub.Contracts.Licensing.ModelDownloadProgress>? progress = null,
            CancellationToken cancellationToken = default, string? revision = null)
        {
            Calls++;
            return Task.FromResult(false);
        }

        public Task<bool> DownloadUriAsync(
            Uri sourceUri, string destinationPath,
            IProgress<Trackdub.Contracts.Licensing.ModelDownloadProgress>? progress = null,
            CancellationToken cancellationToken = default)
        {
            Calls++;
            return Task.FromResult(false);
        }

        public Task<bool> VerifyHashAsync(string filePath, string expectedHash, CancellationToken cancellationToken = default) =>
            Task.FromResult(false);
    }

    private sealed class FixedProbe(int[] sms) : INvidiaComputeCapabilityProbe
    {
        public IReadOnlyList<int> DetectSmVersions() => sms;
    }

    private sealed class FixedArchitecture : INvidiaAfxArchitectureDetector
    {
        public string DetectArchitectureBucket() => "ada";
    }

    private sealed class NoopLogger : IApplicationLogger
    {
        public void LogDebug(string message) { }
        public void LogInformation(string message) { }
        public void LogWarning(string message, Exception? exception = null) { }
        public void LogError(string message, Exception? exception = null) { }
    }
}
