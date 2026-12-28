using System.Formats.Tar;
using System.IO.Compression;
using System.Net;
using System.Security.Cryptography;
using System.Text.Json;
using Trackdub.Contracts;
using Trackdub.Domain;
using Trackdub.Infrastructure.Components;
namespace Trackdub.Infrastructure.Tests.Components;

public sealed class ComponentPackageDownloaderTests : IDisposable
{
    private const string Id = "maxine-test";
    private readonly string _root = Path.Join(Path.GetTempPath(), $"trackdub-cpd-{Guid.NewGuid():N}");
    private readonly List<HttpClient> _clients = [];
    public ComponentPackageDownloaderTests() => Directory.CreateDirectory(_root);
    public void Dispose()
    {
        foreach (HttpClient client in _clients)
        {
            client.Dispose();
        }

        if (Directory.Exists(_root))
        {
            Directory.Delete(_root, recursive: true);
        }
    }
    [Fact]
    public async Task InstallsMultiPartLibsAndModelsWithSidecar()
    {
        byte[] libs = Zip(("lib/a.dll", "lib"));
        byte[] models = Zip(("models/m.bin", "model"));
        int split = models.Length / 2;
        var handler = new MapHandler(new()
        {
            ["https://cdn.test/libs.zip"] = libs,
            ["https://cdn.test/models.zip.part001"] = models[..split],
            ["https://cdn.test/models.zip.part002"] = models[split..],
        });
        (ComponentPackageDownloader dl, ComponentStore store) = Create(handler);
        ComponentPackageFile[] pkgs = [Pkg("libs", "libs", libs, 1), Pkg("models", "models", models, 2)];
        string path = await dl.DownloadAndInstallAsync(Spec("lib/a.dll", "models/m.bin"), pkgs, null, CancellationToken.None);
        Assert.True(store.IsInstalled(Id));
        Assert.Equal("lib", await File.ReadAllTextAsync(Path.Join(path, "lib", "a.dll")));
        Assert.Equal("model", await File.ReadAllTextAsync(Path.Join(path, "models", "m.bin")));
        ComponentPackageSidecar sidecar = JsonSerializer.Deserialize<ComponentPackageSidecar>(
            await File.ReadAllTextAsync(Path.Join(path, ComponentPackageDownloader.SidecarFileName)),
            new JsonSerializerOptions { PropertyNameCaseInsensitive = true })!;
        Assert.Equal(["libs", "models"], sidecar.Packages.Select(p => p.PackageId));
        Assert.Equal(Hex(models), sidecar.Packages[1].Sha256);
        Assert.Equal("1.2.1.0", sidecar.RuntimeVersion);
        Assert.Equal(
            ["https://cdn.test/libs.zip", "https://cdn.test/models.zip.part001", "https://cdn.test/models.zip.part002"],
            handler.Requested);
    }
    [Fact]
    public async Task HashMismatch_LeavesNoInstall()
    {
        byte[] libs = Zip(("a.txt", "x"));
        (ComponentPackageDownloader dl, ComponentStore store) = Create(new MapHandler(new() { ["https://cdn.test/libs.zip"] = libs }));
        ComponentPackageFile bad = Pkg("libs", "libs", libs, 1) with { Sha256 = new string('a', 64) };
        await Assert.ThrowsAsync<ComponentPackageIntegrityException>(
            () => dl.DownloadAndInstallAsync(Spec("a.txt"), [bad], null, CancellationToken.None));
        AssertNothingLeft(store);
    }
    [Fact]
    public async Task ArchiveEntryOutsideTheComponent_IsRejectedAndWritesNothingOutside()
    {
        byte[] libs = Zip(("bin/a.txt", "x"), ("../../escaped.txt", "evil"));
        (ComponentPackageDownloader dl, ComponentStore store) = Create(new MapHandler(new() { ["https://cdn.test/libs.zip"] = libs }));

        await Assert.ThrowsAsync<IOException>(
            () => dl.DownloadAndInstallAsync(Spec(), [Pkg("libs", "libs", libs, 1)], null, CancellationToken.None));

        string parentOfRoot = Path.GetDirectoryName(Path.GetFullPath(_root))!;
        Assert.False(File.Exists(Path.Join(parentOfRoot, "escaped.txt")));
        Assert.False(File.Exists(Path.Join(_root, "escaped.txt")));
        AssertNothingLeft(store);
    }

    [Fact]
    public async Task TarGzipPackage_ExtractsFilesAndKeepsSymlinksOnLinux()
    {
        bool withLink = OperatingSystem.IsLinux();
        byte[] libs = TarGz(("lib/libnvARPose.so.1.2.1", "core"), withLink ? ("lib/libnvARPose.so", "->libnvARPose.so.1.2.1") : default);
        (ComponentPackageDownloader dl, ComponentStore store) = Create(new MapHandler(new() { ["https://cdn.test/libs.tar.gz"] = libs }));
        ComponentPackageFile package = Pkg("libs", "libs", libs, 1) with { DownloadUrl = "https://cdn.test/libs.tar.gz" };

        string installed = await dl.DownloadAndInstallAsync(Spec("lib/libnvARPose.so.1.2.1"), [package], null, CancellationToken.None);

        Assert.Equal("core", await File.ReadAllTextAsync(Path.Join(installed, "lib", "libnvARPose.so.1.2.1")));
        if (withLink)
        {
            var link = new FileInfo(Path.Join(installed, "lib", "libnvARPose.so"));
            Assert.Equal("libnvARPose.so.1.2.1", link.LinkTarget);
            Assert.Equal("core", await File.ReadAllTextAsync(link.FullName));
        }

        Assert.True(store.IsInstalled(Id));
    }

    [Fact]
    public async Task TarGzipSymlinkOutsideTheComponent_IsRejectedAndLeavesNoInstall()
    {
        byte[] libs = TarGz(("lib/a.so", "x"), ("lib/escape.so", "->../../../outside.so"));
        (ComponentPackageDownloader dl, ComponentStore store) = Create(new MapHandler(new() { ["https://cdn.test/libs.tar.gz"] = libs }));
        ComponentPackageFile package = Pkg("libs", "libs", libs, 1) with { DownloadUrl = "https://cdn.test/libs.tar.gz" };

        await Assert.ThrowsAnyAsync<IOException>(
            () => dl.DownloadAndInstallAsync(Spec(), [package], null, CancellationToken.None));

        AssertNothingLeft(store);
    }

    [Theory]
    [InlineData("https://cdn.test/libs.tar.gz?sig=abc", true)]
    [InlineData("https://cdn.test/libs.tgz?sig=abc", true)]
    [InlineData("https://cdn.test/libs.zip?sig=abc", false)]
    public void TarGzipDetection_UsesTheUrlPath(string url, bool expected)
    {
        ComponentPackageFile package = Pkg("test", "libs", [], 1) with { DownloadUrl = url };

        Assert.Equal(expected, package.IsTarGzip);
    }

    [Fact]
    public async Task SizeOverrun_LeavesNoInstall()
    {
        byte[] libs = Zip(("a.txt", "x"));
        (ComponentPackageDownloader dl, ComponentStore store) = Create(new MapHandler(new() { ["https://cdn.test/libs.zip"] = libs }));
        ComponentPackageFile bad = Pkg("libs", "libs", libs, 1) with { SizeBytes = libs.Length - 1 };
        ComponentPackageIntegrityException ex = await Assert.ThrowsAsync<ComponentPackageIntegrityException>(
            () => dl.DownloadAndInstallAsync(Spec("a.txt"), [bad], null, CancellationToken.None));
        Assert.Contains("exceeds the declared size", ex.Message, StringComparison.Ordinal);
        AssertNothingLeft(store);
    }
    [Fact]
    public async Task MissingRequiredPath_FailsAndKeepsExistingInstall()
    {
        var seed = new ComponentStore(_root, new NoopLogger());
        string existing = seed.EnsureComponentDirectory(Id);
        await File.WriteAllTextAsync(Path.Join(existing, "old.txt"), "old");
        byte[] libs = Zip(("a.txt", "x"));
        (ComponentPackageDownloader dl, ComponentStore store) = Create(new MapHandler(new() { ["https://cdn.test/libs.zip"] = libs }));
        await Assert.ThrowsAsync<InvalidOperationException>(
            () => dl.DownloadAndInstallAsync(Spec("missing.bin"), [Pkg("libs", "libs", libs, 1)], null, CancellationToken.None));
        Assert.True(File.Exists(Path.Join(store.GetComponentDirectory(Id), "old.txt")));
        Assert.False(Directory.Exists(store.GetComponentDirectory(Id) + ".staging"));
    }
    [Fact]
    public async Task PlaceholderPackage_IsRefusedBeforeAnyRequest()
    {
        var handler = new MapHandler([]);
        (ComponentPackageDownloader dl, _) = Create(handler);
        ComponentPackageFile placeholder = new("p", "libs", "linux", "x64", null, "https://cdn.test/p.zip", new string('0', 64), 0, 1, "1", "https://l", Distribution: ComponentPackageFile.DistributionEnabled);
        InvalidOperationException ex = await Assert.ThrowsAsync<InvalidOperationException>(
            () => dl.DownloadAndInstallAsync(Spec(), [placeholder], null, CancellationToken.None));
        Assert.Contains("not yet published", ex.Message, StringComparison.Ordinal);
        Assert.Empty(handler.Requested);
    }

    [Fact]
    public async Task CorruptCachedArchive_IsDiscardedAndRefetchedOnRetry()
    {
        byte[] libs = Zip(("a.txt", "x"));
        var handler = new MapHandler(new() { ["https://cdn.test/libs.zip"] = libs });
        (ComponentPackageDownloader dl, ComponentStore store) = Create(handler);
        ComponentPackageFile pkg = Pkg("libs", "libs", libs, 1);
        SeedCorruptCache(store, pkg);
        await Assert.ThrowsAsync<ComponentPackageIntegrityException>(
            () => dl.DownloadAndInstallAsync(Spec("a.txt"), [pkg], null, CancellationToken.None));
        Assert.Empty(handler.Requested);
        AssertNothingLeft(store);
        string path = await dl.DownloadAndInstallAsync(Spec("a.txt"), [pkg], null, CancellationToken.None);
        Assert.Equal("x", await File.ReadAllTextAsync(Path.Join(path, "a.txt")));
        Assert.Equal(["https://cdn.test/libs.zip"], handler.Requested);
    }

    [Fact]
    public async Task InterruptedDownload_KeepsCompletedPartsAndResumes()
    {
        byte[] models = Zip(("models/m.bin", "model"));
        int split = models.Length / 2;
        var handler = new MapHandler(new()
        {
            ["https://cdn.test/models.zip.part001"] = models[..split],
            ["https://cdn.test/models.zip.part002"] = models[split..],
        });
        handler.FailOnce.Add("https://cdn.test/models.zip.part002");
        (ComponentPackageDownloader dl, ComponentStore store) = Create(handler);
        ComponentPackageFile pkg = Pkg("models", "models", models, 2);
        await Assert.ThrowsAsync<HttpRequestException>(
            () => dl.DownloadAndInstallAsync(Spec("models/m.bin"), [pkg], null, CancellationToken.None));
        string cache = ResumablePartTransfer.GetCacheDirectory(store.RootDirectory, ToRequest(pkg));
        Assert.True(File.Exists(Path.Join(cache, "part001.done")));
        Assert.False(store.IsInstalled(Id));
        string path = await dl.DownloadAndInstallAsync(Spec("models/m.bin"), [pkg], null, CancellationToken.None);
        Assert.Equal("model", await File.ReadAllTextAsync(Path.Join(path, "models", "m.bin")));
        Assert.Equal(
            ["https://cdn.test/models.zip.part001", "https://cdn.test/models.zip.part002", "https://cdn.test/models.zip.part002"],
            handler.Requested);
        Assert.False(Directory.Exists(cache));
    }

    [Fact]
    public async Task NonIntegrityInvalidOperation_KeepsCompletedPartsForResume()
    {
        byte[] models = Zip(("models/m.bin", "model"));
        int split = models.Length / 2;
        var handler = new MapHandler(new()
        {
            ["https://cdn.test/models.zip.part001"] = models[..split],
            ["https://cdn.test/models.zip.part002"] = models[split..],
        });
        handler.ThrowOnce.Add("https://cdn.test/models.zip.part002");
        (ComponentPackageDownloader dl, ComponentStore store) = Create(handler);
        ComponentPackageFile pkg = Pkg("models", "models", models, 2);
        InvalidOperationException ex = await Assert.ThrowsAsync<InvalidOperationException>(
            () => dl.DownloadAndInstallAsync(Spec("models/m.bin"), [pkg], null, CancellationToken.None));
        Assert.IsNotType<ComponentPackageIntegrityException>(ex);
        string cache = ResumablePartTransfer.GetCacheDirectory(store.RootDirectory, ToRequest(pkg));
        Assert.True(File.Exists(Path.Join(cache, "part001.done")));
        await dl.DownloadAndInstallAsync(Spec("models/m.bin"), [pkg], null, CancellationToken.None);
        Assert.Equal(1, handler.Requested.Count(static url => url.EndsWith(".part001", StringComparison.Ordinal)));
    }

    [Fact]
    public async Task InterruptedSecondArchive_ReusesTheFirstVerifiedArchive()
    {
        byte[] libs = Zip(("lib/a.dll", "lib"));
        byte[] models = Zip(("models/m.bin", "model"));
        const string libsUrl = "https://cdn.test/libs.zip";
        const string modelsUrl = "https://cdn.test/models.zip";
        var handler = new MapHandler(new() { [libsUrl] = libs, [modelsUrl] = models });
        handler.FailOnce.Add(modelsUrl);
        (ComponentPackageDownloader dl, _) = Create(handler);
        ComponentPackageFile[] packages = [Pkg("libs", "libs", libs, 1), Pkg("models", "models", models, 1)];
        ComponentPackageSpec spec = Spec("lib/a.dll", "models/m.bin");

        await Assert.ThrowsAsync<HttpRequestException>(
            () => dl.DownloadAndInstallAsync(spec, packages, null, CancellationToken.None));
        await dl.DownloadAndInstallAsync(spec, packages, null, CancellationToken.None);

        Assert.Equal(1, handler.Requested.Count(url => url == libsUrl));
        Assert.Equal(2, handler.Requested.Count(url => url == modelsUrl));
    }

    [Fact]
    public async Task ShortPartialResponses_ContinueUntilTheWholePartIsDownloaded()
    {
        byte[] archive = Zip(("models/m.bin", "model"));
        var handler = new ShortRangeHandler(archive);
        (ComponentPackageDownloader dl, _) = Create(handler);
        ComponentPackageFile package = Pkg("models", "models", archive, 1);

        await dl.DownloadAndInstallAsync(Spec("models/m.bin"), [package], null, CancellationToken.None);

        Assert.Equal(3, handler.RequestedStarts.Count);
        Assert.Equal(0, handler.RequestedStarts[0]);
        Assert.Equal(handler.ChunkSize, handler.RequestedStarts[1]);
        Assert.Equal(handler.ChunkSize * 2, handler.RequestedStarts[2]);
    }

    private static PartTransferRequest ToRequest(ComponentPackageFile pkg) =>
        new(Id, pkg.PackageId, pkg.DownloadUrl, pkg.RuntimeVersion, pkg.PartCount, pkg.SizeBytes, pkg.Sha256, static (_, _) => Task.CompletedTask);

    /// <summary>A finished single-part cache whose archive has the right length but a flipped byte.</summary>
    private static void SeedCorruptCache(ComponentStore store, ComponentPackageFile pkg)
    {
        string cache = ResumablePartTransfer.GetCacheDirectory(store.RootDirectory, ToRequest(pkg));
        Directory.CreateDirectory(cache);
        byte[] bytes = new byte[pkg.SizeBytes];
        bytes[0] = 1;
        File.WriteAllBytes(Path.Join(cache, ResumablePartTransfer.ArchiveFileName), bytes);
        File.WriteAllText(Path.Join(cache, "part001.done"), pkg.SizeBytes.ToString(System.Globalization.CultureInfo.InvariantCulture));
    }

    private void AssertNothingLeft(ComponentStore store)
    {
        Assert.False(store.IsInstalled(Id));
        Assert.False(Directory.Exists(store.GetComponentDirectory(Id)));
        Assert.Empty(Directory.EnumerateFileSystemEntries(_root));
    }
    private (ComponentPackageDownloader, ComponentStore) Create(HttpMessageHandler handler)
    {
        var store = new ComponentStore(_root, new NoopLogger());
        var client = new HttpClient(handler);
        _clients.Add(client);
        return (new ComponentPackageDownloader(store, client, new NoopLogger()), store);
    }
    private static ComponentPackageSpec Spec(params string[] required) =>
        new(Id, ComponentPackageSpec.VariantArchivesInstaller, null, required, []);
    private static ComponentPackageFile Pkg(string id, string role, byte[] archive, int parts) =>
        new(id, role, "linux", "x64", role == "models" ? 86 : null, $"https://cdn.test/{id}.zip", Hex(archive), archive.Length, parts, "1.2.1.0", "https://l", Distribution: ComponentPackageFile.DistributionEnabled);
    private static string Hex(byte[] data) => Convert.ToHexString(SHA256.HashData(data)).ToLowerInvariant();
    /// <summary>A gzip tar; an entry whose content starts with "->" is a symlink to the rest.</summary>
    private static byte[] TarGz(params (string Name, string Content)[] entries)
    {
        using var ms = new MemoryStream();
        using (var gzip = new GZipStream(ms, CompressionLevel.Fastest, leaveOpen: true))
        using (var tar = new TarWriter(gzip, TarEntryFormat.Pax, leaveOpen: true))
        {
            foreach ((string name, string content) in entries.Where(static e => e.Name is not null))
            {
                if (content.StartsWith("->", StringComparison.Ordinal))
                {
                    tar.WriteEntry(new PaxTarEntry(TarEntryType.SymbolicLink, name) { LinkName = content[2..] });
                    continue;
                }

                var entry = new PaxTarEntry(TarEntryType.RegularFile, name)
                {
                    DataStream = new MemoryStream(System.Text.Encoding.UTF8.GetBytes(content)),
                };
                tar.WriteEntry(entry);
            }
        }

        return ms.ToArray();
    }

    private static byte[] Zip(params (string Name, string Content)[] files)
    {
        using var ms = new MemoryStream();
        using (var zip = new ZipArchive(ms, ZipArchiveMode.Create, leaveOpen: true))
        {
            foreach ((string name, string content) in files)
            {
                using var w = new StreamWriter(zip.CreateEntry(name).Open());
                w.Write(content);
            }
        }
        return ms.ToArray();
    }
    private sealed class MapHandler(Dictionary<string, byte[]> map) : HttpMessageHandler
    {
        private static readonly HttpResponseMessage ServiceUnavailableResponse = new(HttpStatusCode.ServiceUnavailable);
        private static readonly HttpResponseMessage NotFoundResponse = new(HttpStatusCode.NotFound);

        public List<string> Requested { get; } = [];
        public HashSet<string> FailOnce { get; } = [];
        public HashSet<string> ThrowOnce { get; } = [];
        protected override Task<HttpResponseMessage> SendAsync(HttpRequestMessage request, CancellationToken cancellationToken)
        {
            string url = request.RequestUri!.AbsoluteUri;
            Requested.Add(url);
            if (FailOnce.Remove(url))
            {
                return Task.FromResult(ServiceUnavailableResponse);
            }
            if (ThrowOnce.Remove(url))
            {
                // An InvalidOperationException that is not an integrity failure (e.g. from the HTTP stack).
                throw new InvalidOperationException("handler failure");
            }
            return Task.FromResult(map.TryGetValue(url, out byte[]? c)
                ? CreateResponse(HttpStatusCode.OK, c)
                : NotFoundResponse);
        }

        private static HttpResponseMessage CreateResponse(HttpStatusCode statusCode, byte[]? content = null) =>
            new(statusCode) { Content = content is null ? null : new ByteArrayContent(content) };
    }

    private sealed class ShortRangeHandler(byte[] archive) : HttpMessageHandler
    {
        public int ChunkSize { get; } = Math.Max(1, (archive.Length + 2) / 3);
        public List<long> RequestedStarts { get; } = [];

        protected override Task<HttpResponseMessage> SendAsync(HttpRequestMessage request, CancellationToken cancellationToken)
        {
            long start = request.Headers.Range?.Ranges.Single().From ?? 0;
            RequestedStarts.Add(start);
            long end = Math.Min(start + ChunkSize - 1, archive.Length - 1);
            return Task.FromResult(CreatePartialResponse(start, end));
        }

        private HttpResponseMessage CreatePartialResponse(long start, long end) =>
            new(HttpStatusCode.PartialContent)
            {
                Content = new PartialByteArrayContent(
                    archive.AsMemory((int)start, checked((int)(end - start + 1))).ToArray(),
                    start,
                    end,
                    archive.Length),
            };

        private sealed class PartialByteArrayContent : ByteArrayContent
        {
            public PartialByteArrayContent(byte[] bytes, long start, long end, long length) : base(bytes)
            {
                Headers.ContentRange = new System.Net.Http.Headers.ContentRangeHeaderValue(start, end, length);
            }
        }
    }
    private sealed class NoopLogger : IApplicationLogger
    {
        public void LogDebug(string message) { }
        public void LogInformation(string message) { }
        public void LogWarning(string message, Exception? exception = null) { }
        public void LogError(string message, Exception? exception = null) { }
    }
}
