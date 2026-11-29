using System.IO.Compression;
using System.Net;
using System.Net.Sockets;
using System.Security.Cryptography;
using Trackdub.Inference.Onnx.Runtime;

namespace Trackdub.Inference.Onnx.Tests;

[CollectionDefinition(nameof(NvidiaLicenseEnvironmentCollection), DisableParallelization = true)]
public sealed class NvidiaLicenseEnvironmentCollection;

[Collection(nameof(NvidiaLicenseEnvironmentCollection))]
public sealed class WindowsNvidiaRuntimeAcquisitionTests : IDisposable
{
    private const string Marker = "runtime_1.dll";

    private readonly string _root = Path.Join(Path.GetTempPath(), "trackdub-nvidia-test-" + Guid.NewGuid().ToString("N"));
    private readonly string? _previousAcceptance =
        Environment.GetEnvironmentVariable(WindowsNvidiaRuntimeAcquisition.LicenseAcceptanceVariable);
    private readonly Dictionary<string, byte[]> _files = new(StringComparer.Ordinal);
    private readonly List<string> _requests = [];
    private readonly HttpListener _server = new();
    private readonly string _baseUrl;

    public WindowsNvidiaRuntimeAcquisitionTests()
    {
        SetAcceptance("1");
        var portProbe = new TcpListener(IPAddress.Loopback, 0);
        portProbe.Start();
        int port = ((IPEndPoint)portProbe.LocalEndpoint).Port;
        portProbe.Stop();
        _baseUrl = $"http://localhost:{port}/";
        _server.Prefixes.Add(_baseUrl);
        _server.Start();
        _ = ServeAsync();
    }

    private string TargetDir => Path.Join(_root, "group", "bin");

    [Fact]
    public async Task Install_merges_only_the_binary_folder_dlls_of_every_archive()
    {
        var first = Publish("first.zip", Zip("pkg/bin/x64/" + Marker, "pkg/bin/x64/readme.txt", "pkg/lib/other.dll"));
        var second = Publish("second.zip", Zip("pkg2/bin/x64/second.dll"));

        string installed = await InstallAsync(Group(first, second));

        Assert.Equal(TargetDir, installed);
        Assert.Equal(
            [Marker, "second.dll"],
            Directory.GetFiles(TargetDir).Select(Path.GetFileName).Order(StringComparer.Ordinal));
        AssertNoStagingLeft();
    }

    [Fact]
    public async Task Installed_group_is_returned_without_download_or_license_acceptance()
    {
        Directory.CreateDirectory(TargetDir);
        await File.WriteAllTextAsync(Path.Join(TargetDir, Marker), "x", TestContext.Current.CancellationToken);
        SetAcceptance(null);
        var artifact = Publish("unused.zip", Zip("pkg/bin/x64/" + Marker));

        string installed = await InstallAsync(Group(artifact));

        Assert.Equal(TargetDir, installed);
        Assert.Empty(_requests);
    }

    [Fact]
    public async Task Missing_license_acceptance_fails_before_any_download()
    {
        SetAcceptance(null);
        var artifact = Publish("licensed.zip", Zip("pkg/bin/x64/" + Marker));

        InvalidOperationException error =
            await Assert.ThrowsAsync<InvalidOperationException>(() => InstallAsync(Group(artifact)));

        Assert.Contains(WindowsNvidiaRuntimeAcquisition.LicenseAcceptanceVariable, error.Message, StringComparison.Ordinal);
        Assert.Empty(_requests);
        Assert.False(Directory.Exists(_root));
    }

    [Fact]
    public async Task Size_mismatch_installs_nothing()
    {
        var artifact = Publish("short.zip", Zip("pkg/bin/x64/" + Marker), sizeOffset: 1);

        InvalidDataException error = await Assert.ThrowsAsync<InvalidDataException>(() => InstallAsync(Group(artifact)));

        Assert.Contains("Size mismatch", error.Message, StringComparison.Ordinal);
        AssertNothingInstalled();
    }

    [Fact]
    public async Task Hash_mismatch_installs_nothing()
    {
        var artifact = Publish("tampered.zip", Zip("pkg/bin/x64/" + Marker), sha256: new string('0', 64));

        InvalidDataException error = await Assert.ThrowsAsync<InvalidDataException>(() => InstallAsync(Group(artifact)));

        Assert.Contains("SHA-256 mismatch", error.Message, StringComparison.Ordinal);
        AssertNothingInstalled();
    }

    [Fact]
    public async Task Failed_later_archive_leaves_no_partial_install()
    {
        var good = Publish("good.zip", Zip("pkg/bin/x64/" + Marker));
        var absent = new WindowsNvidiaRuntimeAcquisition.Artifact
        {
            Url = _baseUrl + "absent.zip",
            SizeBytes = 1,
            Sha256 = new string('0', 64),
        };

        await Assert.ThrowsAsync<HttpRequestException>(() => InstallAsync(Group(good, absent)));

        AssertNothingInstalled();
    }

    [Fact]
    public async Task Archive_without_the_marker_installs_nothing()
    {
        var artifact = Publish("layout.zip", Zip("pkg/bin/x64/unrelated.dll"));

        InvalidDataException error = await Assert.ThrowsAsync<InvalidDataException>(() => InstallAsync(Group(artifact)));

        Assert.Contains(Marker, error.Message, StringComparison.Ordinal);
        AssertNothingInstalled();
    }

    [Fact]
    public async Task Incomplete_target_directory_is_replaced()
    {
        Directory.CreateDirectory(TargetDir);
        await File.WriteAllTextAsync(Path.Join(TargetDir, "stale.dll"), "x", TestContext.Current.CancellationToken);
        var artifact = Publish("fresh.zip", Zip("pkg/bin/x64/" + Marker));

        await InstallAsync(Group(artifact));

        Assert.Equal([Marker], Directory.GetFiles(TargetDir).Select(Path.GetFileName));
    }

    public void Dispose()
    {
        SetAcceptance(_previousAcceptance);
        _server.Close();
        if (Directory.Exists(_root))
        {
            Directory.Delete(_root, recursive: true);
        }
    }

    private static void SetAcceptance(string? value) =>
        Environment.SetEnvironmentVariable(WindowsNvidiaRuntimeAcquisition.LicenseAcceptanceVariable, value);

    private static Task<string> InstallAsync(WindowsNvidiaRuntimeAcquisition.Group group) =>
        WindowsNvidiaRuntimeAcquisition.EnsureGroupAsync(group, TestContext.Current.CancellationToken);

    private static byte[] Zip(params string[] entryNames)
    {
        using var buffer = new MemoryStream();
        using (var archive = new ZipArchive(buffer, ZipArchiveMode.Create, leaveOpen: true))
        {
            foreach (string name in entryNames)
            {
                using var writer = new StreamWriter(archive.CreateEntry(name).Open());
                writer.Write(name);
            }
        }

        return buffer.ToArray();
    }

    private WindowsNvidiaRuntimeAcquisition.Group Group(params WindowsNvidiaRuntimeAcquisition.Artifact[] artifacts) =>
        new()
        {
            DisplayName = "test runtime",
            ArchiveBinaryFolder = "bin/x64",
            MarkerPattern = Marker,
            TargetDir = () => TargetDir,
            Artifacts = artifacts,
        };

    private WindowsNvidiaRuntimeAcquisition.Artifact Publish(
        string name,
        byte[] content,
        long sizeOffset = 0,
        string? sha256 = null)
    {
        _files["/" + name] = content;
        return new WindowsNvidiaRuntimeAcquisition.Artifact
        {
            Url = _baseUrl + name,
            SizeBytes = content.Length + sizeOffset,
            Sha256 = sha256 ?? Convert.ToHexString(SHA256.HashData(content)).ToLowerInvariant(),
        };
    }

    private void AssertNothingInstalled()
    {
        Assert.False(Directory.Exists(TargetDir));
        AssertNoStagingLeft();
    }

    private void AssertNoStagingLeft() =>
        Assert.Empty(Directory.GetDirectories(Path.Join(_root, "group"), "*.staging-*"));

    private async Task ServeAsync()
    {
        while (_server.IsListening)
        {
            HttpListenerContext context;
            try
            {
                context = await _server.GetContextAsync();
            }
            catch (Exception ex) when (ex is HttpListenerException or ObjectDisposedException)
            {
                return;
            }

            string path = context.Request.Url!.AbsolutePath;
            _requests.Add(path);
            if (_files.TryGetValue(path, out byte[]? content))
            {
                context.Response.ContentLength64 = content.Length;
                await context.Response.OutputStream.WriteAsync(content);
            }
            else
            {
                context.Response.StatusCode = (int)HttpStatusCode.NotFound;
            }

            context.Response.Close();
        }
    }
}
