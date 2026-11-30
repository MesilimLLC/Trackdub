using System.IO.Compression;
using System.Net;
using System.Net.Sockets;
using System.Security.Cryptography;
using Trackdub.Inference.Onnx.Runtime;

namespace Trackdub.Inference.Onnx.Tests;

public sealed class WindowsNvidiaRuntimeAcquisitionTests : IDisposable
{
    private const string Marker = "runtime_1.dll";

    private readonly string _root = Path.Join(Path.GetTempPath(), "trackdub-nvidia-test-" + Guid.NewGuid().ToString("N"));
    private readonly Dictionary<string, byte[]> _files = new(StringComparer.Ordinal);
    private readonly List<string> _requests = [];
    private readonly Dictionary<string, Func<HttpListenerResponse, Task>> _responders = new(StringComparer.Ordinal);
    private readonly TaskCompletionSource _releaseStalledResponses =
        new(TaskCreationOptions.RunContinuationsAsynchronously);
    private readonly HttpListener _server = new();
    private readonly string _baseUrl;

    public WindowsNvidiaRuntimeAcquisitionTests()
    {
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
        var artifact = Publish("unused.zip", Zip("pkg/bin/x64/" + Marker));

        string installed = await WindowsNvidiaRuntimeAcquisition.EnsureGroupAsync(
            Group(artifact),
            licenseAccepted: false,
            progress: null,
            TestContext.Current.CancellationToken);

        Assert.Equal(TargetDir, installed);
        Assert.Empty(_requests);
    }

    [Fact]
    public async Task Missing_license_acceptance_fails_before_any_download()
    {
        var artifact = Publish("licensed.zip", Zip("pkg/bin/x64/" + Marker));

        InvalidOperationException error = await Assert.ThrowsAsync<InvalidOperationException>(
            () => WindowsNvidiaRuntimeAcquisition.EnsureGroupAsync(
                Group(artifact),
                licenseAccepted: false,
                progress: null,
                TestContext.Current.CancellationToken));

        Assert.Contains("--accept-license", error.Message, StringComparison.Ordinal);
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

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public async Task Silent_server_fails_the_download_and_installs_nothing(bool sendFirstBytes)
    {
        var artifact = Publish("stalled.zip", Zip("pkg/bin/x64/" + Marker));
        _responders["/stalled.zip"] = async response =>
        {
            if (sendFirstBytes)
            {
                byte[] content = _files["/stalled.zip"];
                response.ContentLength64 = content.Length;
                await response.OutputStream.WriteAsync(content.AsMemory(0, content.Length / 2));
                await response.OutputStream.FlushAsync();
            }

            await _releaseStalledResponses.Task;
        };

        IOException error = await Assert.ThrowsAsync<IOException>(
            () => InstallAsync(Group(TimeSpan.FromSeconds(2), artifact))
                .WaitAsync(TimeSpan.FromSeconds(30), TestContext.Current.CancellationToken));

        Assert.Contains("no response for", error.Message, StringComparison.Ordinal);
        AssertNothingInstalled();
    }

    [Fact]
    public async Task Slow_download_outlasting_the_stall_timeout_succeeds_while_data_keeps_arriving()
    {
        var artifact = Publish("slow.zip", Zip("pkg/bin/x64/" + Marker));
        _responders["/slow.zip"] = async response =>
        {
            byte[] content = _files["/slow.zip"];
            response.ContentLength64 = content.Length;
            const int Chunks = 8;
            for (int i = 0; i < Chunks; i++)
            {
                await Task.Delay(TimeSpan.FromMilliseconds(400));
                int start = content.Length * i / Chunks;
                int end = content.Length * (i + 1) / Chunks;
                await response.OutputStream.WriteAsync(content.AsMemory(start, end - start));
                await response.OutputStream.FlushAsync();
            }
        };

        await InstallAsync(Group(TimeSpan.FromSeconds(2), artifact));

        Assert.True(File.Exists(Path.Join(TargetDir, Marker)));
        AssertNoStagingLeft();
    }

    [Fact]
    public async Task Concurrent_installs_of_one_group_download_once()
    {
        var artifact = Publish("slow.zip", Zip("pkg/bin/x64/" + Marker));
        _responders["/slow.zip"] = async response =>
        {
            byte[] content = _files["/slow.zip"];
            response.ContentLength64 = content.Length;
            const int Chunks = 4;
            for (int i = 0; i < Chunks; i++)
            {
                await Task.Delay(TimeSpan.FromMilliseconds(200));
                int start = content.Length * i / Chunks;
                int end = content.Length * (i + 1) / Chunks;
                await response.OutputStream.WriteAsync(content.AsMemory(start, end - start));
                await response.OutputStream.FlushAsync();
            }
        };
        WindowsNvidiaRuntimeAcquisition.Group group = Group(artifact);
        CancellationToken token = TestContext.Current.CancellationToken;

        string[] installed = await Task.WhenAll(
            WindowsNvidiaRuntimeAcquisition.EnsureGroupAsync(group, licenseAccepted: true, progress: null, token),
            WindowsNvidiaRuntimeAcquisition.EnsureGroupAsync(group, licenseAccepted: true, progress: null, token));

        Assert.Equal([TargetDir, TargetDir], installed);
        Assert.Equal(1, _requests.Count(p => p == "/slow.zip"));
        Assert.True(File.Exists(Path.Join(TargetDir, Marker)));
        AssertNoStagingLeft();
    }

    [Fact]
    public async Task Lock_wait_timeout_fails_without_downloading()
    {
        var artifact = Publish("locked.zip", Zip("pkg/bin/x64/" + Marker));
        string lockPath = TargetDir + ".install.lock";
        Directory.CreateDirectory(Path.GetDirectoryName(lockPath)!);
        await using var held = new FileStream(lockPath, FileMode.OpenOrCreate, FileAccess.ReadWrite, FileShare.None);
        WindowsNvidiaRuntimeAcquisition.Group group = Group(artifact, TimeSpan.FromMilliseconds(300));

        IOException error = await Assert.ThrowsAsync<IOException>(() => InstallAsync(group));

        Assert.Contains("install lock", error.Message, StringComparison.Ordinal);
        Assert.Empty(_requests);
    }

    [Fact]
    public async Task Busy_install_lock_reports_the_wait_once()
    {
        var artifact = Publish("busy.zip", Zip("pkg/bin/x64/" + Marker));
        string lockPath = TargetDir + ".install.lock";
        Directory.CreateDirectory(Path.GetDirectoryName(lockPath)!);
        await using var held = new FileStream(lockPath, FileMode.OpenOrCreate, FileAccess.ReadWrite, FileShare.None);
        var progress = new RecordingProgress();

        await Assert.ThrowsAsync<IOException>(
            () => WindowsNvidiaRuntimeAcquisition.EnsureGroupAsync(
                Group(artifact, TimeSpan.FromMilliseconds(900)),
                licenseAccepted: true,
                progress,
                TestContext.Current.CancellationToken));

        string message = Assert.Single(progress.Messages);
        Assert.Contains("Waiting for another Trackdub install of test runtime", message, StringComparison.Ordinal);
        Assert.Empty(_requests);
    }

    [Fact]
    public async Task Non_sharing_lock_failure_fails_fast_without_retrying()
    {
        var artifact = Publish("diskfull.zip", Zip("pkg/bin/x64/" + Marker));
        int diskFullErrorCode = OperatingSystem.IsWindows() ? 112 : 28;
        var diskFull = new IOException(
            "There is not enough space on the disk.",
            unchecked((int)(0x80070000 | diskFullErrorCode)));
        int attempts = 0;
        var group = new WindowsNvidiaRuntimeAcquisition.Group
        {
            LockWaitTimeout = TimeSpan.FromSeconds(30),
            DisplayName = "test runtime",
            ArchiveBinaryFolder = "bin/x64",
            MarkerPattern = Marker,
            TargetDir = () => TargetDir,
            Artifacts = [artifact],
            OpenLock = _ =>
            {
                attempts++;
                throw diskFull;
            },
        };

        IOException error = await Assert.ThrowsAsync<IOException>(
            () => InstallAsync(group).WaitAsync(TimeSpan.FromSeconds(10), TestContext.Current.CancellationToken));

        Assert.Same(diskFull, error);
        Assert.Equal(1, attempts);
        Assert.Empty(_requests);
    }

    [Fact]
    public async Task Access_denied_lock_failure_fails_fast_without_waiting()
    {
        var artifact = Publish("access-denied.zip", Zip("pkg/bin/x64/" + Marker));
        var accessDenied = new UnauthorizedAccessException("Access to the install lock was denied.");
        int attempts = 0;
        var progress = new RecordingProgress();
        var group = new WindowsNvidiaRuntimeAcquisition.Group
        {
            DisplayName = "test runtime",
            ArchiveBinaryFolder = "bin/x64",
            MarkerPattern = Marker,
            TargetDir = () => TargetDir,
            Artifacts = [artifact],
            OpenLock = _ =>
            {
                attempts++;
                throw accessDenied;
            },
        };

        UnauthorizedAccessException error = await Assert.ThrowsAsync<UnauthorizedAccessException>(
            () => WindowsNvidiaRuntimeAcquisition.EnsureGroupAsync(
                    group,
                    licenseAccepted: true,
                    progress,
                    TestContext.Current.CancellationToken)
                .WaitAsync(TimeSpan.FromSeconds(5), TestContext.Current.CancellationToken));

        Assert.Same(accessDenied, error);
        Assert.Equal(1, attempts);
        Assert.Empty(progress.Messages);
        Assert.Empty(_requests);
    }

    [Fact]
    public void Lock_contention_classification_matches_platform_error_codes()
    {
        if (OperatingSystem.IsWindows())
        {
            Assert.True(WindowsNvidiaRuntimeAcquisition.IsLockContention(
                new IOException("Sharing violation.", unchecked((int)0x80070020))));
            Assert.True(WindowsNvidiaRuntimeAcquisition.IsLockContention(
                new IOException("Lock violation.", unchecked((int)0x80070021))));
            Assert.False(WindowsNvidiaRuntimeAcquisition.IsLockContention(
                new IOException("Disk full.", unchecked((int)0x80070070))));
        }
        else
        {
            Assert.True(WindowsNvidiaRuntimeAcquisition.IsLockContention(
                new IOException("Linux would-block.", unchecked((int)0x8007000B))));
            Assert.True(WindowsNvidiaRuntimeAcquisition.IsLockContention(
                new IOException("BSD would-block.", unchecked((int)0x80070023))));
            Assert.False(WindowsNvidiaRuntimeAcquisition.IsLockContention(
                new IOException("Disk full.", unchecked((int)0x8007001C))));
        }
    }

    [Fact]
    public void Access_denied_is_not_lock_contention()
    {
        Assert.False(WindowsNvidiaRuntimeAcquisition.IsLockContention(new UnauthorizedAccessException()));
    }

    [Fact]
    public async Task Caller_cancellation_during_a_silent_download_is_reported_as_cancellation()
    {
        var artifact = Publish("cancelled.zip", Zip("pkg/bin/x64/" + Marker));
        using var caller = CancellationTokenSource.CreateLinkedTokenSource(TestContext.Current.CancellationToken);
        _responders["/cancelled.zip"] = async _ =>
        {
            await caller.CancelAsync();
            await _releaseStalledResponses.Task;
        };

        await Assert.ThrowsAnyAsync<OperationCanceledException>(
            () => WindowsNvidiaRuntimeAcquisition.EnsureGroupAsync(Group(artifact), licenseAccepted: true, progress: null, caller.Token));

        AssertNothingInstalled();
    }

    public void Dispose()
    {
        _releaseStalledResponses.TrySetResult();
        _server.Close();
        if (Directory.Exists(_root))
        {
            Directory.Delete(_root, recursive: true);
        }
    }

    private static Task<string> InstallAsync(WindowsNvidiaRuntimeAcquisition.Group group) =>
        WindowsNvidiaRuntimeAcquisition.EnsureGroupAsync(group, licenseAccepted: true, progress: null, TestContext.Current.CancellationToken);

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

    private WindowsNvidiaRuntimeAcquisition.Group Group(
        WindowsNvidiaRuntimeAcquisition.Artifact artifact,
        TimeSpan lockWaitTimeout) =>
        new()
        {
            LockWaitTimeout = lockWaitTimeout,
            DisplayName = "test runtime",
            ArchiveBinaryFolder = "bin/x64",
            MarkerPattern = Marker,
            TargetDir = () => TargetDir,
            Artifacts = [artifact],
        };

    private WindowsNvidiaRuntimeAcquisition.Group Group(params WindowsNvidiaRuntimeAcquisition.Artifact[] artifacts) =>
        Group(TimeSpan.FromSeconds(30), artifacts);

    private WindowsNvidiaRuntimeAcquisition.Group Group(
        TimeSpan stallTimeout,
        params WindowsNvidiaRuntimeAcquisition.Artifact[] artifacts) =>
        new()
        {
            StallTimeout = stallTimeout,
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

    // Progress<T> posts callbacks asynchronously, so assertions on it would race.
    private sealed class RecordingProgress : IProgress<string>
    {
        public List<string> Messages { get; } = [];

        public void Report(string value) => Messages.Add(value);
    }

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
            if (_responders.TryGetValue(path, out Func<HttpListenerResponse, Task>? respond))
            {
                await respond(context.Response);
            }
            else if (_files.TryGetValue(path, out byte[]? content))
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
