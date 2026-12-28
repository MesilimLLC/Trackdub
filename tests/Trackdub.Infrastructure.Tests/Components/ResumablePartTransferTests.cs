using System.IO.Compression;
using System.Net;
using System.Net.Http.Headers;
using System.Security.Cryptography;
using Trackdub.Contracts;
using Trackdub.Infrastructure.Components;
using Trackdub.Infrastructure.Components.NvidiaAfx;

namespace Trackdub.Infrastructure.Tests.Components;

public sealed class ResumablePartTransferTests : IDisposable
{
    private readonly string _root = Path.Join(Path.GetTempPath(), $"trackdub-rpt-{Guid.NewGuid():N}");
    private readonly List<HttpClient> _clients = [];

    public ResumablePartTransferTests() => Directory.CreateDirectory(_root);

    private static CancellationToken Ct => TestContext.Current.CancellationToken;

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
    public async Task InterruptedPart_ResumesWithRangeOnTheNextRun_AndAssemblesTheExactBytes()
    {
        byte[] archive = Bytes(10_000);
        byte[][] parts = Split(archive, 2);
        bool dropOnce = true;
        var handler = new ScriptedHandler(request =>
        {
            int index = PartIndex(request);
            long from = request.Headers.Range?.Ranges.Single().From ?? 0;
            if (index == 2 && dropOnce)
            {
                dropOnce = false;
                return Full(parts[1], failAfter: 1_000);
            }

            return from > 0 ? Partial(parts[index - 1], from) : Full(parts[index - 1]);
        });
        var authorizer = new CountingAuthorizer();
        PartTransferRequest request = Request(archive, partCount: 2);
        string cache = ResumablePartTransfer.GetCacheDirectory(_root, request);
        string destination = Path.Join(_root, "out", "archive.zip");

        await Assert.ThrowsAsync<IOException>(
            () => Transfer(handler, authorizer).DownloadAsync(request, cache, destination, null, Ct));
        Assert.True(File.Exists(Path.Join(cache, "part001.done")));
        Assert.Equal(parts[0].Length + 1_000, new FileInfo(Path.Join(cache, ResumablePartTransfer.ArchiveFileName)).Length);

        // A new transfer stands in for the next process run: it reuses the cache on disk.
        await Transfer(handler, authorizer).DownloadAsync(request, cache, destination, null, Ct);

        Assert.Equal(Hex(archive), Hex(await File.ReadAllBytesAsync(destination, Ct)));
        HttpRequestMessage resumed = handler.Requests[^1];
        Assert.Equal(2, PartIndex(resumed));
        Assert.Equal(1_000, resumed.Headers.Range!.Ranges.Single().From);
        Assert.Equal(1, handler.Requests.Count(r => PartIndex(r) == 1));
    }

    [Fact]
    public async Task FullBodyInsteadOfPartial_RestartsThePart()
    {
        // Server ignores Range and sends the whole part again.
        ScriptedHandler handler = await ResumeAfterDropAsync(static (_, archive) => Full(archive));

        Assert.Equal(1_500, handler.Requests[^1].Headers.Range!.Ranges.Single().From);
    }

    [Fact]
    public async Task PartialContentForAnotherOffset_RestartsThePartWithoutSplicingBytes()
    {
        // Asked for bytes 1500-, the server answers 206 from byte 0: those bytes must not be appended.
        ScriptedHandler handler = await ResumeAfterDropAsync(static (request, archive) =>
            request.Headers.Range is null ? Full(archive) : Partial(archive, 0));

        Assert.Equal(1_500, handler.Requests[^2].Headers.Range!.Ranges.Single().From);
        Assert.Null(handler.Requests[^1].Headers.Range);
    }

    [Fact]
    public async Task PartialContentForAnotherOffsetTwice_FailsAsTransientAndKeepsTheCache()
    {
        byte[] archive = Bytes(4_000);
        var handler = new ScriptedHandler(_ => Partial(archive, 10));
        PartTransferRequest request = Request(archive, partCount: 1);
        string cache = ResumablePartTransfer.GetCacheDirectory(_root, request);
        await Assert.ThrowsAsync<HttpRequestException>(
            () => Transfer(handler, new CountingAuthorizer()).DownloadAsync(request, cache, Path.Join(_root, "a.zip"), null, Ct));
        Assert.Equal(2, handler.Requests.Count);
        Assert.True(Directory.Exists(cache));
    }

    [Fact]
    public async Task RangeNotSatisfiable_WithMatchingTotal_CompletesThePart()
    {
        byte[] archive = Bytes(3_000);
        bool dropOnce = true;
        var handler = new ScriptedHandler(_ =>
        {
            if (dropOnce)
            {
                dropOnce = false;
                return Full(archive, failAfter: archive.Length);
            }

            var response = new HttpResponseMessage(HttpStatusCode.RequestedRangeNotSatisfiable) { Content = new ByteArrayContent([]) };
            response.Content.Headers.ContentRange = new ContentRangeHeaderValue(archive.Length);
            return response;
        });
        PartTransferRequest request = Request(archive, partCount: 1);
        string cache = ResumablePartTransfer.GetCacheDirectory(_root, request);
        string destination = Path.Join(_root, "archive.zip");

        await Assert.ThrowsAsync<IOException>(
            () => Transfer(handler, new CountingAuthorizer()).DownloadAsync(request, cache, destination, null, Ct));
        await Transfer(handler, new CountingAuthorizer()).DownloadAsync(request, cache, destination, null, Ct);

        Assert.Equal(Hex(archive), Hex(await File.ReadAllBytesAsync(destination, Ct)));
    }

    [Fact]
    public async Task RefusedUrlMidDownload_RenewsExactlyOnce_AndContinues()
    {
        byte[] archive = Bytes(6_000);
        byte[][] parts = Split(archive, 3);
        var handler = new ScriptedHandler(request =>
        {
            int index = PartIndex(request);
            int generation = Generation(request);
            return index >= 2 && generation == 0
                ? new HttpResponseMessage(HttpStatusCode.Forbidden)
                : Full(parts[index - 1]);
        });
        var authorizer = new CountingAuthorizer();
        PartTransferRequest request = Request(archive, partCount: 3);
        string destination = Path.Join(_root, "archive.zip");

        await Transfer(handler, authorizer).DownloadAsync(
            request, ResumablePartTransfer.GetCacheDirectory(_root, request), destination, null, Ct);

        Assert.Equal([false, true], authorizer.Requests.Select(r => r.Renewal));
        Assert.Equal(Hex(archive), Hex(await File.ReadAllBytesAsync(destination, Ct)));
        Assert.Equal(4, handler.Requests.Count);
    }

    [Fact]
    public async Task UrlsThatKeepBeingRefused_FailWithTheRenewalExhaustedCode()
    {
        byte[] archive = Bytes(1_000);
        var handler = new ScriptedHandler(_ => new HttpResponseMessage(HttpStatusCode.Forbidden));
        var authorizer = new CountingAuthorizer();
        PartTransferRequest request = Request(archive, partCount: 1);

        ComponentPackageAuthorizationException ex = await Assert.ThrowsAsync<ComponentPackageAuthorizationException>(
            () => Transfer(handler, authorizer).DownloadAsync(
                request, ResumablePartTransfer.GetCacheDirectory(_root, request), Path.Join(_root, "a.zip"), null, Ct));

        Assert.Equal(ResumablePartTransfer.RenewalExhaustedCode, ex.Code);
        Assert.Equal(1 + ResumablePartTransfer.MaxRenewalsWithoutProgress, authorizer.Requests.Count);
        Assert.Equal(1 + ResumablePartTransfer.MaxRenewalsWithoutProgress, handler.Requests.Count);
    }

    [Fact]
    public async Task RenewalRefusedByTheAuthorizer_FailsWithTheAuthorizerCode()
    {
        byte[] archive = Bytes(1_000);
        var handler = new ScriptedHandler(_ => new HttpResponseMessage(HttpStatusCode.Unauthorized));
        var authorizer = new CountingAuthorizer { RefuseRenewalWith = "feature_not_enabled" };
        PartTransferRequest request = Request(archive, partCount: 1);

        ComponentPackageAuthorizationException ex = await Assert.ThrowsAsync<ComponentPackageAuthorizationException>(
            () => Transfer(handler, authorizer).DownloadAsync(
                request, ResumablePartTransfer.GetCacheDirectory(_root, request), Path.Join(_root, "a.zip"), null, Ct));

        Assert.Equal("feature_not_enabled", ex.Code);
        Assert.Single(handler.Requests);
    }

    [Fact]
    public async Task UrlsAboutToExpire_AreRenewedBeforeTheRequest()
    {
        byte[] archive = Bytes(1_000);
        var handler = new ScriptedHandler(request => Full(archive));
        var authorizer = new CountingAuthorizer { FirstExpiresIn = TimeSpan.FromSeconds(10) };
        PartTransferRequest request = Request(archive, partCount: 1);

        await Transfer(handler, authorizer).DownloadAsync(
            request, ResumablePartTransfer.GetCacheDirectory(_root, request), Path.Join(_root, "a.zip"), null, Ct);

        Assert.Equal([false, true], authorizer.Requests.Select(r => r.Renewal));
        Assert.Equal(1, Generation(Assert.Single(handler.Requests)));
    }

    [Fact]
    public async Task RetryableAuthorizationFailures_BackOffAndRetry()
    {
        byte[] archive = Bytes(1_000);
        var handler = new ScriptedHandler(_ => Full(archive));
        var authorizer = new CountingAuthorizer { TransientFailures = 2 };
        var delays = new List<TimeSpan>();
        PartTransferRequest request = Request(archive, partCount: 1);

        await Transfer(handler, authorizer, delays).DownloadAsync(
            request, ResumablePartTransfer.GetCacheDirectory(_root, request), Path.Join(_root, "a.zip"), null, Ct);

        Assert.Equal([TimeSpan.FromSeconds(2), TimeSpan.FromSeconds(4)], delays);
        Assert.Equal(3, authorizer.Requests.Count);
    }

    [Fact]
    public Task AuthorizationWithTheWrongPartList_IsRejectedBeforeAnyRequest() =>
        AssertRejectedBeforeAnyRequestAsync(new CountingAuthorizer { PartsOverride = 1 }, partCount: 2);

    [Fact]
    public Task PlainHttpPartUrlOnARemoteHost_IsRejectedBeforeAnyRequest() =>
        AssertRejectedBeforeAnyRequestAsync(new CountingAuthorizer { UrlBase = "http://blob.test" }, partCount: 1);

    [Fact]
    public void PartUrlPolicy_AllowsHttpsAndLoopbackHttp() =>
        Assert.All(
            ["https://blob.test/p.zip", "http://127.0.0.1:8787/p.zip", "http://[::1]:8787/p.zip", "http://localhost:8787/p.zip"],
            static url => Assert.True(ResumablePartTransfer.IsAllowedPartUrl(new Uri(url)), url));

    [Fact]
    public void PartUrlPolicy_RejectsRemotePlainHttpAndOtherSchemes() =>
        Assert.All(
            ["http://blob.test/p.zip", "http://192.168.1.10/p.zip", "ftp://blob.test/p.zip"],
            static url => Assert.False(ResumablePartTransfer.IsAllowedPartUrl(new Uri(url)), url));

    [Fact]
    public async Task AfxDownloader_RenewsARefusedUrlAndInstalls()
    {
        byte[] archive = Zip(("NVAudioEffects.dll", "dll"));
        byte[][] parts = Split(archive, 2);
        var handler = new ScriptedHandler(request =>
            PartIndex(request) == 2 && Generation(request) == 0
                ? new HttpResponseMessage(HttpStatusCode.Forbidden)
                : Full(parts[PartIndex(request) - 1]));
        var authorizer = new CountingAuthorizer();
        var store = new ComponentStore(_root, new NoopLogger());
        var client = new HttpClient(handler);
        _clients.Add(client);
        var downloader = new NvidiaAfxRuntimeDownloader(store, client, new NoopLogger(), static () => false, authorizer);
        var package = new NvidiaAfxRuntimePackage(
            "ada", "https://cdn.test/afx.zip", Hex(archive), archive.Length, "3.0.0", "https://l", [], PartCount: 2, Distribution: "enabled");

        string installed = await downloader.DownloadAndInstallAsync(package, null, Ct);

        Assert.True(File.Exists(Path.Join(installed, "NVAudioEffects.dll")));
        Assert.Equal([false, true], authorizer.Requests.Select(r => r.Renewal));
        Assert.Equal(["nvidia-afx-runtime"], authorizer.Requests.Select(r => r.ComponentId).Distinct());
        Assert.Equal(["ada"], authorizer.Requests.Select(r => r.PackageId).Distinct());
        Assert.False(Directory.Exists(Path.Join(_root, ResumablePartTransfer.DownloadsDirectoryName)));
    }

    /// <summary>
    /// A 4000-byte single-part archive whose first response drops after 1500 bytes; the next run's
    /// responses come from <paramref name="afterDrop"/>. Asserts the assembled archive is exact.
    /// </summary>
    private async Task<ScriptedHandler> ResumeAfterDropAsync(Func<HttpRequestMessage, byte[], HttpResponseMessage> afterDrop)
    {
        byte[] archive = Bytes(4_000);
        bool dropOnce = true;
        var handler = new ScriptedHandler(request =>
        {
            if (dropOnce)
            {
                dropOnce = false;
                return Full(archive, failAfter: 1_500);
            }

            return afterDrop(request, archive);
        });
        PartTransferRequest request = Request(archive, partCount: 1);
        string cache = ResumablePartTransfer.GetCacheDirectory(_root, request);
        string destination = Path.Join(_root, "archive.zip");

        await Assert.ThrowsAsync<IOException>(
            () => Transfer(handler, new CountingAuthorizer()).DownloadAsync(request, cache, destination, null, Ct));
        await Transfer(handler, new CountingAuthorizer()).DownloadAsync(request, cache, destination, null, Ct);

        Assert.Equal(Hex(archive), Hex(await File.ReadAllBytesAsync(destination, Ct)));
        return handler;
    }

    /// <summary>The authorization is refused as invalid (not retryable) and no part is requested.</summary>
    private async Task AssertRejectedBeforeAnyRequestAsync(CountingAuthorizer authorizer, int partCount)
    {
        byte[] archive = Bytes(1_000);
        var handler = new ScriptedHandler(_ => Full(archive));
        PartTransferRequest request = Request(archive, partCount);

        ComponentPackageAuthorizationException ex = await Assert.ThrowsAsync<ComponentPackageAuthorizationException>(
            () => Transfer(handler, authorizer).DownloadAsync(
                request, ResumablePartTransfer.GetCacheDirectory(_root, request), Path.Join(_root, "a.zip"), null, Ct));

        Assert.Equal(ResumablePartTransfer.InvalidAuthorizationCode, ex.Code);
        Assert.False(ex.Retryable);
        Assert.Empty(handler.Requests);
    }

    private ResumablePartTransfer Transfer(ScriptedHandler handler, IComponentPackageAuthorizer authorizer, List<TimeSpan>? delays = null)
    {
        var client = new HttpClient(handler);
        _clients.Add(client);
        return new ResumablePartTransfer(
            client,
            authorizer,
            new NoopLogger(),
            delay: (delay, _) =>
            {
                delays?.Add(delay);
                return Task.CompletedTask;
            });
    }

    private static PartTransferRequest Request(byte[] archive, int partCount) =>
        new("component", "package", "https://cdn.test/package.zip", "1.0", partCount, archive.Length, Hex(archive), static (_, _) => Task.CompletedTask);

    private static int PartIndex(HttpRequestMessage request)
    {
        string path = request.RequestUri!.AbsolutePath;
        int marker = path.LastIndexOf(".part", StringComparison.Ordinal);
        return marker < 0 ? 1 : int.Parse(path[(marker + 5)..], System.Globalization.CultureInfo.InvariantCulture);
    }

    private static int Generation(HttpRequestMessage request)
    {
        string query = request.RequestUri!.Query;
        return query.StartsWith("?gen=", StringComparison.Ordinal)
            ? int.Parse(query[5..], System.Globalization.CultureInfo.InvariantCulture)
            : 0;
    }

    private static HttpResponseMessage Full(byte[] body, int? failAfter = null) =>
        new(HttpStatusCode.OK) { Content = new StreamContent(new FailingStream(body, failAfter)) };

    /// <summary>A 206 carrying <c>body[from..]</c> with the matching <c>Content-Range</c>.</summary>
    private static HttpResponseMessage Partial(byte[] body, long from)
    {
        var response = new HttpResponseMessage(HttpStatusCode.PartialContent) { Content = new ByteArrayContent(body[(int)from..]) };
        response.Content.Headers.ContentRange = new ContentRangeHeaderValue(from, body.Length - 1, body.Length);
        return response;
    }

    private static byte[] Bytes(int length)
    {
        byte[] data = new byte[length];
        new Random(length).NextBytes(data);
        return data;
    }

    private static byte[][] Split(byte[] data, int count)
    {
        int size = (data.Length + count - 1) / count;
        return [.. Enumerable.Range(0, count).Select(i => data[(i * size)..Math.Min(data.Length, (i + 1) * size)])];
    }

    private static string Hex(byte[] data) => Convert.ToHexString(SHA256.HashData(data)).ToLowerInvariant();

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

    /// <summary>Returns URLs tagged with a generation number that increments on each renewal.</summary>
    private sealed class CountingAuthorizer : IComponentPackageAuthorizer
    {
        public List<ComponentPackageAuthorizationRequest> Requests { get; } = [];

        public string? RefuseRenewalWith { get; init; }

        public TimeSpan? FirstExpiresIn { get; init; }

        public int TransientFailures { get; set; }

        public int? PartsOverride { get; init; }
        public string UrlBase { get; init; } = "https://blob.test";

        private int generation = -1;

        public Task<ComponentPackageAuthorization> AuthorizeAsync(
            ComponentPackageAuthorizationRequest request, CancellationToken cancellationToken)
        {
            Requests.Add(request);
            if (TransientFailures > 0)
            {
                TransientFailures--;
                throw new ComponentPackageAuthorizationException("signing_unavailable", retryable: true, "try later");
            }

            if (request.Renewal && RefuseRenewalWith is not null)
            {
                throw new ComponentPackageAuthorizationException(RefuseRenewalWith, retryable: false, "refused");
            }

            generation++;
            int count = PartsOverride ?? request.PartCount;
            ComponentPackagePartLocation[] parts = [.. Enumerable.Range(1, count).Select(i =>
                new ComponentPackagePartLocation(i, new Uri(count == 1 && request.PartCount == 1
                    ? $"{UrlBase}/package.zip?gen={generation}"
                    : $"{UrlBase}/package.zip.part{i:D3}?gen={generation}")))];
            DateTimeOffset expires = generation == 0 && FirstExpiresIn is TimeSpan soon
                ? DateTimeOffset.UtcNow + soon
                : DateTimeOffset.UtcNow.AddMinutes(30);
            return Task.FromResult(new ComponentPackageAuthorization(parts, expires));
        }
    }

    private sealed class ScriptedHandler(Func<HttpRequestMessage, HttpResponseMessage> respond) : HttpMessageHandler
    {
        public List<HttpRequestMessage> Requests { get; } = [];

        protected override Task<HttpResponseMessage> SendAsync(HttpRequestMessage request, CancellationToken cancellationToken)
        {
            Requests.Add(request);
            return Task.FromResult(respond(request));
        }
    }

    /// <summary>Serves <c>body</c>, then throws an <see cref="IOException"/> after <c>failAfter</c> bytes (a dropped connection).</summary>
    private sealed class FailingStream(byte[] body, int? failAfter) : Stream
    {
        private int position;

        public override bool CanRead => true;

        public override bool CanSeek => false;

        public override bool CanWrite => false;

        public override long Length => body.Length;

        public override long Position { get => position; set => throw new NotSupportedException(); }

        public override int Read(byte[] buffer, int offset, int count)
        {
            int limit = failAfter ?? body.Length;
            if (position >= limit)
            {
                if (failAfter is not null)
                {
                    throw new IOException("connection dropped");
                }

                return 0;
            }

            int read = Math.Min(count, limit - position);
            Array.Copy(body, position, buffer, offset, read);
            position += read;
            return read;
        }

        public override void Flush() { }

        public override long Seek(long offset, SeekOrigin origin) => throw new NotSupportedException();

        public override void SetLength(long value) => throw new NotSupportedException();

        public override void Write(byte[] buffer, int offset, int count) => throw new NotSupportedException();
    }

    private sealed class NoopLogger : IApplicationLogger
    {
        public void LogDebug(string message) { }

        public void LogInformation(string message) { }

        public void LogWarning(string message, Exception? exception = null) { }

        public void LogError(string message, Exception? exception = null) { }
    }
}
