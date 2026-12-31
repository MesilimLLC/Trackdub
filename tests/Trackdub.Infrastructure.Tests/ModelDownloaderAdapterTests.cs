using System.Net;
using System.Net.Http.Headers;
using Trackdub.Contracts;
using Trackdub.Contracts.ApplicationContracts;
using Trackdub.Contracts.Licensing;
using Trackdub.Infrastructure.Licensing;

namespace Trackdub.Infrastructure.Tests;

public sealed class ModelDownloaderAdapterTests
{
    private static readonly HuggingFaceDownloadOptions SequentialDownloads = new() { ParallelDownloadsEnabled = false };

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public async Task Pinned_hub_size_probe_accepts_only_matching_revision(bool matchesRevision)
    {
        const string revision = "1846881b6b3a3024392c1eea3ad983695bc23925";
        using var client = new HttpClient(new HubMetadataHandler(revision, matchesRevision));
        using var adapter = new ModelDownloaderAdapter(new FakeModelDownloader(), client, downloadOptions: SequentialDownloads);
        var probe = Assert.IsAssignableFrom<IModelDownloadSizeProbe>(adapter);
        var sizes = await probe.TryGetPinnedHubSizesAsync("onnx-community/whisper-base", revision, TestContext.Current.CancellationToken);
        if (matchesRevision)
        {
            Assert.NotNull(sizes);
            Assert.Equal(1, sizes["config.json"]);
            Assert.Equal(999, sizes["onnx/model.onnx"]);
        }
        else Assert.Null(sizes);
    }

    [Fact]
    public async Task Required_cli_does_not_issue_optional_http_repo_probes()
    {
        const string revision = "1846881b6b3a3024392c1eea3ad983695bc23925";
        using var client = new HttpClient(new NeverRequestHandler());
        using var adapter = new ModelDownloaderAdapter(new FakeModelDownloader(), client,
            downloadOptions: SequentialDownloads with { CliPreference = HuggingFaceCliPreference.Required });
        var probe = Assert.IsAssignableFrom<IModelDownloadSizeProbe>(adapter);
        Assert.Null(await probe.TryGetPinnedHubSizesAsync("onnx-community/whisper-base", revision, TestContext.Current.CancellationToken));
        Assert.Null(await probe.TryGetSizeAsync("onnx-community/whisper-base", "model.onnx", revision, TestContext.Current.CancellationToken));
    }

    private sealed class NeverRequestHandler : HttpMessageHandler
    {
        protected override Task<HttpResponseMessage> SendAsync(HttpRequestMessage request, CancellationToken token) =>
            throw new Xunit.Sdk.XunitException("Required CLI must not issue HTTP repo size probes.");
    }

    private sealed class HubMetadataHandler(string revision, bool matchesRevision) : HttpMessageHandler
    {
        // The handler owns the responses it hands out; disposing the client disposes them.
        private readonly List<HttpResponseMessage> responses = [];

        protected override Task<HttpResponseMessage> SendAsync(HttpRequestMessage request, CancellationToken token)
        {
            Assert.Equal(HttpMethod.Get, request.Method);
            Assert.Equal($"https://huggingface.co/api/models/onnx-community/whisper-base/revision/{revision}?blobs=true", request.RequestUri!.AbsoluteUri);
            string sha = matchesRevision ? revision : new string('a', 40);
            var response = new HttpResponseMessage(HttpStatusCode.OK)
            {
                Content = new StringContent($$"""
                    {"sha":"{{sha}}","siblings":[{"rfilename":"config.json","size":1},{"rfilename":"onnx/model.onnx","size":999}]}
                    """)
            };
            responses.Add(response);
            return Task.FromResult(response);
        }

        protected override void Dispose(bool disposing)
        {
            if (disposing)
            {
                foreach (var response in responses) response.Dispose();
                responses.Clear();
            }

            base.Dispose(disposing);
        }
    }

    [Theory]
    [InlineData(HttpStatusCode.OK, 123L, true)]
    [InlineData(HttpStatusCode.Forbidden, 123L, false)]
    [InlineData(HttpStatusCode.NotFound, 123L, false)]
    [InlineData(HttpStatusCode.PartialContent, 123L, false)]
    [InlineData(HttpStatusCode.NoContent, 0L, false)]
    [InlineData(HttpStatusCode.OK, null, false)]
    public async Task Size_probe_uses_head_and_only_accepts_successful_known_lengths(
        HttpStatusCode status, long? length, bool expectedKnown)
    {
        using var client = new HttpClient(new SizeResponseHandler(status, length));
        using var adapter = new ModelDownloaderAdapter(new FakeModelDownloader(), client, downloadOptions: SequentialDownloads);
        var probe = Assert.IsAssignableFrom<IModelDownloadSizeProbe>(adapter);
        long? size = await probe.TryGetSizeAsync(new Uri("https://example.test/model.onnx"), TestContext.Current.CancellationToken);
        Assert.Equal(expectedKnown ? length : null, size);
    }

    private sealed class SizeResponseHandler(HttpStatusCode status, long? length) : HttpMessageHandler
    {
        // The handler owns the responses it hands out; disposing the client disposes them.
        private readonly List<HttpResponseMessage> responses = [];

        protected override Task<HttpResponseMessage> SendAsync(HttpRequestMessage request, CancellationToken token)
        {
            Assert.Equal(HttpMethod.Head, request.Method);
            var content = new EmptyUnknownLengthContent();
            content.Headers.ContentLength = length;
            var response = new HttpResponseMessage(status) { Content = content };
            responses.Add(response);
            return Task.FromResult(response);
        }

        protected override void Dispose(bool disposing)
        {
            if (disposing)
            {
                foreach (var response in responses) response.Dispose();
                responses.Clear();
            }

            base.Dispose(disposing);
        }
    }

    private sealed class EmptyUnknownLengthContent : HttpContent
    {
        protected override Task SerializeToStreamAsync(Stream stream, TransportContext? context) => Task.CompletedTask;
        protected override bool TryComputeLength(out long length) { length = 0; return false; }
    }

    [Fact]
    public async Task DownloadAsync_invalidates_model_fingerprint_after_successful_replacement()
    {
        const string destinationPath = "C:\\models\\replacement.onnx";
        var invalidator = new RecordingModelContentHashCacheInvalidator();
        using var adapter = new ModelDownloaderAdapter(
            new SuccessfulModelDownloader(),
            logger: new RecordingApplicationLogger(),
            contentHashCacheInvalidator: invalidator);

        bool downloaded = await adapter.DownloadAsync("model", "replacement.onnx", destinationPath);

        Assert.True(downloaded);
        Assert.Equal([destinationPath], invalidator.InvalidatedPaths);
    }

    [Fact]
    public async Task DownloadUriAsync_writes_successful_runtime_support_file()
    {
        string tempRoot = Path.Join(Path.GetTempPath(), "Trackdub.ModelDownloaderAdapter.Tests", Guid.NewGuid().ToString("N"));
        byte[] payload = [1, 2, 3, 4];
        var logger = new RecordingApplicationLogger();
        using var handler = new StaticResponseHandler(HttpStatusCode.OK, payload);
        using var httpClient = new HttpClient(handler, disposeHandler: true);
        var adapter = new ModelDownloaderAdapter(new FakeModelDownloader(), httpClient, logger, SequentialDownloads);
        string destinationPath = Path.Join(tempRoot, "deployment", "lib", "weya_nc.dll");

        try
        {
            bool downloaded = await adapter.DownloadUriAsync(
                new Uri("https://example.test/hush/weya_nc.dll"),
                destinationPath);

            Assert.True(downloaded);
            Assert.Equal(payload, await File.ReadAllBytesAsync(destinationPath));
            Assert.Empty(Directory.GetFiles(Path.GetDirectoryName(destinationPath)!, "*.tmp"));
        }
        finally
        {
            if (Directory.Exists(tempRoot))
            {
                Directory.Delete(tempRoot, recursive: true);
            }
        }
    }

    [Fact]
    public async Task DownloadUriAsync_logs_http_failure_for_runtime_support_file()
    {
        string tempRoot = Path.Join(Path.GetTempPath(), "Trackdub.ModelDownloaderAdapter.Tests", Guid.NewGuid().ToString("N"));
        var logger = new RecordingApplicationLogger();
        using var httpClient = new HttpClient(new StaticResponseHandler(HttpStatusCode.NotFound));
        var adapter = new ModelDownloaderAdapter(new FakeModelDownloader(), httpClient, logger, SequentialDownloads);
        string destinationPath = Path.Join(tempRoot, "deployment", "lib", "weya_nc.dll");

        try
        {
            bool downloaded = await adapter.DownloadUriAsync(
                new Uri("https://example.test/hush/weya_nc.dll?sig=synthetic-review-secret"),
                destinationPath);

            Assert.False(downloaded);
            Assert.False(File.Exists(destinationPath));
            Assert.Contains(logger.Errors, error => error.Contains("NotFound", StringComparison.Ordinal));
            Assert.DoesNotContain(logger.Errors, error => error.Contains("synthetic-review-secret", StringComparison.Ordinal));
        }
        finally
        {
            if (Directory.Exists(tempRoot))
            {
                Directory.Delete(tempRoot, recursive: true);
            }
        }
    }

    [Fact]
    public async Task DownloadUriAsync_resumes_after_transient_stream_failure()
    {
        string tempRoot = Path.Join(Path.GetTempPath(), "Trackdub.ModelDownloaderAdapter.Tests", Guid.NewGuid().ToString("N"));
        byte[] payload = [1, 2, 3, 4];
        var logger = new RecordingApplicationLogger();
        using var httpClient = new HttpClient(new ResumableFailureHandler(payload, failAfterBytes: 2));
        var adapter = new ModelDownloaderAdapter(new FakeModelDownloader(), httpClient, logger, SequentialDownloads);
        string destinationPath = Path.Join(tempRoot, "models", "decoder_model_quantized.onnx");

        try
        {
            bool downloaded = await adapter.DownloadUriAsync(
                new Uri("https://example.test/madlad/decoder_model_quantized.onnx"),
                destinationPath);

            Assert.True(downloaded);
            Assert.Equal(payload, await File.ReadAllBytesAsync(destinationPath));
            Assert.Empty(Directory.GetFiles(Path.GetDirectoryName(destinationPath)!, "*.partial"));
        }
        finally
        {
            if (Directory.Exists(tempRoot))
            {
                Directory.Delete(tempRoot, recursive: true);
            }
        }
    }

    [Fact]
    public async Task DownloadUriAsync_restarts_from_zero_when_partial_range_is_not_satisfiable()
    {
        string tempRoot = Path.Join(Path.GetTempPath(), "Trackdub.ModelDownloaderAdapter.Tests", Guid.NewGuid().ToString("N"));
        byte[] stalePartial = [9, 9, 9, 9];
        byte[] payload = [1, 2, 3, 4, 5];
        var logger = new RecordingApplicationLogger();
        using var httpClient = new HttpClient(new StalePartialThenSuccessHandler(stalePartial.Length, payload));
        var adapter = new ModelDownloaderAdapter(new FakeModelDownloader(), httpClient, logger, SequentialDownloads);
        string destinationPath = Path.Join(tempRoot, "models", "decoder_model_quantized.onnx");
        string partialPath = $"{destinationPath}.partial";

        try
        {
            var sourceUri = new Uri("https://example.test/madlad/decoder_model_quantized.onnx");
            Directory.CreateDirectory(Path.GetDirectoryName(destinationPath)!);
            await File.WriteAllBytesAsync(partialPath, stalePartial);
            PartialDownloadState.RecordCommittedBytes(partialPath, stalePartial.Length, payload.Length, sourceUri);

            bool downloaded = await adapter.DownloadUriAsync(
                sourceUri,
                destinationPath);

            Assert.True(downloaded);
            Assert.Equal(payload, await File.ReadAllBytesAsync(destinationPath));
            Assert.False(File.Exists(partialPath));
            Assert.Contains(
                logger.Warnings,
                warning => warning.Contains("legacy partial", StringComparison.OrdinalIgnoreCase)
                    || warning.Contains("non-resumable", StringComparison.OrdinalIgnoreCase)
                    || warning.Contains("restarting", StringComparison.OrdinalIgnoreCase));
            Assert.DoesNotContain(logger.Errors, error => error.Contains(nameof(HttpStatusCode.RequestedRangeNotSatisfiable), StringComparison.Ordinal));
        }
        finally
        {
            if (Directory.Exists(tempRoot))
            {
                Directory.Delete(tempRoot, recursive: true);
            }
        }
    }

    [Fact]
    public async Task DownloadUriAsync_removes_partial_file_after_terminal_exception_failure()
    {
        string tempRoot = Path.Join(Path.GetTempPath(), "Trackdub.ModelDownloaderAdapter.Tests", Guid.NewGuid().ToString("N"));
        byte[] payload = [1, 2, 3, 4];
        var logger = new RecordingApplicationLogger();
        using var httpClient = new HttpClient(new PartialThenTerminalFailureHandler(payload, failAfterBytes: 2));
        var adapter = new ModelDownloaderAdapter(new FakeModelDownloader(), httpClient, logger, SequentialDownloads);
        string destinationPath = Path.Join(tempRoot, "runtime", "support", "weya_nc.dll");
        string partialPath = $"{destinationPath}.partial";

        try
        {
            bool downloaded = await adapter.DownloadUriAsync(
                new Uri("https://example.test/hush/weya_nc.dll"),
                destinationPath);

            Assert.False(downloaded);
            Assert.False(File.Exists(destinationPath));
            Assert.False(File.Exists(partialPath));
        }
        finally
        {
            if (Directory.Exists(tempRoot))
            {
                Directory.Delete(tempRoot, recursive: true);
            }
        }
    }

    [Fact]
    public async Task DownloadUriAsync_downloads_large_runtime_support_file_across_multiple_buffers()
    {
        const int payloadLength = 196_608;
        string tempRoot = Path.Join(Path.GetTempPath(), "Trackdub.ModelDownloaderAdapter.Tests", Guid.NewGuid().ToString("N"));
        byte[] payload = new byte[payloadLength];
        for (int i = 0; i < payload.Length; i++)
        {
            payload[i] = (byte)(i % 251);
        }

        var logger = new RecordingApplicationLogger();
        using var httpClient = new HttpClient(new StaticResponseHandler(HttpStatusCode.OK, payload));
        var adapter = new ModelDownloaderAdapter(new FakeModelDownloader(), httpClient, logger, SequentialDownloads);
        string destinationPath = Path.Join(tempRoot, "deployment", "lib", "large_support.bin");

        try
        {
            bool downloaded = await adapter.DownloadUriAsync(
                new Uri("https://example.test/hush/large_support.bin"),
                destinationPath);

            Assert.True(downloaded);
            byte[] written = await File.ReadAllBytesAsync(destinationPath);
            Assert.Equal(payloadLength, written.Length);
            Assert.Equal(payload, written);
            Assert.Equal((byte)0, written[0]);
            Assert.Equal((byte)((payloadLength / 2) % 251), written[payloadLength / 2]);
            Assert.Equal((byte)((payloadLength - 1) % 251), written[^1]);
            Assert.Empty(Directory.GetFiles(Path.GetDirectoryName(destinationPath)!, "*.partial"));
        }
        finally
        {
            if (Directory.Exists(tempRoot))
            {
                Directory.Delete(tempRoot, recursive: true);
            }
        }
    }

    [Fact]
    public async Task DownloadUriAsync_retries_after_http_request_timeout_status()
    {
        string tempRoot = Path.Join(Path.GetTempPath(), "Trackdub.ModelDownloaderAdapter.Tests", Guid.NewGuid().ToString("N"));
        byte[] payload = [10, 20, 30, 40];
        var logger = new RecordingApplicationLogger();
        var handler = new TimeoutThenSuccessHandler(payload);
        using var httpClient = new HttpClient(handler);
        var adapter = new ModelDownloaderAdapter(new FakeModelDownloader(), httpClient, logger, SequentialDownloads);
        string destinationPath = Path.Join(tempRoot, "deployment", "lib", "weya_nc.dll");

        try
        {
            bool downloaded = await adapter.DownloadUriAsync(
                new Uri("https://example.test/hush/weya_nc.dll"),
                destinationPath);

            Assert.True(downloaded);
            Assert.Equal(2, handler.RequestCount);
            Assert.Equal(payload, await File.ReadAllBytesAsync(destinationPath));
            Assert.Contains(logger.Errors, error => error.Contains(nameof(HttpStatusCode.RequestTimeout), StringComparison.Ordinal));
        }
        finally
        {
            if (Directory.Exists(tempRoot))
            {
                Directory.Delete(tempRoot, recursive: true);
            }
        }
    }

    [Fact]
    public async Task DownloadUriAsync_retries_after_http_request_exception_on_send()
    {
        string tempRoot = Path.Join(Path.GetTempPath(), "Trackdub.ModelDownloaderAdapter.Tests", Guid.NewGuid().ToString("N"));
        byte[] payload = [5, 6, 7, 8];
        var logger = new RecordingApplicationLogger();
        var handler = new HttpRequestExceptionThenSuccessHandler(payload);
        using var httpClient = new HttpClient(handler);
        var adapter = new ModelDownloaderAdapter(new FakeModelDownloader(), httpClient, logger, SequentialDownloads);
        string destinationPath = Path.Join(tempRoot, "deployment", "lib", "weya_nc.dll");

        try
        {
            bool downloaded = await adapter.DownloadUriAsync(
                new Uri("https://example.test/hush/weya_nc.dll"),
                destinationPath);

            Assert.True(downloaded);
            Assert.Equal(2, handler.RequestCount);
            Assert.Equal(payload, await File.ReadAllBytesAsync(destinationPath));
            Assert.Contains(logger.Warnings, warning => warning.Contains("Retrying attempt", StringComparison.OrdinalIgnoreCase));
        }
        finally
        {
            if (Directory.Exists(tempRoot))
            {
                Directory.Delete(tempRoot, recursive: true);
            }
        }
    }

    [Fact]
    public async Task DownloadUriAsync_retries_after_client_timeout_without_user_cancellation()
    {
        string tempRoot = Path.Join(Path.GetTempPath(), "Trackdub.ModelDownloaderAdapter.Tests", Guid.NewGuid().ToString("N"));
        byte[] payload = [11, 22, 33, 44];
        var logger = new RecordingApplicationLogger();
        var handler = new ClientTimeoutThenSuccessHandler(payload);
        using var httpClient = new HttpClient(handler);
        var adapter = new ModelDownloaderAdapter(new FakeModelDownloader(), httpClient, logger, SequentialDownloads);
        string destinationPath = Path.Join(tempRoot, "deployment", "lib", "weya_nc.dll");

        try
        {
            bool downloaded = await adapter.DownloadUriAsync(
                new Uri("https://example.test/hush/weya_nc.dll"),
                destinationPath);

            Assert.True(downloaded);
            Assert.Equal(2, handler.RequestCount);
            Assert.Equal(payload, await File.ReadAllBytesAsync(destinationPath));
            Assert.Contains(logger.Warnings, warning => warning.Contains("Retrying attempt", StringComparison.OrdinalIgnoreCase));
        }
        finally
        {
            if (Directory.Exists(tempRoot))
            {
                Directory.Delete(tempRoot, recursive: true);
            }
        }
    }

    [Fact]
    public async Task DownloadUriAsync_does_not_retry_when_user_cancels()
    {
        string tempRoot = Path.Join(Path.GetTempPath(), "Trackdub.ModelDownloaderAdapter.Tests", Guid.NewGuid().ToString("N"));
        var logger = new RecordingApplicationLogger();
        var handler = new CancellationAwareSlowHandler(TimeSpan.FromSeconds(30));
        using var httpClient = new HttpClient(handler);
        var adapter = new ModelDownloaderAdapter(new FakeModelDownloader(), httpClient, logger);
        string destinationPath = Path.Join(tempRoot, "deployment", "lib", "weya_nc.dll");
        using var cts = new CancellationTokenSource();

        try
        {
            Task<bool> downloadTask = adapter.DownloadUriAsync(
                new Uri("https://example.test/hush/weya_nc.dll"),
                destinationPath,
                cancellationToken: cts.Token);
            cts.Cancel();

            await Assert.ThrowsAnyAsync<OperationCanceledException>(() => downloadTask);
            Assert.Equal(1, handler.RequestCount);
            Assert.DoesNotContain(logger.Warnings, warning => warning.Contains("Retrying attempt", StringComparison.OrdinalIgnoreCase));
        }
        finally
        {
            if (Directory.Exists(tempRoot))
            {
                Directory.Delete(tempRoot, recursive: true);
            }
        }
    }

    [Fact]
    public async Task DownloadUriAsync_with_default_options_completes_when_parallel_probes_get_no_ranges()
    {
        string tempRoot = Path.Join(Path.GetTempPath(), "Trackdub.ModelDownloaderAdapter.Tests", Guid.NewGuid().ToString("N"));
        byte[] payload = [7, 8, 9, 10];
        var logger = new RecordingApplicationLogger();
        using var httpClient = new HttpClient(new StaticResponseHandler(HttpStatusCode.OK, payload));
        var adapter = new ModelDownloaderAdapter(new FakeModelDownloader(), httpClient, logger, downloadOptions: null);
        string destinationPath = Path.Join(tempRoot, "deployment", "lib", "probe_fallback.dll");

        try
        {
            bool downloaded = await adapter.DownloadUriAsync(
                new Uri("https://example.test/hush/probe_fallback.dll"),
                destinationPath);

            Assert.True(downloaded);
            Assert.Equal(payload, await File.ReadAllBytesAsync(destinationPath));
        }
        finally
        {
            if (Directory.Exists(tempRoot))
            {
                Directory.Delete(tempRoot, recursive: true);
            }
        }
    }

    [Fact]
    public async Task Dispose_disposes_adapter_owned_http_client()
    {
        var adapter = new ModelDownloaderAdapter(new FakeModelDownloader(), logger: new RecordingApplicationLogger());
        HttpClient httpClient = GetHttpClient(adapter);

        Assert.IsAssignableFrom<IDisposable>(adapter).Dispose();

        await Assert.ThrowsAsync<ObjectDisposedException>(() => httpClient.GetAsync("http://127.0.0.1:1/"));
    }

    [Fact]
    public async Task Dispose_does_not_dispose_caller_owned_http_client()
    {
        var handler = new TrackingHandler();
        using var httpClient = new HttpClient(handler);
        var adapter = new ModelDownloaderAdapter(new FakeModelDownloader(), httpClient, new RecordingApplicationLogger());

        Assert.IsAssignableFrom<IDisposable>(adapter).Dispose();

        Assert.False(handler.IsDisposed);
        using HttpResponseMessage response = await httpClient.GetAsync("https://example.test/runtime-support");
        Assert.Equal(HttpStatusCode.OK, response.StatusCode);
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public async Task DownloadAsync_throws_object_disposed_after_dispose(bool ownsHttpClient)
    {
        var innerDownloader = new FakeModelDownloader();
        using var callerOwnedHttpClient = new HttpClient(new TrackingHandler());
        var adapter = ownsHttpClient
            ? new ModelDownloaderAdapter(innerDownloader, logger: new RecordingApplicationLogger())
            : new ModelDownloaderAdapter(innerDownloader, callerOwnedHttpClient, new RecordingApplicationLogger());

        adapter.Dispose();

        ObjectDisposedException exception = await Assert.ThrowsAsync<ObjectDisposedException>(() =>
            adapter.DownloadAsync("model-id", "weights.onnx", "C:\\temp\\weights.onnx"));
        Assert.Equal(typeof(ModelDownloaderAdapter).FullName, exception.ObjectName);
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public async Task DownloadUriAsync_throws_object_disposed_after_dispose(bool ownsHttpClient)
    {
        using var callerOwnedHttpClient = new HttpClient(new TrackingHandler());
        var adapter = ownsHttpClient
            ? new ModelDownloaderAdapter(new FakeModelDownloader(), logger: new RecordingApplicationLogger())
            : new ModelDownloaderAdapter(new FakeModelDownloader(), callerOwnedHttpClient, new RecordingApplicationLogger());

        adapter.Dispose();

        ObjectDisposedException exception = await Assert.ThrowsAsync<ObjectDisposedException>(() =>
            adapter.DownloadUriAsync(
                new Uri("https://example.test/runtime-support"),
                Path.Join(Path.GetTempPath(), "runtime-support.dll")));
        Assert.Equal(typeof(ModelDownloaderAdapter).FullName, exception.ObjectName);
    }

    private static HttpClient GetHttpClient(ModelDownloaderAdapter adapter)
    {
        var field = typeof(ModelDownloaderAdapter).GetField("httpClient", System.Reflection.BindingFlags.Instance | System.Reflection.BindingFlags.NonPublic);
        Assert.NotNull(field);
        return Assert.IsType<HttpClient>(field.GetValue(adapter));
    }

    private sealed class StaticResponseHandler(HttpStatusCode statusCode, byte[]? payload = null) : HttpMessageHandler
    {
        private readonly byte[] payload = payload ?? [];

        protected override Task<HttpResponseMessage> SendAsync(
            HttpRequestMessage request,
            CancellationToken cancellationToken) =>
            Task.FromResult(new HttpResponseMessage(statusCode)
            {
                RequestMessage = request,
                Content = new ByteArrayContent(payload)
            });
    }

    private sealed class ResumableFailureHandler(byte[] payload, int failAfterBytes) : HttpMessageHandler
    {
        private int callCount;

        protected override Task<HttpResponseMessage> SendAsync(
            HttpRequestMessage request,
            CancellationToken cancellationToken)
        {
            callCount++;
            if (callCount == 1)
            {
                return Task.FromResult(new HttpResponseMessage(HttpStatusCode.OK)
                {
                    RequestMessage = request,
                    Content = new ThrowingByteArrayContent(payload, failAfterBytes)
                });
            }

            if (request.Headers.Range is null)
            {
                throw new Xunit.Sdk.XunitException("Expected resume range request after partial download.");
            }

            Assert.Equal(new RangeHeaderValue(failAfterBytes, null).ToString(), request.Headers.Range.ToString());
            byte[] remaining = payload.Skip(failAfterBytes).ToArray();
            return Task.FromResult(new HttpResponseMessage(HttpStatusCode.PartialContent)
            {
                RequestMessage = request,
                Content = new ByteArrayContent(remaining)
                {
                    Headers =
                    {
                        ContentRange = new ContentRangeHeaderValue(
                            failAfterBytes,
                            payload.Length - 1,
                            payload.Length)
                    }
                }
            });
        }
    }

    private sealed class StalePartialThenSuccessHandler(int expectedStaleBytes, byte[] payload) : HttpMessageHandler
    {
        private int callCount;

        protected override Task<HttpResponseMessage> SendAsync(
            HttpRequestMessage request,
            CancellationToken cancellationToken)
        {
            callCount++;
            if (callCount == 1 &&
                request.Headers.Range is { } resumeRange &&
                resumeRange.ToString() == new RangeHeaderValue(expectedStaleBytes, null).ToString())
            {
                return Task.FromResult(CreateResponse(
                    HttpStatusCode.RequestedRangeNotSatisfiable,
                    request,
                    new ByteArrayContent([])));
            }

            if (request.Headers.Range is not null)
            {
                throw new Xunit.Sdk.XunitException($"Unexpected range request on call {callCount}: {request.Headers.Range}.");
            }

            return Task.FromResult(CreateResponse(
                HttpStatusCode.OK,
                request,
                new ByteArrayContent(payload)));
        }

        private static HttpResponseMessage CreateResponse(
            HttpStatusCode statusCode,
            HttpRequestMessage request,
            HttpContent content)
        {
            return new HttpResponseMessage(statusCode)
            {
                RequestMessage = request,
                Content = content
            };
        }
    }

    private sealed class TimeoutThenSuccessHandler(byte[] payload) : HttpMessageHandler
    {
        private int callCount;

        public int RequestCount => callCount;

        protected override Task<HttpResponseMessage> SendAsync(
            HttpRequestMessage request,
            CancellationToken cancellationToken)
        {
            callCount++;
            if (callCount == 1)
            {
                return Task.FromResult(new HttpResponseMessage(HttpStatusCode.RequestTimeout)
                {
                    RequestMessage = request,
                    Content = new ByteArrayContent([])
                });
            }

            return Task.FromResult(new HttpResponseMessage(HttpStatusCode.OK)
            {
                RequestMessage = request,
                Content = new ByteArrayContent(payload)
            });
        }
    }

    private sealed class HttpRequestExceptionThenSuccessHandler(byte[] payload) : HttpMessageHandler
    {
        private int callCount;

        public int RequestCount => callCount;

        protected override Task<HttpResponseMessage> SendAsync(
            HttpRequestMessage request,
            CancellationToken cancellationToken)
        {
            callCount++;
            if (callCount == 1)
            {
                throw new HttpRequestException("Simulated request timeout.");
            }

            return Task.FromResult(new HttpResponseMessage(HttpStatusCode.OK)
            {
                RequestMessage = request,
                Content = new ByteArrayContent(payload)
            });
        }
    }

    private sealed class ClientTimeoutThenSuccessHandler(byte[] payload) : HttpMessageHandler
    {
        private int callCount;

        public int RequestCount => callCount;

        protected override Task<HttpResponseMessage> SendAsync(
            HttpRequestMessage request,
            CancellationToken cancellationToken)
        {
            callCount++;
            if (callCount == 1 && !cancellationToken.IsCancellationRequested)
            {
                throw new TaskCanceledException("Simulated HttpClient.Timeout.");
            }

            return Task.FromResult(new HttpResponseMessage(HttpStatusCode.OK)
            {
                RequestMessage = request,
                Content = new ByteArrayContent(payload)
            });
        }
    }

    private sealed class CancellationAwareSlowHandler(TimeSpan slowDelay) : HttpMessageHandler
    {
        private int callCount;

        public int RequestCount => callCount;

        protected override async Task<HttpResponseMessage> SendAsync(
            HttpRequestMessage request,
            CancellationToken cancellationToken)
        {
            callCount++;
            await Task.Delay(slowDelay, cancellationToken).ConfigureAwait(false);
            return new HttpResponseMessage(HttpStatusCode.OK)
            {
                RequestMessage = request,
                Content = new ByteArrayContent([])
            };
        }
    }

    private sealed class PartialThenTerminalFailureHandler(byte[] payload, int failAfterBytes) : HttpMessageHandler
    {
        private int callCount;

        protected override Task<HttpResponseMessage> SendAsync(
            HttpRequestMessage request,
            CancellationToken cancellationToken)
        {
            callCount++;
            return callCount switch
            {
                1 => Task.FromResult(new HttpResponseMessage(HttpStatusCode.OK)
                {
                    RequestMessage = request,
                    Content = new ThrowingByteArrayContent(payload, failAfterBytes)
                }),
                2 => throw new InvalidOperationException("Simulated terminal failure."),
                _ => throw new Xunit.Sdk.XunitException("Unexpected additional retry.")
            };
        }
    }

    private sealed class TrackingHandler : HttpMessageHandler
    {
        private readonly System.Collections.Generic.List<HttpResponseMessage> responses = [];
        public bool IsDisposed { get; private set; }

        protected override Task<HttpResponseMessage> SendAsync(
            HttpRequestMessage request,
            CancellationToken cancellationToken)
        {
            var response = new HttpResponseMessage(HttpStatusCode.OK)
            {
                RequestMessage = request,
                Content = new ByteArrayContent([])
            };

            responses.Add(response);
            return Task.FromResult(response);
        }

        protected override void Dispose(bool disposing)
        {
            if (disposing)
            {
                foreach (var response in responses)
                {
                    response.Dispose();
                }

                responses.Clear();
            }

            IsDisposed = true;
            base.Dispose(disposing);
        }
    }

    private sealed class ThrowingByteArrayContent : HttpContent
    {
        private readonly byte[] payload;
        private readonly int failAfterBytes;

        public ThrowingByteArrayContent(byte[] payload, int failAfterBytes)
        {
            this.payload = payload;
            this.failAfterBytes = failAfterBytes;
            Headers.ContentLength = payload.Length;
        }

        protected override Task SerializeToStreamAsync(Stream stream, TransportContext? context)
        {
            throw new NotSupportedException();
        }

        protected override Task<Stream> CreateContentReadStreamAsync() =>
            Task.FromResult<Stream>(new ThrowingReadStream(payload, failAfterBytes));

        protected override bool TryComputeLength(out long length)
        {
            length = payload.Length;
            return true;
        }
    }

    private sealed class ThrowingReadStream(byte[] payload, int failAfterBytes) : MemoryStream(payload)
    {
        private bool hasThrown;

        public override Task<int> ReadAsync(
            byte[] buffer,
            int offset,
            int count,
            CancellationToken cancellationToken)
        {
            return Task.FromResult(ReadCore(buffer.AsSpan(offset, count), cancellationToken));
        }

        public override ValueTask<int> ReadAsync(
            Memory<byte> buffer,
            CancellationToken cancellationToken = default)
        {
            return new ValueTask<int>(ReadCore(buffer.Span, cancellationToken));
        }

        private int ReadCore(Span<byte> destination, CancellationToken cancellationToken)
        {
            cancellationToken.ThrowIfCancellationRequested();
            if (!hasThrown && Position >= failAfterBytes)
            {
                hasThrown = true;
                throw new IOException("Simulated transient stream failure.");
            }

            int safeCount = hasThrown
                ? destination.Length
                : Math.Min(destination.Length, Math.Max(0, failAfterBytes - (int)Position));
            return Read(destination[..safeCount]);
        }
    }

    private sealed class FakeModelDownloader : IModelDownloader
    {
        public Task<bool> DownloadAsync(
            string modelId,
            string fileName,
            string destinationPath,
            IProgress<DownloadProgress>? progress = null,
            CancellationToken cancellationToken = default,
            string? revision = null) =>
            Task.FromResult(false);

        public Task<bool> VerifyHashAsync(
            string filePath,
            string expectedHash,
            CancellationToken cancellationToken = default) =>
            Task.FromResult(false);
    }

    private sealed class SuccessfulModelDownloader : IModelDownloader
    {
        public Task<bool> DownloadAsync(
            string modelId,
            string fileName,
            string destinationPath,
            IProgress<DownloadProgress>? progress = null,
            CancellationToken cancellationToken = default,
            string? revision = null) =>
            Task.FromResult(true);

        public Task<bool> VerifyHashAsync(
            string filePath,
            string expectedHash,
            CancellationToken cancellationToken = default) =>
            Task.FromResult(true);
    }

    private sealed class RecordingModelContentHashCacheInvalidator : IModelContentHashCacheInvalidator
    {
        public List<string> InvalidatedPaths { get; } = [];

        public void Invalidate(string modelPath) => InvalidatedPaths.Add(modelPath);
    }

    private sealed class RecordingApplicationLogger : IApplicationLogger
    {
        private readonly List<string> errors = [];
        private readonly List<string> warnings = [];

        public IReadOnlyList<string> Errors => errors;

        public IReadOnlyList<string> Warnings => warnings;

        public void LogDebug(string message)
        {
        }

        public void LogInformation(string message)
        {
        }

        public void LogWarning(string message, Exception? exception = null)
        {
            warnings.Add(exception is null ? message : $"{message}: {exception.Message}");
        }

        public void LogError(string message, Exception? exception = null)
        {
            errors.Add(exception is null ? message : $"{message}: {exception.Message}");
        }
    }
}
