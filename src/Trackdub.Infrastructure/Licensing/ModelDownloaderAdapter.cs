using System.Net;
using System.Net.Http.Headers;
using System.Text.Json;
using Trackdub.Contracts.Licensing;
using Trackdub.Contracts;
using Trackdub.Contracts.ApplicationContracts;
using Trackdub.Infrastructure.Logging;
using Trackdub.Infrastructure.Retry;

namespace Trackdub.Infrastructure.Licensing;

/// <summary>
/// Adapter that bridges Infrastructure `IModelDownloader` to Application `IModelDownloaderContract`.
/// </summary>
public sealed class ModelDownloaderAdapter(
    IModelDownloader innerDownloader,
    HttpClient? httpClient = null,
    IApplicationLogger? logger = null,
    HuggingFaceDownloadOptions? downloadOptions = null,
    IModelContentHashCacheInvalidator? contentHashCacheInvalidator = null)
    : IModelDownloaderContract, IModelDownloadSizeProbe, IDisposable
{
    private const int BufferSize = 65536;

    private readonly IModelDownloader innerDownloader = innerDownloader ?? throw new ArgumentNullException(nameof(innerDownloader));
    private readonly HttpClient httpClient = httpClient ?? new HttpClient();
    private readonly bool ownsHttpClient = httpClient is null;
    private readonly IApplicationLogger logger = logger ?? new DebugApplicationLogger();
    private readonly HuggingFaceDownloadOptions downloadOptions = downloadOptions ?? HuggingFaceDownloadOptions.Default;
    private readonly IModelContentHashCacheInvalidator? contentHashCacheInvalidator = contentHashCacheInvalidator;
    private bool disposed;

    public async Task<IReadOnlyDictionary<string, long>?> TryGetPinnedHubSizesAsync(
        string modelId, string revision, CancellationToken cancellationToken)
    {
        ThrowIfDisposed();
        cancellationToken.ThrowIfCancellationRequested();
        // Required CLI mode may only obtain repository files using the configured hf CLI.
        if (downloadOptions.CliPreference == HuggingFaceCliPreference.Required) return null;
        if (revision.Length != 40 || !revision.All(Uri.IsHexDigit)) return null;
        string[] segments = modelId.Split('/');
        if (segments.Length is < 1 or > 2 || segments.Any(s => string.IsNullOrWhiteSpace(s) || s is "." or ".."))
            return null;
        string repo = string.Join('/', segments.Select(Uri.EscapeDataString));
        using var request = new HttpRequestMessage(HttpMethod.Get,
            $"https://huggingface.co/api/models/{repo}/revision/{revision}?blobs=true");
        try
        {
            ModelDownloadHttpClientFactory.ApplyAuthentication(request);
            using var response = await httpClient.SendAsync(request, HttpCompletionOption.ResponseHeadersRead,
                cancellationToken).ConfigureAwait(false);
            if (!response.IsSuccessStatusCode) return null;
            // Metadata only. Bound memory use even for very large repositories.
            await response.Content.LoadIntoBufferAsync(2 * 1024 * 1024, cancellationToken).ConfigureAwait(false);
            await using var stream = await response.Content.ReadAsStreamAsync(cancellationToken).ConfigureAwait(false);
            using var json = await JsonDocument.ParseAsync(stream, cancellationToken: cancellationToken).ConfigureAwait(false);
            if (!json.RootElement.TryGetProperty("sha", out var sha) ||
                !string.Equals(sha.GetString(), revision, StringComparison.OrdinalIgnoreCase) ||
                !json.RootElement.TryGetProperty("siblings", out var siblings) ||
                siblings.ValueKind != JsonValueKind.Array) return null;
            var sizes = new Dictionary<string, long>(StringComparer.Ordinal);
            foreach (var item in siblings.EnumerateArray())
            {
                if (item.TryGetProperty("rfilename", out var name) && name.ValueKind == JsonValueKind.String &&
                    name.GetString() is { } file && item.TryGetProperty("size", out var size) &&
                    size.ValueKind == JsonValueKind.Number && size.TryGetInt64(out long length) && length >= 0)
                {
                    if (sizes.TryGetValue(file, out long existing) && existing != length) return null;
                    sizes[file] = length;
                }
            }
            return sizes;
        }
        catch (Exception ex) when (ex is HttpRequestException or IOException or JsonException or InvalidOperationException or FormatException)
        {
            return null;
        }
        catch (OperationCanceledException) when (!cancellationToken.IsCancellationRequested)
        {
            return null;
        }
    }

    public Task<long?> TryGetSizeAsync(string modelId, string fileName, string? revision, CancellationToken cancellationToken)
    {
        ThrowIfDisposed();
        cancellationToken.ThrowIfCancellationRequested();
        if (downloadOptions.CliPreference == HuggingFaceCliPreference.Required)
            return Task.FromResult<long?>(null);
        return TryGetSizeAsync(HuggingFaceModelDownloader.BuildDownloadUri(modelId,
            string.IsNullOrWhiteSpace(revision) ? "main" : revision.Trim(), fileName, disableXet: false), cancellationToken);
    }

    public async Task<long?> TryGetSizeAsync(Uri sourceUri, CancellationToken cancellationToken)
    {
        ThrowIfDisposed();
        cancellationToken.ThrowIfCancellationRequested();
        try
        {
            using var request = new HttpRequestMessage(HttpMethod.Head, MaybePreferClassicCdn(sourceUri));
            request.Headers.AcceptEncoding.ParseAdd("identity");
            ModelDownloadHttpClientFactory.ApplyAuthentication(request);
            using var response = await httpClient.SendAsync(request, HttpCompletionOption.ResponseHeadersRead,
                cancellationToken).ConfigureAwait(false);
            if (response.StatusCode != HttpStatusCode.OK || response.Content.Headers.ContentEncoding.Count > 0 ||
                response.Content.Headers.ContentRange is not null)
                return null;
            return response.Content.Headers.ContentLength;
        }
        catch (Exception ex) when (ex is HttpRequestException or IOException or InvalidOperationException or FormatException)
        {
            return null;
        }
        catch (OperationCanceledException) when (!cancellationToken.IsCancellationRequested)
        {
            return null;
        }
    }

    public async Task<bool> DownloadAsync(
        string modelId,
        string fileName,
        string destinationPath,
        IProgress<ModelDownloadProgress>? progress = null,
        CancellationToken cancellationToken = default,
        string? revision = null)
    {
        ThrowIfDisposed();

        IProgress<DownloadProgress>? infraProgress = AdaptProgress(progress);

        bool downloaded = await innerDownloader.DownloadAsync(
            modelId,
            fileName,
            destinationPath,
            infraProgress,
            cancellationToken,
            revision).ConfigureAwait(false);
        if (downloaded)
        {
            contentHashCacheInvalidator?.Invalidate(destinationPath);
        }

        return downloaded;
    }

    public async Task<bool> DownloadUriAsync(
        Uri sourceUri,
        string destinationPath,
        IProgress<ModelDownloadProgress>? progress = null,
        CancellationToken cancellationToken = default)
    {
        ThrowIfDisposed();

        ArgumentNullException.ThrowIfNull(sourceUri);
        ArgumentException.ThrowIfNullOrWhiteSpace(destinationPath);
        if (!sourceUri.IsAbsoluteUri ||
            sourceUri.Scheme is not ("http" or "https"))
        {
            throw new ArgumentException("Runtime support file downloads require an absolute HTTP(S) URI.", nameof(sourceUri));
        }

        string resolvedDestinationPath = Path.GetFullPath(destinationPath);
        string tempPath = $"{resolvedDestinationPath}.partial";
        Uri effectiveUri = MaybePreferClassicCdn(sourceUri);
        string sourceDescription = ModelDownloadHttpClientFactory.DescribeSourceForLog(sourceUri);

        long existingBytes = await PartialDownloadState.PrepareResumeAsync(
            httpClient,
            effectiveUri,
            tempPath,
            logger,
            cancellationToken).ConfigureAwait(false);

        if ((IsHuggingFaceHost(effectiveUri) ||
             string.Equals(effectiveUri.Scheme, "https", StringComparison.OrdinalIgnoreCase)) &&
            existingBytes == 0)
        {
            try
            {
                if (await ParallelRangeDownloader.TryDownloadAsync(
                        httpClient,
                        effectiveUri,
                        tempPath,
                        downloadOptions,
                        logger,
                        AdaptProgress(progress),
                        cancellationToken).ConfigureAwait(false))
                {
                    File.Move(tempPath, resolvedDestinationPath, overwrite: true);
                    contentHashCacheInvalidator?.Invalidate(resolvedDestinationPath);
                    DeleteIfExists(PartialDownloadState.MetaPath(tempPath));
                    logger.LogInformation($"Runtime support file parallel download completed: {resolvedDestinationPath}");
                    return true;
                }
            }
            catch (OperationCanceledException)
            {
                throw;
            }
            catch (Exception ex)
            {
                logger.LogWarning($"Parallel runtime support download probe failed for '{sourceDescription}'. Falling back to single-stream download ({ex.GetType().Name}).");
                PartialDownloadState.DeleteArtifacts(tempPath);
            }
        }

        for (int attempt = 1; attempt <= RetryPolicy.Download.MaxAttempts; attempt++)
        {
            try
            {
                Directory.CreateDirectory(Path.GetDirectoryName(resolvedDestinationPath)!);
                if (attempt > 1)
                {
                    existingBytes = await PartialDownloadState.PrepareResumeAsync(
                        httpClient,
                        effectiveUri,
                        tempPath,
                        logger,
                        cancellationToken).ConfigureAwait(false);
                }

                using var request = new HttpRequestMessage(HttpMethod.Get, effectiveUri);
                ModelDownloadHttpClientFactory.ApplyAuthentication(request);
                if (existingBytes > 0)
                {
                    request.Headers.Range = new RangeHeaderValue(existingBytes, null);
                }

                using HttpResponseMessage response = await httpClient
                    .SendAsync(request, HttpCompletionOption.ResponseHeadersRead, cancellationToken)
                    .ConfigureAwait(false);
                bool isResuming = existingBytes > 0 && response.StatusCode == HttpStatusCode.PartialContent;
                if (existingBytes > 0 && response.StatusCode == HttpStatusCode.OK)
                {
                    logger.LogWarning(
                        $"Runtime support file download source ignored resume request; restarting '{sourceDescription}'.");
                    existingBytes = 0;
                    isResuming = false;
                }

                if (!response.IsSuccessStatusCode)
                {
                    if (existingBytes > 0 &&
                        response.StatusCode == HttpStatusCode.RequestedRangeNotSatisfiable &&
                        attempt < RetryPolicy.Download.MaxAttempts)
                    {
                        logger.LogWarning(
                            $"Runtime support file partial download was no longer resumable; restarting '{sourceDescription}'.");
                        PartialDownloadState.DeleteArtifacts(tempPath);
                        existingBytes = 0;
                        await Task.Delay(RetryPolicy.Download.GetDelay(attempt), cancellationToken).ConfigureAwait(false);
                        continue;
                    }

                    logger.LogError($"Runtime support file download failed with status {response.StatusCode}: {sourceDescription}");

                    if (DownloadRetry.ShouldRetryStatus(response.StatusCode) && attempt < RetryPolicy.Download.MaxAttempts)
                    {
                        await Task.Delay(RetryPolicy.Download.GetDelay(attempt), cancellationToken).ConfigureAwait(false);
                        continue;
                    }

                    PartialDownloadState.DeleteArtifacts(tempPath);
                    return false;
                }

                long? contentLength = ResolveTotalContentLength(response, existingBytes, isResuming);
                long totalBytesRead = isResuming ? existingBytes : 0;
                var stopwatch = System.Diagnostics.Stopwatch.StartNew();
                var lastReportTime = stopwatch.Elapsed;
                long sessionBytesRead = 0;

                await using (Stream contentStream = await response.Content
                                 .ReadAsStreamAsync(cancellationToken)
                                 .ConfigureAwait(false))
                await using (var fileStream = new FileStream(
                                 tempPath,
                                 isResuming ? FileMode.Append : FileMode.Create,
                                 FileAccess.Write,
                                 FileShare.None,
                                 BufferSize,
                                 useAsync: true))
                {
                    byte[] buffer = new byte[BufferSize];
                    int bytesRead;
                    while ((bytesRead = await contentStream
                               .ReadAsync(buffer, cancellationToken)
                               .ConfigureAwait(false)) != 0)
                    {
                        await fileStream
.WriteAsync(buffer.AsMemory(0, bytesRead), cancellationToken)
                            .ConfigureAwait(false);
                        totalBytesRead += bytesRead;
                        sessionBytesRead += bytesRead;

                        var now = stopwatch.Elapsed;
                        if (now - lastReportTime >= TimeSpan.FromMilliseconds(250) || totalBytesRead == contentLength)
                        {
                            int percentComplete = contentLength is > 0 and var totalBytes
                                ? (int)((totalBytesRead * 100) / totalBytes)
                                : 0;

                            double elapsedSeconds = stopwatch.Elapsed.TotalSeconds;
                            double speed = elapsedSeconds > 0 ? sessionBytesRead / elapsedSeconds : 0;
                            TimeSpan? eta = null;
                            if (contentLength is > 0 and var totalBytesForEta && speed > 0)
                            {
                                long remainingBytes = totalBytesForEta - totalBytesRead;
                                eta = TimeSpan.FromSeconds(remainingBytes / speed);
                            }

                            progress?.Report(new ModelDownloadProgress(
                                totalBytesRead,
                                contentLength,
                                percentComplete,
                                $"Downloaded {totalBytesRead} bytes from {sourceUri.Host}",
                                speed,
                                eta));

                            PartialDownloadState.RecordCommittedBytes(
                                tempPath,
                                totalBytesRead,
                                contentLength,
                                effectiveUri);

                            lastReportTime = now;
                        }
                    }
                }

                PartialDownloadState.RecordCommittedBytes(
                    tempPath,
                    totalBytesRead,
                    contentLength,
                    effectiveUri);

                File.Move(tempPath, resolvedDestinationPath, overwrite: true);
                contentHashCacheInvalidator?.Invalidate(resolvedDestinationPath);
                DeleteIfExists(PartialDownloadState.MetaPath(tempPath));
                logger.LogInformation($"Runtime support file download completed: {resolvedDestinationPath}");
                return true;
            }
            catch (OperationCanceledException) when (cancellationToken.IsCancellationRequested)
            {
                try
                {
                    PartialDownloadState.PersistPartialProgress(tempPath, effectiveUri);
                }
                catch (Exception persistEx)
                {
                    logger.LogWarning(
                        $"Runtime support file download could not persist partial progress for '{sourceDescription}' ({persistEx.GetType().Name}).");
                }

                throw;
            }
            catch (Exception ex) when (DownloadRetry.IsTransientException(ex, cancellationToken) && attempt < RetryPolicy.Download.MaxAttempts)
            {
                try
                {
                    PartialDownloadState.PersistPartialProgress(tempPath, effectiveUri);
                }
                catch (Exception persistEx)
                {
                    logger.LogWarning(
                        $"Runtime support file download could not persist partial progress for '{sourceDescription}' ({persistEx.GetType().Name}).");
                }

                logger.LogWarning(
                    $"Runtime support file download interrupted for '{sourceDescription}'. Retrying attempt {attempt + 1} of {RetryPolicy.Download.MaxAttempts} ({ex.GetType().Name}).");
                await Task.Delay(RetryPolicy.Download.GetDelay(attempt), cancellationToken).ConfigureAwait(false);
            }
            catch (Exception ex)
            {
                logger.LogError($"Runtime support file download failed: {sourceDescription} ({ex.GetType().Name})");
                PartialDownloadState.DeleteArtifacts(tempPath);
                return false;
            }
        }

        logger.LogError($"Runtime support file download failed after {RetryPolicy.Download.MaxAttempts} attempts: {sourceDescription}");
        return false;
    }

    public Task<bool> VerifyHashAsync(
        string filePath,
        string expectedHash,
        CancellationToken cancellationToken = default)
    {
        ThrowIfDisposed();
        return innerDownloader.VerifyHashAsync(filePath, expectedHash, cancellationToken);
    }

    public void Dispose()
    {
        if (disposed)
        {
            return;
        }

        if (ownsHttpClient)
        {
            httpClient.Dispose();
        }

        disposed = true;
    }

    private static IProgress<DownloadProgress>? AdaptProgress(IProgress<ModelDownloadProgress>? progress) =>
        progress is null
            ? null
            : new InlineProgress<DownloadProgress>(infra =>
                progress.Report(new ModelDownloadProgress(
                    infra.BytesDownloaded,
                    infra.TotalBytes,
                    infra.PercentComplete,
                    infra.Message,
                    infra.DownloadSpeedBytesPerSecond,
                    infra.EstimatedTimeRemaining)));

    // Do not queue a second Progress callback before the caller's own UI synchronization context.
    private sealed class InlineProgress<T>(Action<T> report) : IProgress<T>
    {
        public void Report(T value) => report(value);
    }

    private static bool IsHuggingFaceHost(Uri sourceUri) =>
        sourceUri.Host.Equals("huggingface.co", StringComparison.OrdinalIgnoreCase);

    private Uri MaybePreferClassicCdn(Uri sourceUri)
    {
        if (!downloadOptions.DisableXet ||
            !sourceUri.Host.Equals("huggingface.co", StringComparison.OrdinalIgnoreCase))
        {
            return sourceUri;
        }

        string existingQuery = sourceUri.Query.TrimStart('?');
        string newQuery = string.IsNullOrEmpty(existingQuery)
            ? "download=true"
            : $"{existingQuery}&download=true";
        return new UriBuilder(sourceUri) { Query = newQuery }.Uri;
    }

    private void ThrowIfDisposed()
    {
        ObjectDisposedException.ThrowIf(disposed, this);
    }

    private static void DeleteIfExists(string path)
    {
        try
        {
            if (File.Exists(path))
            {
                File.Delete(path);
            }
        }
        catch
        {
            // Preserve the original download failure.
        }
    }

    private static long? ResolveTotalContentLength(
        HttpResponseMessage response,
        long existingBytes,
        bool isResuming)
    {
        if (isResuming && response.Content.Headers.ContentRange?.Length is long totalLength)
        {
            return totalLength;
        }

        return response.Content.Headers.ContentLength is long contentLength
            ? existingBytes + contentLength
            : null;
    }
}
