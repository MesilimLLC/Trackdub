using System.Globalization;
using System.Net;
using System.Net.Http.Headers;
using Trackdub.Contracts;

namespace Trackdub.Infrastructure.Components;

/// <summary>What <see cref="ResumablePartTransfer"/> fetches: one archive, split into parts, with pinned size and SHA-256. <c>VerifyArchiveAsync</c> checks the assembled archive while it is still in the cache.</summary>
public sealed record PartTransferRequest(
    string ComponentId,
    string PackageId,
    string? DownloadUrl,
    string RuntimeVersion,
    int PartCount,
    long SizeBytes,
    string Sha256,
    Func<string, CancellationToken, Task> VerifyArchiveAsync);

/// <summary>
/// Downloads the parts of one component archive into a cache that survives across runs, resuming
/// interrupted parts with HTTP <c>Range</c> requests and renewing expiring or refused URLs through
/// <see cref="IComponentPackageAuthorizer"/>.
/// </summary>
/// <remarks>
/// Cache layout: <c>&lt;componentsRoot&gt;/.downloads/&lt;componentId&gt;/&lt;packageId&gt;-&lt;sha256[0..12]&gt;/</c>
/// holds <c>archive.partial</c> (the parts appended in order) and one <c>partNNN.done</c> marker per
/// finished part (its byte length). A new pinned SHA-256 gives a new directory, so stale bytes are
/// never reused. <see cref="DownloadAsync"/> runs the caller's verification on the assembled archive
/// before copying it to the requested destination. The caller deletes the cache through
/// <see cref="DeleteCache"/> after the component installation succeeds, or when verification fails
/// with a size overrun or checksum mismatch; any other failure keeps the cache so the next attempt resumes.
/// </remarks>
public sealed class ResumablePartTransfer(
    HttpClient httpClient,
    IComponentPackageAuthorizer authorizer,
    IApplicationLogger logger,
    TimeProvider? timeProvider = null,
    Func<TimeSpan, CancellationToken, Task>? delay = null)
{
    public const string DownloadsDirectoryName = ".downloads";
    public const string ArchiveFileName = "archive.partial";

    /// <summary>Authorizer code when URLs keep being refused after <see cref="MaxRenewalsWithoutProgress"/> renewals.</summary>
    public const string RenewalExhaustedCode = "authorization_renewal_exhausted";

    /// <summary>Authorizer code when the authorizer returned a part list that does not match the catalog.</summary>
    public const string InvalidAuthorizationCode = "invalid_authorization";

    /// <summary>Renewals allowed in a row without receiving any bytes before the transfer gives up.</summary>
    public const int MaxRenewalsWithoutProgress = 3;

    /// <summary>Attempts for one authorization call when the authorizer reports a retryable failure.</summary>
    public const int MaxAuthorizationAttempts = 4;

    private static readonly TimeSpan RenewalLeadTime = TimeSpan.FromSeconds(60);
    private static readonly TimeSpan MaxBackoff = TimeSpan.FromSeconds(30);

    private readonly TimeProvider time = timeProvider ?? TimeProvider.System;
    private readonly Func<TimeSpan, CancellationToken, Task> delayAsync = delay ?? Task.Delay;

    /// <summary>Cache directory for one package, under the component store root.</summary>
    public static string GetCacheDirectory(string componentsRoot, PartTransferRequest request)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(componentsRoot);
        ArgumentNullException.ThrowIfNull(request);
        string sha = request.Sha256.Length >= 12 ? request.Sha256[..12] : request.Sha256;
        return Path.Join(componentsRoot, DownloadsDirectoryName, request.ComponentId, $"{request.PackageId}-{sha.ToLowerInvariant()}");
    }

    /// <summary>
    /// Fetches every part into <paramref name="cacheDirectory"/> and verifies the assembled archive
    /// there. Returns the verified archive's path (<c>&lt;cacheDirectory&gt;/archive.partial</c>); the
    /// caller owns its lifetime and decides when to delete it via <see cref="DeleteCache"/>. Use this
    /// to extract from the cache directly when a second copy would double the archive's disk footprint.
    /// <paramref name="onBytes"/> receives the archive bytes held so far.
    /// </summary>
    public async Task<string> DownloadToCacheAsync(
        PartTransferRequest request,
        string cacheDirectory,
        Action<long>? onBytes,
        CancellationToken cancellationToken)
    {
        ArgumentNullException.ThrowIfNull(request);
        ArgumentException.ThrowIfNullOrWhiteSpace(cacheDirectory);
        Directory.CreateDirectory(cacheDirectory);
        string archivePath = Path.Join(cacheDirectory, ArchiveFileName);

        ComponentPackageAuthorization authorization =
            await AuthorizeAsync(request, renewal: false, cancellationToken).ConfigureAwait(false);
        int renewalsWithoutProgress = 0;
        byte[] buffer = new byte[65536];

        await using (FileStream output = new(archivePath, FileMode.OpenOrCreate, FileAccess.ReadWrite, FileShare.None))
        {
            long doneOffset = 0;
            for (int partIndex = 1; partIndex <= request.PartCount; partIndex++)
            {
                string marker = MarkerPath(cacheDirectory, partIndex);
                long? doneLength = ReadMarker(marker);
                if (doneLength is long length && doneOffset + length <= output.Length)
                {
                    doneOffset += length;
                    onBytes?.Invoke(doneOffset);
                    continue;
                }

                DeleteMarkersFrom(cacheDirectory, partIndex, request.PartCount);
                bool restartedPart = false;
                long? declaredPartLength = null;
                while (true)
                {
                    cancellationToken.ThrowIfCancellationRequested();
                    if (IsExpiring(authorization))
                    {
                        authorization = await AuthorizeAsync(request, renewal: true, cancellationToken).ConfigureAwait(false);
                    }

                    long resumeFrom = Math.Max(0, output.Length - doneOffset);
                    Uri url = PartUrl(authorization, partIndex, request);
                    using var message = new HttpRequestMessage(HttpMethod.Get, url);
                    if (resumeFrom > 0)
                    {
                        message.Headers.Range = new RangeHeaderValue(resumeFrom, null);
                    }

                    using HttpResponseMessage response = await httpClient
                        .SendAsync(message, HttpCompletionOption.ResponseHeadersRead, cancellationToken)
                        .ConfigureAwait(false);

                    if (response.StatusCode is HttpStatusCode.Unauthorized or HttpStatusCode.Forbidden)
                    {
                        renewalsWithoutProgress++;
                        if (renewalsWithoutProgress > MaxRenewalsWithoutProgress)
                        {
                            throw new ComponentPackageAuthorizationException(
                                RenewalExhaustedCode,
                                retryable: true,
                                $"Download of package '{request.PackageId}' was refused ({(int)response.StatusCode}) after {MaxRenewalsWithoutProgress} URL renewals.");
                        }

                        logger.LogInformation(
                            $"Download URL for '{request.PackageId}' part {partIndex} was refused ({(int)response.StatusCode}); renewing.");
                        authorization = await AuthorizeAsync(request, renewal: true, cancellationToken).ConfigureAwait(false);
                        continue;
                    }

                    RangeOutcome outcome = CheckRange(response, resumeFrom);
                    if (outcome == RangeOutcome.PartComplete)
                    {
                        break;
                    }

                    if (outcome == RangeOutcome.RestartPart)
                    {
                        // Restart once; a second mismatch is a transient HTTP failure that keeps the cache.
                        if (restartedPart)
                        {
                            throw new HttpRequestException(
                                $"Part {partIndex} of '{request.PackageId}' does not continue at byte {resumeFrom} after a restart ({(int)response.StatusCode}).",
                                null,
                                response.StatusCode);
                        }

                        restartedPart = true;
                        output.SetLength(doneOffset);
                        continue;
                    }

                    if (response.StatusCode != HttpStatusCode.PartialContent)
                    {
                        // A full body (200) replaces whatever partial bytes this part had.
                        output.SetLength(doneOffset);
                    }

                    output.Seek(0, SeekOrigin.End);
                    await using Stream content = await response.Content.ReadAsStreamAsync(cancellationToken).ConfigureAwait(false);
                    long responseBytes = 0;
                    int read;
                    while ((read = await content.ReadAsync(buffer.AsMemory(), cancellationToken).ConfigureAwait(false)) > 0)
                    {
                        if (output.Length + read > request.SizeBytes)
                        {
                            throw new ComponentPackageIntegrityException(
                                $"Package '{request.PackageId}' exceeds the declared size of {request.SizeBytes} bytes.");
                        }

                        await output.WriteAsync(buffer.AsMemory(0, read), cancellationToken).ConfigureAwait(false);
                        renewalsWithoutProgress = 0;
                        responseBytes += read;
                        onBytes?.Invoke(output.Length);
                    }

                    if (response.StatusCode == HttpStatusCode.PartialContent)
                    {
                        ContentRangeHeaderValue range = response.Content.Headers.ContentRange!;
                        long expectedResponseBytes = range.To!.Value - range.From!.Value + 1;
                        if (responseBytes != expectedResponseBytes)
                        {
                            throw new HttpRequestException(
                                $"Part {partIndex} of '{request.PackageId}' returned {responseBytes} bytes for a declared range of {expectedResponseBytes} bytes.");
                        }

                        long responsePartLength = range.Length!.Value;
                        if (declaredPartLength is long previousLength && previousLength != responsePartLength)
                        {
                            throw new HttpRequestException(
                                $"Part {partIndex} of '{request.PackageId}' changed its declared length from {previousLength} to {responsePartLength} bytes.");
                        }

                        declaredPartLength = responsePartLength;
                        long receivedPartLength = output.Length - doneOffset;
                        if (receivedPartLength < responsePartLength)
                        {
                            continue;
                        }

                        if (receivedPartLength > responsePartLength)
                        {
                            throw new ComponentPackageIntegrityException(
                                $"Package '{request.PackageId}' part {partIndex} exceeds its declared range length of {responsePartLength} bytes.");
                        }
                    }

                    break;
                }

                await output.FlushAsync(cancellationToken).ConfigureAwait(false);
                long partLength = output.Length - doneOffset;
                await File.WriteAllTextAsync(marker, partLength.ToString(CultureInfo.InvariantCulture), cancellationToken)
                    .ConfigureAwait(false);
                doneOffset = output.Length;
            }
        }

        // Verified while the archive is still in the cache, so a failure other than a terminal
        // mismatch leaves the resume state intact.
        await request.VerifyArchiveAsync(archivePath, cancellationToken).ConfigureAwait(false);

        return archivePath;
    }

    /// <summary>
    /// Fetches every part into <paramref name="cacheDirectory"/>, verifies the assembled archive, and
    /// copies it to <paramref name="destinationPath"/>. The cache copy remains for the caller to
    /// dispose of via <see cref="DeleteCache"/>. <paramref name="onBytes"/> receives the archive bytes held so far.
    /// </summary>
    public async Task DownloadAsync(
        PartTransferRequest request,
        string cacheDirectory,
        string destinationPath,
        Action<long>? onBytes,
        CancellationToken cancellationToken)
    {
        ArgumentNullException.ThrowIfNull(request);
        ArgumentException.ThrowIfNullOrWhiteSpace(cacheDirectory);
        ArgumentException.ThrowIfNullOrWhiteSpace(destinationPath);
        string archivePath = await DownloadToCacheAsync(request, cacheDirectory, onBytes, cancellationToken)
            .ConfigureAwait(false);

        string? destinationDirectory = Path.GetDirectoryName(destinationPath);
        if (!string.IsNullOrEmpty(destinationDirectory))
        {
            Directory.CreateDirectory(destinationDirectory);
        }

        File.Copy(archivePath, destinationPath, overwrite: true);
    }

    /// <summary>
    /// Deletes a package cache directory and its now-empty parents up to the component store root.
    /// Failures are ignored; a leftover cache is reused or replaced by the next run.
    /// </summary>
    public static void DeleteCache(string componentsRoot, string cacheDirectory)
    {
        try
        {
            if (Directory.Exists(cacheDirectory))
            {
                Directory.Delete(cacheDirectory, recursive: true);
            }

            string root = Path.GetFullPath(componentsRoot);
            string? parent = Path.GetDirectoryName(Path.GetFullPath(cacheDirectory));
            while (parent is not null &&
                parent.Length > root.Length &&
                parent.StartsWith(root, StringComparison.OrdinalIgnoreCase) &&
                Directory.Exists(parent) &&
                !Directory.EnumerateFileSystemEntries(parent).Any())
            {
                Directory.Delete(parent);
                parent = Path.GetDirectoryName(parent);
            }
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
        {
            // Best effort.
        }
    }

    private async Task<ComponentPackageAuthorization> AuthorizeAsync(
        PartTransferRequest request,
        bool renewal,
        CancellationToken cancellationToken)
    {
        var authorizationRequest = new ComponentPackageAuthorizationRequest(
            request.ComponentId,
            request.PackageId,
            request.RuntimeVersion,
            request.PartCount,
            renewal,
            request.DownloadUrl);
        for (int attempt = 1; ; attempt++)
        {
            try
            {
                ComponentPackageAuthorization authorization = await authorizer
                    .AuthorizeAsync(authorizationRequest, cancellationToken)
                    .ConfigureAwait(false);
                Validate(authorization, request);
                return authorization;
            }
            catch (ComponentPackageAuthorizationException ex) when (ex.Retryable && attempt < MaxAuthorizationAttempts)
            {
                TimeSpan backoff = TimeSpan.FromSeconds(Math.Min(Math.Pow(2, attempt), MaxBackoff.TotalSeconds));
                logger.LogWarning(
                    $"Authorization for package '{request.PackageId}' failed ({ex.Code}); retrying in {backoff.TotalSeconds:0} s.");
                await delayAsync(backoff, cancellationToken).ConfigureAwait(false);
            }
        }
    }

    private static void Validate(ComponentPackageAuthorization authorization, PartTransferRequest request)
    {
        bool valid = authorization?.Parts is { } parts &&
            parts.Count == request.PartCount &&
            Enumerable.Range(1, request.PartCount).All(index => parts.Count(part => part.Index == index) == 1) &&
            parts.All(static part => IsAllowedPartUrl(part.Url));
        if (!valid)
        {
            throw new ComponentPackageAuthorizationException(
                InvalidAuthorizationCode,
                retryable: false,
                $"Authorization for package '{request.PackageId}' did not return exactly one HTTPS URL for each of its {request.PartCount} parts.");
        }
    }

    private enum RangeOutcome
    {
        WriteBody,
        PartComplete,
        RestartPart,
    }

    /// <summary>
    /// Decides what a part response means for the bytes already held. 416: the part is complete only
    /// when the server's total equals what we hold. 206: it must start exactly at
    /// <paramref name="resumeFrom"/>, otherwise its bytes would be spliced in at the wrong place.
    /// A full 200 body always replaces the part. The caller restarts the part once on a mismatch.
    /// </summary>
    private static RangeOutcome CheckRange(HttpResponseMessage response, long resumeFrom) =>
        response.StatusCode == HttpStatusCode.RequestedRangeNotSatisfiable
            ? ClassifyRangeNotSatisfiable(response.Content.Headers.ContentRange, resumeFrom)
            : ClassifySuccess(response, resumeFrom);

    /// <summary>416 with <c>Content-Range: bytes */N</c>: complete only when N equals the bytes we hold.</summary>
    private static RangeOutcome ClassifyRangeNotSatisfiable(ContentRangeHeaderValue? range, long resumeFrom) =>
        resumeFrom > 0 && range?.Length == resumeFrom ? RangeOutcome.PartComplete : RangeOutcome.RestartPart;

    /// <summary>A 200 always replaces the part; a 206 must provide a valid range starting at <paramref name="resumeFrom"/>.</summary>
    private static RangeOutcome ClassifySuccess(HttpResponseMessage response, long resumeFrom)
    {
        response.EnsureSuccessStatusCode();
        ContentRangeHeaderValue? range = response.Content.Headers.ContentRange;
        return response.StatusCode != HttpStatusCode.PartialContent ||
            (range?.From == resumeFrom && range.To is long to && range.Length is long length && to >= resumeFrom && to < length)
            ? RangeOutcome.WriteBody
            : RangeOutcome.RestartPart;
    }

    /// <summary>
    /// Part URLs can carry credentials (a signed SAS query), so they must be HTTPS. Plain HTTP is
    /// accepted only for a loopback host (127.0.0.1, ::1, localhost) used in local development.
    /// </summary>
    internal static bool IsAllowedPartUrl(Uri? url) =>
        url is { IsAbsoluteUri: true } &&
        (url.Scheme == Uri.UriSchemeHttps || (url.Scheme == Uri.UriSchemeHttp && url.IsLoopback));

    private bool IsExpiring(ComponentPackageAuthorization authorization) =>
        authorization.ExpiresAt is DateTimeOffset expiresAt && expiresAt - time.GetUtcNow() <= RenewalLeadTime;

    private static Uri PartUrl(ComponentPackageAuthorization authorization, int partIndex, PartTransferRequest request) =>
        authorization.Parts.FirstOrDefault(part => part.Index == partIndex)?.Url
        ?? throw new ComponentPackageAuthorizationException(
            InvalidAuthorizationCode, retryable: false, $"Authorization for package '{request.PackageId}' has no URL for part {partIndex}.");

    private static string MarkerPath(string cacheDirectory, int partIndex) =>
        Path.Join(cacheDirectory, $"part{partIndex:D3}.done");

    /// <summary>Markers after a part being re-fetched describe bytes that will be overwritten.</summary>
    private static void DeleteMarkersFrom(string cacheDirectory, int firstIndex, int partCount)
    {
        for (int index = firstIndex; index <= partCount; index++)
        {
            string marker = MarkerPath(cacheDirectory, index);
            if (File.Exists(marker))
            {
                File.Delete(marker);
            }
        }
    }

    private static long? ReadMarker(string path)
    {
        try
        {
            return File.Exists(path) &&
                long.TryParse(File.ReadAllText(path).Trim(), NumberStyles.None, CultureInfo.InvariantCulture, out long length)
                ? length
                : null;
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
        {
            return null;
        }
    }
}
