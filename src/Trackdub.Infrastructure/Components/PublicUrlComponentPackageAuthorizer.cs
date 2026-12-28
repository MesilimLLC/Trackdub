using Trackdub.Contracts;

namespace Trackdub.Infrastructure.Components;

/// <summary>
/// Default <see cref="IComponentPackageAuthorizer"/>: the catalog URL is public, so a single-part
/// package is fetched from it and part <c>N</c> of a multi-part package from <c>&lt;url&gt;.partNNN</c>.
/// The URLs never expire.
/// </summary>
public sealed class PublicUrlComponentPackageAuthorizer : IComponentPackageAuthorizer
{
    public const string MissingUrlCode = "no_download_url";

    public Task<ComponentPackageAuthorization> AuthorizeAsync(
        ComponentPackageAuthorizationRequest request,
        CancellationToken cancellationToken)
    {
        ArgumentNullException.ThrowIfNull(request);
        cancellationToken.ThrowIfCancellationRequested();
        if (string.IsNullOrWhiteSpace(request.DownloadUrl) ||
            !Uri.TryCreate(request.DownloadUrl, UriKind.Absolute, out Uri? baseUri))
        {
            throw new ComponentPackageAuthorizationException(
                MissingUrlCode,
                retryable: false,
                $"Package '{request.PackageId}' of '{request.ComponentId}' has no public download URL.");
        }

        if (request.PartCount < 1)
        {
            throw new ArgumentOutOfRangeException(nameof(request), request.PartCount, "PartCount must be at least 1.");
        }

        ComponentPackagePartLocation[] parts = request.PartCount == 1
            ? [new ComponentPackagePartLocation(1, baseUri)]
            : [.. Enumerable.Range(1, request.PartCount).Select(index => new ComponentPackagePartLocation(index, BuildPartUrl(baseUri, index)))];
        return Task.FromResult(new ComponentPackageAuthorization(parts, ExpiresAt: null));
    }

    /// <summary>Appends <c>.partNNN</c> to the URL path, keeping any query string.</summary>
    public static Uri BuildPartUrl(Uri url, int partIndex)
    {
        ArgumentNullException.ThrowIfNull(url);
        var builder = new UriBuilder(url);
        builder.Path += $".part{partIndex:D3}";
        return builder.Uri;
    }
}
