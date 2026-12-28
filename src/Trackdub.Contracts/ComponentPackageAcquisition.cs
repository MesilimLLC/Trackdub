namespace Trackdub.Contracts;

/// <summary>
/// Turns a catalog component package into the URLs its parts are fetched from. The default
/// implementation returns the catalog's public URLs; a host can register its own implementation
/// (for example one that asks a licensing service for short-lived signed URLs) before
/// <c>AddTrackdub()</c>. Integrity never comes from the authorizer: size and SHA-256 are always
/// the pinned catalog values.
/// </summary>
public interface IComponentPackageAuthorizer
{
    Task<ComponentPackageAuthorization> AuthorizeAsync(
        ComponentPackageAuthorizationRequest request,
        CancellationToken cancellationToken);
}

/// <summary>
/// One authorization request. <paramref name="Renewal"/> is true when earlier URLs expired or were
/// refused mid-transfer. <paramref name="DownloadUrl"/> is the catalog URL, when the catalog has one.
/// </summary>
public sealed record ComponentPackageAuthorizationRequest(
    string ComponentId,
    string PackageId,
    string RuntimeVersion,
    int PartCount,
    bool Renewal,
    string? DownloadUrl = null);

/// <summary>Where one part (1-based <paramref name="Index"/>) of a package is fetched from.</summary>
public sealed record ComponentPackagePartLocation(int Index, Uri Url);

/// <summary>
/// URLs for every part of a package. <paramref name="ExpiresAt"/> is null when the URLs do not expire.
/// </summary>
public sealed record ComponentPackageAuthorization(
    IReadOnlyList<ComponentPackagePartLocation> Parts,
    DateTimeOffset? ExpiresAt);

/// <summary>
/// Authorization was refused or could not be obtained. <see cref="Code"/> is a stable machine-readable
/// reason (for example <c>feature_not_enabled</c>); <see cref="Retryable"/> marks transient failures.
/// </summary>
public sealed class ComponentPackageAuthorizationException : Exception
{
    public ComponentPackageAuthorizationException()
        : this("authorization_failed", retryable: false, "Component package authorization failed.")
    {
    }

    public ComponentPackageAuthorizationException(string message)
        : this("authorization_failed", retryable: false, message)
    {
    }

    public ComponentPackageAuthorizationException(string message, Exception innerException)
        : base(message, innerException)
    {
        Code = "authorization_failed";
    }

    public ComponentPackageAuthorizationException(string code, bool retryable, string message, Exception? innerException = null)
        : base(message, innerException)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(code);
        Code = code;
        Retryable = retryable;
    }

    public string Code { get; }

    public bool Retryable { get; }
}
