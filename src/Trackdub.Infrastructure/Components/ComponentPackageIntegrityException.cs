namespace Trackdub.Infrastructure.Components;

/// <summary>
/// The downloaded archive is wrong: it exceeds its declared size or fails the pinned size or SHA-256
/// check. Only this failure discards the resumable download cache; every other failure keeps it so
/// the next attempt resumes.
/// </summary>
public sealed class ComponentPackageIntegrityException : InvalidOperationException
{
    public ComponentPackageIntegrityException()
        : base("Component package integrity check failed.")
    {
    }

    public ComponentPackageIntegrityException(string message)
        : base(message)
    {
    }

    public ComponentPackageIntegrityException(string message, Exception innerException)
        : base(message, innerException)
    {
    }
}
