namespace Trackdub.Inference.Runtime.Planning;

/// <summary>
/// Converts a platform supplied physical-device identity into an opaque, installation-scoped
/// binding key. Callers pass raw identifiers only in memory; implementations must not persist
/// or expose them.
/// </summary>
public interface IHardwareBindingIdentityProvider
{
    /// <summary>Creates a stable opaque key, or returns null when identity cannot be trusted.</summary>
    string? CreateBindingKey(string platformIdentity);
}
