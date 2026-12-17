using System.Diagnostics.CodeAnalysis;

namespace Trackdub.Inference.Runtime.WinMlCatalog;

/// <summary>
/// Parses and compares the AMD display-class registry <c>DriverVersion</c>, which Windows reports
/// as the Driver Store version (for example 32.0.12033.1030). AMD release notes list a separate
/// package version (for example 24.20.33.01) that is not comparable with it, and Driver Store
/// values can have a major component below 30, so the numbering namespace is never inferred:
/// callers compare against the Driver Store minimum only, and a package-style value fails closed.
/// </summary>
public static class AmdDriverVersion
{
    public static bool TryParse(string? value, [NotNullWhen(true)] out Version? version)
    {
        version = null;
        if (string.IsNullOrWhiteSpace(value))
        {
            return false;
        }

        string trimmed = value.Trim();
        int comma = trimmed.IndexOf(',', StringComparison.Ordinal);
        if (comma >= 0)
        {
            trimmed = trimmed[..comma];
        }

        if (!Version.TryParse(trimmed, out Version? parsed))
        {
            return false;
        }

        version = parsed;
        return true;
    }

    public static bool MeetsDriverStoreMinimum(Version actual, Version driverStoreMinimum)
    {
        ArgumentNullException.ThrowIfNull(actual);
        ArgumentNullException.ThrowIfNull(driverStoreMinimum);
        return actual >= driverStoreMinimum;
    }
}
