using System.Diagnostics.CodeAnalysis;

namespace Trackdub.Inference.Runtime.WinMlCatalog;

/// <summary>
/// Compares AMD Windows driver versions against a minimum across the two numbering
/// namespaces AMD reports: the display-driver (package) version (e.g. 24.20.33.01) and the
/// Windows Driver Store version (e.g. 32.0.12033.1030). The registry DriverVersion value on
/// real machines is the Driver Store version, while AMD release notes list both. Values with a
/// major component below 30 are treated as package versions; 30+ as Driver Store versions.
/// </summary>
public static class AmdDriverVersion
{
    private const int DriverStoreMajorThreshold = 30;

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

    public static bool MeetsMinimum(
        Version actual,
        Version packageMinimum,
        Version driverStoreMinimum)
    {
        Version minimum = actual.Major >= DriverStoreMajorThreshold ? driverStoreMinimum : packageMinimum;
        return actual >= minimum;
    }
}
