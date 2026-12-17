using System.Runtime.Versioning;
using Trackdub.Contracts.ApplicationContracts;
using Trackdub.Inference.Runtime.WinMlCatalog;

namespace Trackdub.Inference.Onnx.WinMlCatalog;

[SupportedOSPlatform("windows10.0.19041.0")]
internal static class WindowsAmdGpuCatalogHardwareGate
{
    public static (bool Eligible, WinMlCatalogReadinessBlocker Blocker, string Detail) Evaluate()
    {
        if (!OperatingSystem.IsWindows())
        {
            return (false, WinMlCatalogReadinessBlocker.PlatformUnsupported, "AMDGPU catalog route is Windows-only.");
        }

        int build = Environment.OSVersion.Version.Build;
        if (build < AmdGpuProviderConstants.WindowsMinimumBuild)
        {
            return (
                false,
                WinMlCatalogReadinessBlocker.OsVersionUnsupported,
                $"Windows build {build} is below required {AmdGpuProviderConstants.WindowsMinimumBuild} (Windows 11 24H2+).");
        }

        if (!WindowsCatalogHardwareProbe.TryGetPrimaryAmdAdapter(out string? adapterName, out string? driverVersion))
        {
            return (
                false,
                WinMlCatalogReadinessBlocker.GpuVendorMismatch,
                "No AMD GPU detected for the Windows ML AMDGPU catalog EP.");
        }

        string normalized = NormalizeDriverVersion(driverVersion);
        if (!Version.TryParse(normalized, out Version? actual))
        {
            return (
                false,
                WinMlCatalogReadinessBlocker.DriverVersionMismatch,
                $"AMD driver '{driverVersion ?? "unknown"}' on '{adapterName}' could not be parsed; " +
                $"AMDGPU requires Adrenalin {AmdGpuProviderConstants.MinimumAdrenalinVersion} or later.");
        }

        if (actual < AmdGpuProviderConstants.WindowsMinimumDriverVersionParsed)
        {
            return (
                false,
                WinMlCatalogReadinessBlocker.DriverVersionMismatch,
                $"AMD driver '{normalized}' on '{adapterName}' is below required Adrenalin " +
                $"{AmdGpuProviderConstants.MinimumAdrenalinVersion} or later.");
        }

        return (
            true,
            WinMlCatalogReadinessBlocker.None,
            $"AMD GPU '{adapterName}' meets the Windows ML AMDGPU catalog hardware gates.");
    }

    private static string NormalizeDriverVersion(string? version)
    {
        if (string.IsNullOrWhiteSpace(version))
        {
            return string.Empty;
        }

        string trimmed = version.Trim();
        int comma = trimmed.IndexOf(',', StringComparison.Ordinal);
        if (comma >= 0)
        {
            trimmed = trimmed[..comma];
        }

        return trimmed;
    }
}
