namespace Trackdub.Inference.Runtime.WinMlCatalog;

public static class AmdGpuProviderConstants
{
    public const string OrtExecutionProviderName = "AMDGPUExecutionProvider";

    /// <summary>Windows 11 24H2 minimum build for the Windows ML catalog AMDGPU EP.</summary>
    public const int WindowsMinimumBuild = 26100;

    /// <summary>Minimum Adrenalin driver release per Microsoft Learn supported execution providers.</summary>
    public const string MinimumAdrenalinVersion = "24.12.1";

    /// <summary>
    /// Minimum AMD driver version string (the registry DriverVersion value) for Adrenalin 24.12.1:
    /// AMD package version 24.20.33.01 (Windows Driver Store version 32.0.12033.1030).
    /// </summary>
    public const string WindowsMinimumDriverVersion = "24.20.33.01";

    /// <summary>Parsed <see cref="WindowsMinimumDriverVersion"/> for version comparisons.</summary>
    public static readonly Version WindowsMinimumDriverVersionParsed = new(24, 20, 33, 1);

    /// <summary>Detail for the legacy explicit hardware probe path (kept for callers that probe only).</summary>
    public const string HardwareProbeOnlyDetail =
        "AMDGPU is only available through the Windows ML catalog on Windows 11 24H2+ with Adrenalin "
        + MinimumAdrenalinVersion + " or later.";
}
