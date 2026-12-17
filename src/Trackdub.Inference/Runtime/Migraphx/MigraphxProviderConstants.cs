using Trackdub.Contracts.ApplicationContracts;

namespace Trackdub.Inference.Runtime.Migraphx;

public static class MigraphxProviderConstants
{
    public const string OrtExecutionProviderName = "MIGraphXExecutionProvider";

    public static string ProviderIdWinMl => MigraphxProviderIds.WinMl;

    public static string ProviderIdRocm => MigraphxProviderIds.Rocm;

    public static string ProviderIdLinMl => MigraphxProviderIds.LinMl;

    /// <summary>Windows 11 24H2 minimum build per Windows ML MIGraphX documentation.</summary>
    public const int WindowsMinimumBuild = 26100;

    /// <summary>
    /// Minimum AMD display-driver (package) version for the Windows ML MIGraphX EP ("or later"):
    /// 25.10.13.09 (Adrenalin 25.6.3).
    /// </summary>
    public const string WindowsRequiredAmdDriverVersion = "25.10.13.09";

    /// <summary>Parsed <see cref="WindowsRequiredAmdDriverVersion"/> (package namespace).</summary>
    public static readonly Version WindowsRequiredAmdDriverVersionParsed =
        new(25, 10, 13, 9);

    /// <summary>
    /// Minimum Windows Driver Store version for 25.10.13.09 (Adrenalin 25.6.3): 32.0.21013.9005.
    /// Real Windows registries report this namespace as DriverVersion.
    /// </summary>
    public const string WindowsRequiredAmdDriverStoreVersion = "32.0.21013.9005";

    /// <summary>Parsed <see cref="WindowsRequiredAmdDriverStoreVersion"/> (Driver Store namespace).</summary>
    public static readonly Version WindowsRequiredAmdDriverStoreVersionParsed =
        new(32, 0, 21013, 9005);

    /// <summary>The ROCm MIGraphX C API library the Linux plugin EP links against.</summary>
    public const string LinuxRuntimeLibrary = "libmigraphx_c.so.3";

    public const string LinuxInstallHint =
        "Install ROCm with MIGraphX 2.17 or newer (libmigraphx_c.so.3 under /opt/rocm/lib); Trackdub then " +
        "installs AMD's MIGraphX plugin EP through the LinML catalog.";
}
