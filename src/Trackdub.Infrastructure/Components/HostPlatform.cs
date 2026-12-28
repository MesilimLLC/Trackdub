using System.Runtime.InteropServices;
namespace Trackdub.Infrastructure.Components;
/// <summary>Operating system ("windows"|"linux"|"macos") and CPU architecture ("x64"|"arm64"|other) of the host.</summary>
public sealed record HostPlatform(string Os, string Arch)
{
    public static HostPlatform Current()
    {
        string os = OperatingSystem.IsWindows() ? "windows"
            : OperatingSystem.IsLinux() ? "linux"
            : OperatingSystem.IsMacOS() ? "macos"
            : "other";
        string arch = RuntimeInformation.OSArchitecture switch
        {
            Architecture.X64 => "x64",
            Architecture.Arm64 => "arm64",
            Architecture.X86 => "x86",
            var other => other.ToString().ToLowerInvariant(),
        };
        return new HostPlatform(os, arch);
    }
}
