using System.Runtime.Versioning;
using System.Text.RegularExpressions;

namespace Trackdub.Inference.Onnx.Runtime;

/// <summary>
/// Parses /sys/bus/pci/devices to enumerate GPU-class PCI devices on Linux.
/// Shared between LinuxDeviceEnumerator and MachineHardwareProfileProvider.
/// </summary>
[SupportedOSPlatform("linux")]
internal static class LinuxPciDeviceScanner
{
    // PCI class codes for display/GPU devices (upper 3 nibbles of the 6-hex-digit class field)
    private const uint PciClassVga = 0x030000;
    private const uint PciClass3DCtrl = 0x030200;
    private const uint PciClassDisplay = 0x038000;

    private const uint VendorNvidia = 0x10de;
    private const uint VendorAmd = 0x1002;
    private const uint VendorIntel = 0x8086;

    internal sealed record PciGpuDevice(
        string Address,
        GpuVendor Vendor,
        long VramMb,
        uint? HardwareVendorId = null,
        uint? HardwareDeviceId = null);

    internal enum GpuVendor { Unknown, Nvidia, Amd, Intel }

    /// <summary>
    /// GPUs in PCI address order, so every scan of the same devices numbers them alike.
    /// </summary>
    internal static IReadOnlyList<PciGpuDevice> EnumerateGpus(ISysfsReader sysfs)
    {
        const string pciBase = "/sys/bus/pci/devices";
        var result = new List<PciGpuDevice>();

        foreach (string deviceDir in sysfs.EnumerateDirectories(pciBase))
        {
            string classPath = Path.Join(deviceDir, "class");
            string? classText = sysfs.ReadAllText(classPath)?.Trim();
            if (classText is null || !TryParseHex(classText, out uint classCode))
                continue;

            uint classGroup = classCode & 0xFFFF00;
            if (classGroup != PciClassVga && classGroup != PciClass3DCtrl && classGroup != PciClassDisplay)
                continue;

            string address = Path.GetFileName(deviceDir);
            GpuVendor vendor = ReadVendor(sysfs, deviceDir);
            uint? vendorId = ReadPciId(sysfs, deviceDir, "vendor");
            uint? deviceId = ReadPciId(sysfs, deviceDir, "device");
            long vramMb = ReadVramMb(sysfs, deviceDir, address, vendor);
            result.Add(new PciGpuDevice(address, vendor, vramMb, vendorId, deviceId));
        }

        return result.OrderBy(static gpu => gpu.Address, StringComparer.OrdinalIgnoreCase).ToArray();
    }

    private static readonly Regex PciAddressPattern = new(
        @"^[0-9a-fA-F]{4,}:[0-9a-fA-F]{2}:[0-9a-fA-F]{2}\.[0-7]$",
        RegexOptions.CultureInvariant,
        TimeSpan.FromSeconds(1));

    /// <summary>
    /// The PCI address of the GPU that <see cref="LinuxDeviceEnumerator"/> numbered <paramref name="gpuIndex"/>,
    /// or <see langword="null"/> when that position in the scan now holds another vendor or device.
    /// </summary>
    internal static string? GpuAddressAt(ISysfsReader sysfs, int? gpuIndex, uint? vendorId, uint? deviceId)
    {
        IReadOnlyList<PciGpuDevice> gpus = EnumerateGpus(sysfs);
        return gpuIndex is int index && index >= 0 && index < gpus.Count
            && gpus[index].HardwareVendorId == vendorId
            && gpus[index].HardwareDeviceId == deviceId
                ? gpus[index].Address
                : null;
    }

    internal static IReadOnlyList<string> EnumerateIntelNpuAddresses(ISysfsReader sysfs)
    {
        const string driverDevicesPath = "/sys/bus/pci/drivers/intel_vpu";
        if (!sysfs.DirectoryExists(driverDevicesPath))
        {
            return [];
        }

        return sysfs.EnumerateDirectories(driverDevicesPath)
            .Select(Path.GetFileName)
            // The driver directory also links to its module, which is not a device.
            .Where(static address => address is not null && PciAddressPattern.IsMatch(address))
            .Select(static address => address!)
            .Distinct(StringComparer.OrdinalIgnoreCase)
            .Order(StringComparer.OrdinalIgnoreCase)
            .ToArray();
    }

    internal static bool HasIntelNpu(ISysfsReader sysfs) => EnumerateIntelNpuAddresses(sysfs).Count > 0;

    internal static bool HasAnyGpu(ISysfsReader sysfs) => EnumerateGpus(sysfs).Count > 0;

    internal static string? DetectPrimaryVendorName(ISysfsReader sysfs)
    {
        IReadOnlyList<PciGpuDevice> gpus = EnumerateGpus(sysfs);
        if (gpus.Count == 0) return null;
        // Callers use this name only when NVML names no device, which on an NVIDIA card usually means
        // its driver is not loaded, so compute and encoding have to go to another GPU. An Intel iGPU
        // (00:02.0) or a server's management display often has the lowest PCI address.
        bool nvidiaDriverLoaded = sysfs.DirectoryExists("/proc/driver/nvidia/gpus");
        PciGpuDevice primary = gpus.OrderBy(gpu => gpu.Vendor switch
        {
            GpuVendor.Amd => 0,
            GpuVendor.Nvidia when nvidiaDriverLoaded => 1,
            GpuVendor.Intel => 2,
            GpuVendor.Nvidia => 3,
            _ => 4,
        }).First();
        return primary.Vendor switch
        {
            GpuVendor.Nvidia => "NVIDIA",
            GpuVendor.Amd => "AMD",
            GpuVendor.Intel => "Intel",
            _ => "Unknown",
        };
    }

    private static GpuVendor ReadVendor(ISysfsReader sysfs, string deviceDir)
    {
        string? vendorText = sysfs.ReadAllText(Path.Join(deviceDir, "vendor"))?.Trim();
        if (vendorText is null || !TryParseHex(vendorText, out uint vendorId))
            return GpuVendor.Unknown;
        return vendorId switch
        {
            VendorNvidia => GpuVendor.Nvidia,
            VendorAmd => GpuVendor.Amd,
            VendorIntel => GpuVendor.Intel,
            _ => GpuVendor.Unknown,
        };
    }

    internal static uint? ReadPciId(ISysfsReader sysfs, string deviceDir, string fileName)
    {
        string? value = sysfs.ReadAllText(Path.Join(deviceDir, fileName))?.Trim();
        return value is not null && TryParseHex(value, out uint parsed) ? parsed : null;
    }

    private static long ReadVramMb(ISysfsReader sysfs, string deviceDir, string address, GpuVendor vendor)
    {
        return vendor switch
        {
            GpuVendor.Nvidia => ReadNvidiaVramMb(sysfs, address),
            GpuVendor.Amd => ReadAmdVramMb(sysfs, deviceDir),
            _ => 0,
        };
    }

    private static long ReadNvidiaVramMb(ISysfsReader sysfs, string address)
    {
        string infoPath = $"/proc/driver/nvidia/gpus/{address}/information";
        string? text = sysfs.ReadAllText(infoPath);
        if (text is null) return 0;

        foreach (string line in text.Split('\n'))
        {
            if (!line.StartsWith("Video Memory:", StringComparison.OrdinalIgnoreCase))
                continue;

            string valuePart = line["Video Memory:".Length..].Trim();
            // Format: "8192 MB" or "8192MB"
            string[] parts = valuePart.Split(' ', StringSplitOptions.RemoveEmptyEntries);
            if (parts.Length >= 1 && long.TryParse(parts[0], out long mb))
                return mb;
        }
        return 0;
    }

    private static long ReadAmdVramMb(ISysfsReader sysfs, string deviceDir)
    {
        // Find the DRM card link for this PCI device
        string? symlink = sysfs.EnumerateDirectories(deviceDir)
            .FirstOrDefault(d => Path.GetFileName(d).StartsWith("drm", StringComparison.Ordinal));
        if (symlink is null) return 0;

        string? bytesText = sysfs.ReadAllText(
            Path.Join(deviceDir, "mem_info_vram_total"));
        if (bytesText is null) return 0;

        return long.TryParse(bytesText.Trim(), out long bytes) ? bytes / 1024 / 1024 : 0;
    }

    private static bool TryParseHex(string text, out uint value)
    {
        ReadOnlySpan<char> span = text.AsSpan().TrimStart("0x").TrimStart("0X");
        return uint.TryParse(span, System.Globalization.NumberStyles.HexNumber, null, out value);
    }
}
