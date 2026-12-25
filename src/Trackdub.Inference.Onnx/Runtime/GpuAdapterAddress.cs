using System.Globalization;
using Trackdub.Domain;

namespace Trackdub.Inference.Onnx;

/// <summary>How a runtime names the physical adapter it put a session on: DXGI LUID or PCI bus id.</summary>
internal sealed record GpuAdapterAddress(long? AdapterLuid, string? PciBusId)
{
    internal static GpuAdapterAddress? FromOrtDeviceMetadata(IReadOnlyDictionary<string, string> metadata)
    {
        // ORT prints the LUID as the unsigned form of the 64 bits DXGI returns.
        long? luid = metadata.TryGetValue("LUID", out string? text)
            && ulong.TryParse(text, NumberStyles.None, CultureInfo.InvariantCulture, out ulong value)
                ? unchecked((long)value)
                : null;
        string? pciBusId = metadata.GetValueOrDefault("pci_bus_id");
        return luid is null && pciBusId is null ? null : new(luid, pciBusId);
    }

    /// <summary>The one enumerated GPU at this address, or <see langword="null"/> when none or several match.</summary>
    internal DeviceEntry? FindIn(IReadOnlyList<DeviceEntry> devices)
    {
        DeviceEntry[] matches = devices
            .Where(device => device.Kind is DeviceKind.DiscreteGpu or DeviceKind.IntegratedGpu)
            .Where(device => IsSameAdapter(device.AdapterLuid, device.PciAddress))
            .ToArray();
        return matches.Length == 1 ? matches[0] : null;
    }

    internal bool IsSameAdapter(long? adapterLuid, string? pciBusId) =>
        (AdapterLuid is long luid && adapterLuid == luid)
        || (PciBusId is string busId && string.Equals(pciBusId, busId, StringComparison.OrdinalIgnoreCase));
}
