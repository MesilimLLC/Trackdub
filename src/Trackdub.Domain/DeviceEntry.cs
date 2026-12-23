namespace Trackdub.Domain;

/// <summary>
/// Immutable record representing a single compute device with its capabilities.
/// </summary>
/// <param name="AdapterLuid">Windows adapter identifier, stable until restart. Null elsewhere.</param>
/// <param name="PciAddress">Linux PCI address such as <c>0000:01:00.0</c>. Null elsewhere.</param>
public sealed record DeviceEntry(
    DeviceKind Kind,
    int DeviceIndex,
    string AdapterDescription,
    string VendorName,
    int DedicatedVramMb,
    int SharedMemoryMb,
    IReadOnlyList<ExecutionProviderKind> SupportedProviders,
    long? AdapterLuid = null,
    string? PciAddress = null);
