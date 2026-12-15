using System.Text.Json.Serialization;

namespace Trackdub.Domain;

/// <summary>
/// Immutable portable record representing a single compute device with its capabilities.
/// <see cref="RuntimeBindingToken"/> is opaque; only the inference runtime may interpret its payload.
/// </summary>
public sealed record DeviceEntry(
    DeviceKind Kind,
    int DeviceIndex,
    string AdapterDescription,
    string VendorName,
    int DedicatedVramMb,
    int SharedMemoryMb,
    IReadOnlyList<ExecutionProviderKind> SupportedProviders,
    uint? HardwareVendorId = null,
    uint? HardwareDeviceId = null,
    string? HardwareBindingKey = null,
    [property: JsonIgnore] string? RuntimeBindingToken = null);
