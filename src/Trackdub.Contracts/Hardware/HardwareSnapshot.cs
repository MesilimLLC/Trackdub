using Trackdub.Contracts.Diagnostics;
using Trackdub.Domain;

namespace Trackdub.Contracts.Hardware;

/// <summary>
/// Immutable point-in-time view used by hardware planning and scheduling. Device binding keys
/// are installation-scoped opaque values; consumers must not interpret them as OS identifiers.
/// </summary>
public sealed record HardwareSnapshot(
    DateTimeOffset CapturedAtUtc,
    string InventoryGeneration,
    string OperatingSystem,
    string Architecture,
    IReadOnlyList<DeviceEntry> Devices,
    int CpuExecutionCapacity,
    int ActiveCpuExecutions,
    long TotalRamMb,
    long? AvailableRamMb,
    long HostRamBudgetMb,
    long HostRamResidentMb,
    long HostRamPendingMb,
    long HostRamExternalMb,
    IReadOnlyList<DeviceMemorySnapshot> DeviceMemory,
    InferenceTuningValues TuningPreferences,
    double? SystemCpuUtilization,
    DateTimeOffset? TelemetrySampledAtUtc)
{
    /// <summary>Current telemetry is suitable for admission calculations only for 1.5 seconds.</summary>
    public bool HasFreshTelemetry(DateTimeOffset nowUtc) =>
        TelemetrySampledAtUtc is DateTimeOffset sampledAt
        && nowUtc >= sampledAt
        && nowUtc - sampledAt <= TimeSpan.FromMilliseconds(1500);

    /// <summary>
    /// External-load telemetry needed before speculatively overlapping work is known. Platforms
    /// without a CPU source, or snapshots with stale/missing RAM data, stay conservative.
    /// </summary>
    public bool CanSpeculativelyOverlap(DateTimeOffset nowUtc) =>
        HasFreshTelemetry(nowUtc)
        && SystemCpuUtilization is not null
        && AvailableRamMb is not null;

    /// <summary>Snapshot state is recaptured before admission when older than 500 ms.</summary>
    public bool RequiresRefresh(DateTimeOffset nowUtc) =>
        nowUtc < CapturedAtUtc || nowUtc - CapturedAtUtc > TimeSpan.FromMilliseconds(500);
}

/// <summary>Pool-owned and process-observed memory for one accelerator admission bucket.</summary>
public sealed record DeviceMemorySnapshot(
    int DeviceIndex,
    ExecutionProviderKind? Provider,
    long BudgetMb,
    long ResidentMb,
    long PendingMb,
    long ExternalMb,
    long ObservedProcessMb)
{
    public DeviceKind? Kind { get; init; }

    /// <summary>Installation-keyed physical identity, when the inventory can bind this device.</summary>
    public string? HardwareBindingKey { get; init; }
}

/// <summary>Portable read-only view of runtime-owned admission state.</summary>
public sealed record HardwareRuntimeResourceSnapshot(
    int CpuExecutionCapacity,
    int ActiveCpuExecutions,
    long HostRamBudgetMb,
    long HostRamResidentMb,
    long HostRamPendingMb,
    long HostRamExternalMb,
    IReadOnlyList<DeviceMemorySnapshot> DeviceMemory);

/// <summary>Provides a non-mutating snapshot of runtime-owned admission state.</summary>
public interface IHardwareRuntimeResourceSnapshotProvider
{
    HardwareRuntimeResourceSnapshot Capture(IReadOnlyList<DeviceEntry> devices);
}

/// <summary>Builds an immutable hardware and runtime-resource snapshot for a host.</summary>
public interface IHardwareSnapshotProvider
{
    Task<HardwareSnapshot> CaptureAsync(CancellationToken cancellationToken = default);
}
