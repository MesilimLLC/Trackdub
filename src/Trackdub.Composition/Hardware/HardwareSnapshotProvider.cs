using System.Security.Cryptography;
using System.Text;
using Trackdub.Contracts.Diagnostics;
using Trackdub.Contracts.Hardware;
using Trackdub.Inference.Runtime.Planning;

namespace Trackdub.Composition.Hardware;

/// <summary>Combines host inventory, platform profile, and inference-owned admission state.</summary>
public sealed class HardwareSnapshotProvider(
    IHardwareProfileProvider profileProvider,
    IDeviceEnumerator deviceEnumerator,
    IHardwareRuntimeResourceSnapshotProvider resourceSnapshotProvider,
    HardwareTelemetryState telemetryState) : IHardwareSnapshotProvider
{
    private readonly SemaphoreSlim inventoryLock = new(1, 1);
    private Inventory? cachedInventory;

    public async Task<HardwareSnapshot> CaptureAsync(CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(profileProvider);
        ArgumentNullException.ThrowIfNull(deviceEnumerator);
        ArgumentNullException.ThrowIfNull(resourceSnapshotProvider);
        ArgumentNullException.ThrowIfNull(telemetryState);

        Inventory inventory = await GetInventoryAsync(cancellationToken).ConfigureAwait(false);
        HardwareRuntimeResourceSnapshot resources = resourceSnapshotProvider.Capture(inventory.Devices);
        DateTimeOffset capturedAtUtc = DateTimeOffset.UtcNow;
        HardwareTelemetrySample? telemetry = telemetryState.Current;

        return new HardwareSnapshot(
            capturedAtUtc,
            CreateInventoryGeneration(inventory.Profile, inventory.Devices),
            inventory.Profile.OperatingSystem,
            inventory.Profile.Architecture,
            inventory.Devices,
            resources.CpuExecutionCapacity,
            resources.ActiveCpuExecutions,
            inventory.Profile.TotalRamMb,
            telemetry?.AvailableRamMb,
            resources.HostRamBudgetMb,
            resources.HostRamResidentMb,
            resources.HostRamPendingMb,
            resources.HostRamExternalMb,
            resources.DeviceMemory,
            InferenceTuning.Current,
            SystemCpuUtilization: telemetry?.SystemCpuUtilization,
            TelemetrySampledAtUtc: telemetry?.SampledAtUtc);
    }

    private async Task<Inventory> GetInventoryAsync(CancellationToken cancellationToken)
    {
        DateTimeOffset now = DateTimeOffset.UtcNow;
        Inventory? current = Volatile.Read(ref cachedInventory);
        if (current is not null && now - current.CapturedAtUtc <= TimeSpan.FromMilliseconds(500))
        {
            return current;
        }

        await inventoryLock.WaitAsync(cancellationToken).ConfigureAwait(false);
        try
        {
            now = DateTimeOffset.UtcNow;
            current = cachedInventory;
            if (current is not null && now - current.CapturedAtUtc <= TimeSpan.FromMilliseconds(500))
            {
                return current;
            }

            HardwareProfile profile = await profileProvider.GetCurrentAsync(cancellationToken).ConfigureAwait(false);
            IReadOnlyList<Trackdub.Domain.DeviceEntry> devices =
                await deviceEnumerator.GetDevicesAsync(cancellationToken).ConfigureAwait(false);
            var refreshed = new Inventory(DateTimeOffset.UtcNow, profile, devices);
            Volatile.Write(ref cachedInventory, refreshed);
            return refreshed;
        }
        finally
        {
            inventoryLock.Release();
        }
    }

    private static string CreateInventoryGeneration(
        HardwareProfile profile,
        IReadOnlyList<Trackdub.Domain.DeviceEntry> devices)
    {
        var canonical = new StringBuilder()
            .Append(profile.OperatingSystem).Append('|')
            .Append(profile.Architecture).Append('|')
            .Append(profile.TotalRamMb).Append('|');
        foreach (Trackdub.Domain.DeviceEntry device in devices.OrderBy(device => device.DeviceIndex))
        {
            canonical.Append(device.DeviceIndex).Append(':')
                .Append((int)device.Kind).Append(':')
                .Append(device.HardwareBindingKey ?? "unbound").Append(':')
                .Append(device.DedicatedVramMb).Append(':');
            foreach (Trackdub.Domain.ExecutionProviderKind provider in device.SupportedProviders.Order())
            {
                canonical.Append((int)provider).Append(',');
            }

            canonical.Append(';');
        }

        return Convert.ToHexString(SHA256.HashData(Encoding.UTF8.GetBytes(canonical.ToString())));
    }

    private sealed record Inventory(
        DateTimeOffset CapturedAtUtc,
        HardwareProfile Profile,
        IReadOnlyList<Trackdub.Domain.DeviceEntry> Devices);
}
