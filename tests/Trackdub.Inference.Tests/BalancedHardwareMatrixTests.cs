using Trackdub.Contracts.Hardware;
using Trackdub.Contracts.Diagnostics;
using Trackdub.Domain;
using Trackdub.Inference.Runtime.Planning;

namespace Trackdub.Inference.Tests;

public sealed class BalancedHardwareMatrixTests
{
    private readonly BalancedHardwareMatrix matrix = new();

    [Fact]
    public void Rank_WhenSnapshotIsStale_PreservesLegacyOrder()
    {
        DateTimeOffset now = DateTimeOffset.UtcNow;
        IReadOnlyList<ScoredDevice> legacy = [
            Scored(1, 0.80),
            Scored(0, 0.75)];
        HardwareSnapshot snapshot = Snapshot(now.AddMilliseconds(-501), [
            Memory(0, usedMb: 0),
            Memory(1, usedMb: 10_000)]);

        IReadOnlyList<ScoredDevice> result = matrix.Rank(RuntimeStage.Separation, legacy, snapshot, now);

        Assert.Equal(new[] { 1, 0 }, result.Select(item => item.Device.DeviceIndex));
    }

    [Fact]
    public void Rank_WithinTieBand_PrefersDeviceWithMoreUsableMemoryDeterministically()
    {
        DateTimeOffset now = DateTimeOffset.UtcNow;
        IReadOnlyList<ScoredDevice> legacy = [
            Scored(0, 0.80, "bound-a"),
            Scored(1, 0.78, "bound-b")];
        HardwareSnapshot snapshot = Snapshot(now, [
            Memory(9, usedMb: 10_000, bindingKey: "bound-a"),
            Memory(8, usedMb: 2_000, bindingKey: "bound-b")]);

        IReadOnlyList<ScoredDevice> first = matrix.Rank(RuntimeStage.Separation, legacy, snapshot, now);
        IReadOnlyList<ScoredDevice> second = matrix.Rank(RuntimeStage.Separation, legacy, snapshot, now);

        Assert.Equal(new[] { 1, 0 }, first.Select(item => item.Device.DeviceIndex));
        Assert.Equal(first.Select(item => item.Device.DeviceIndex), second.Select(item => item.Device.DeviceIndex));
    }

    [Fact]
    public void Rank_AddsPendingReservationsOnTopOfObservedUsage()
    {
        DateTimeOffset now = DateTimeOffset.UtcNow;
        HardwareSnapshot snapshot = Snapshot(now, [
            Memory(0, usedMb: 1_000) with { PendingMb = 2_000, ObservedProcessMb = 9_000 }]);

        Assert.Empty(matrix.Rank(RuntimeStage.Separation, [Scored(0, 0.80)], snapshot, now));
    }

    [Fact]
    public void Snapshot_DoesNotPermitSpeculativeOverlapWithoutFreshCpuAndRamTelemetry()
    {
        DateTimeOffset now = DateTimeOffset.UtcNow;
        HardwareSnapshot snapshot = Snapshot(now, []);

        Assert.False(snapshot.CanSpeculativelyOverlap(now));
        Assert.True((snapshot with
        {
            SystemCpuUtilization = 0.35,
            TelemetrySampledAtUtc = now,
            AvailableRamMb = 12_000
        }).CanSpeculativelyOverlap(now));
        Assert.False((snapshot with
        {
            SystemCpuUtilization = 0.35,
            TelemetrySampledAtUtc = now.AddMilliseconds(-1501)
        }).CanSpeculativelyOverlap(now));
    }

    private static ScoredDevice Scored(int index, double score, string? bindingKey = null) => new(
        new DeviceEntry(
            DeviceKind.DiscreteGpu,
            index,
            $"GPU {index}",
            "Test",
            DedicatedVramMb: 12_000,
            SharedMemoryMb: 0,
            SupportedProviders: [ExecutionProviderKind.Cuda],
            HardwareBindingKey: bindingKey),
        new HardwareScore(score, score, 1, 0));

    private static DeviceMemorySnapshot Memory(int index, long usedMb, string? bindingKey = null) => new(
        index,
        ExecutionProviderKind.Cuda,
        BudgetMb: 12_000,
        ResidentMb: usedMb,
        PendingMb: 0,
        ExternalMb: 0,
        ObservedProcessMb: usedMb)
    {
        Kind = DeviceKind.DiscreteGpu,
        HardwareBindingKey = bindingKey
    };

    private static HardwareSnapshot Snapshot(
        DateTimeOffset capturedAt,
        IReadOnlyList<DeviceMemorySnapshot> memory) => new(
            capturedAt,
            "generation",
            "windows",
            "x64",
            [],
            CpuExecutionCapacity: 8,
            ActiveCpuExecutions: 0,
            TotalRamMb: 32_768,
            AvailableRamMb: 24_000,
            HostRamBudgetMb: 8_192,
            HostRamResidentMb: 0,
            HostRamPendingMb: 0,
            HostRamExternalMb: 0,
            DeviceMemory: memory,
            TuningPreferences: new InferenceTuningValues(),
            SystemCpuUtilization: null,
            TelemetrySampledAtUtc: null);
}
