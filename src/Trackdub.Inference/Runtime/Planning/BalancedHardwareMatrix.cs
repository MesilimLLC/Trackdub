using Trackdub.Contracts.Hardware;
using Trackdub.Domain;

namespace Trackdub.Inference.Runtime.Planning;

/// <summary>
/// Produces a deterministic, resource-aware shadow ranking from the legacy cold-start scores.
/// It is diagnostic only until route-level benchmark evidence is available and qualified.
/// </summary>
public sealed class BalancedHardwareMatrix
{
    private const double TieBand = 0.10;

    public IReadOnlyList<ScoredDevice> Rank(
        RuntimeStage stage,
        IReadOnlyList<ScoredDevice> legacyRanking,
        HardwareSnapshot snapshot,
        DateTimeOffset nowUtc)
    {
        ArgumentNullException.ThrowIfNull(legacyRanking);
        ArgumentNullException.ThrowIfNull(snapshot);

        if (snapshot.RequiresRefresh(nowUtc))
        {
            return legacyRanking;
        }

        int requiredMemoryMb = StageWorkloadProfileCatalog.All[stage].PeakMemoryMb;
        var candidates = new List<Candidate>(legacyRanking.Count);
        foreach (ScoredDevice scored in legacyRanking)
        {
            ResourcePressure pressure = MeasurePressure(scored.Device, requiredMemoryMb, snapshot, nowUtc);
            if (pressure.AvailableAfterReserveMb < requiredMemoryMb)
            {
                continue;
            }

            // The existing normalized matrix score remains the cold-start completion proxy.
            // Resource pressure only breaks near-ties until local route evidence can replace it.
            double pressurePenalty = (pressure.MemoryPressure * 0.10)
                + (scored.Device.Kind == DeviceKind.Cpu ? pressure.CpuSaturation * 0.05 : 0);
            double adjustedScore = Math.Max(0, scored.Score.TotalScore - pressurePenalty);
            candidates.Add(new Candidate(scored with
            {
                Score = scored.Score with { TotalScore = adjustedScore }
            }, pressure));
        }

        if (candidates.Count == 0)
        {
            return [];
        }

        double bestScore = candidates.Max(candidate => candidate.Device.Score.TotalScore);
        double tieFloor = bestScore * (1 - TieBand);
        Candidate[] outsideTieBand = candidates
            .Where(candidate => candidate.Device.Score.TotalScore < tieFloor)
            .OrderByDescending(candidate => candidate.Device.Score.TotalScore)
            .ThenBy(candidate => candidate.Device.Device.DeviceIndex)
            .ToArray();
        Candidate[] tieCandidates = candidates
            .Where(candidate => candidate.Device.Score.TotalScore >= tieFloor)
            .OrderBy(candidate => candidate.Pressure.MemoryPressure)
            .ThenBy(candidate => candidate.Pressure.CpuSaturation)
            .ThenByDescending(candidate => candidate.Device.Score.TotalScore)
            .ThenBy(candidate => candidate.Device.Device.DeviceIndex)
            .ToArray();

        return tieCandidates.Concat(outsideTieBand).Select(candidate => candidate.Device).ToArray();
    }

    private static ResourcePressure MeasurePressure(
        DeviceEntry device,
        int requiredMemoryMb,
        HardwareSnapshot snapshot,
        DateTimeOffset nowUtc)
    {
        double cpuSaturation = snapshot.CpuExecutionCapacity > 0
            ? Math.Clamp((double)snapshot.ActiveCpuExecutions / snapshot.CpuExecutionCapacity, 0, 1)
            : 1;
        if (snapshot.HasFreshTelemetry(nowUtc) && snapshot.SystemCpuUtilization is double systemCpu)
        {
            cpuSaturation = Math.Max(cpuSaturation, Math.Clamp(systemCpu, 0, 1));
        }

        long budgetMb;
        long committedMb;
        long reserveMb;
        if (device.Kind == DeviceKind.Cpu)
        {
            budgetMb = snapshot.HostRamBudgetMb;
            committedMb = snapshot.HostRamResidentMb + snapshot.HostRamPendingMb + snapshot.HostRamExternalMb;
            reserveMb = Math.Clamp((long)Math.Ceiling(snapshot.TotalRamMb * 0.10), 1024, 4096);
        }
        else if (device.Kind == DeviceKind.IntegratedGpu)
        {
            DeviceMemorySnapshot? memory = snapshot.DeviceMemory.FirstOrDefault(
                item => IsMemoryForDevice(item, device));
            budgetMb = snapshot.TotalRamMb;
            // Pending creates have not allocated yet, so they add to what the process is observed to hold.
            long allocatedMb = snapshot.HostRamResidentMb + snapshot.HostRamExternalMb
                + (memory?.ResidentMb ?? 0) + (memory?.ExternalMb ?? 0);
            long pendingMb = snapshot.HostRamPendingMb + (memory?.PendingMb ?? 0);
            committedMb = Math.Max(allocatedMb, memory?.ObservedProcessMb ?? 0) + pendingMb;
            reserveMb = Math.Clamp((long)Math.Ceiling(snapshot.TotalRamMb * 0.10), 1024, 4096);
        }
        else if (device.DedicatedVramMb <= 0)
        {
            budgetMb = snapshot.HostRamBudgetMb;
            committedMb = snapshot.HostRamResidentMb + snapshot.HostRamPendingMb + snapshot.HostRamExternalMb;
            reserveMb = Math.Clamp((long)Math.Ceiling(snapshot.TotalRamMb * 0.10), 1024, 4096);
        }
        else
        {
            DeviceMemorySnapshot? memory = snapshot.DeviceMemory.FirstOrDefault(
                item => IsMemoryForDevice(item, device));
            budgetMb = memory?.BudgetMb is > 0 ? memory.BudgetMb : device.DedicatedVramMb;
            long allocatedMb = memory is null ? 0 : memory.ResidentMb + memory.ExternalMb;
            committedMb = Math.Max(allocatedMb, memory?.ObservedProcessMb ?? 0) + (memory?.PendingMb ?? 0);
            reserveMb = Math.Clamp((long)Math.Ceiling(device.DedicatedVramMb * 0.10), 256, 2048);
        }

        long availableAfterReserveMb = Math.Max(0, budgetMb - committedMb - reserveMb);
        if (device.Kind is DeviceKind.Cpu or DeviceKind.IntegratedGpu)
        {
            long systemAvailableMb = snapshot.HasFreshTelemetry(nowUtc) && snapshot.AvailableRamMb is long availableRamMb
                ? availableRamMb
                : snapshot.TotalRamMb;
            long systemHeadroomMb = Math.Max(0, systemAvailableMb - reserveMb);
            availableAfterReserveMb = Math.Min(availableAfterReserveMb, systemHeadroomMb);
        }

        double memoryPressure = budgetMb <= 0
            ? 1
            : Math.Clamp((double)(budgetMb - availableAfterReserveMb) / budgetMb, 0, 1);
        return new ResourcePressure(availableAfterReserveMb, memoryPressure, cpuSaturation);
    }

    private static bool IsMemoryForDevice(DeviceMemorySnapshot memory, DeviceEntry device) =>
        device.HardwareBindingKey is string bindingKey
            ? string.Equals(memory.HardwareBindingKey, bindingKey, StringComparison.Ordinal)
            : memory.HardwareBindingKey is null
                && memory.DeviceIndex == device.DeviceIndex
                && (memory.Kind is null || memory.Kind == device.Kind);

    private sealed record Candidate(ScoredDevice Device, ResourcePressure Pressure);

    private sealed record ResourcePressure(
        long AvailableAfterReserveMb,
        double MemoryPressure,
        double CpuSaturation);
}
