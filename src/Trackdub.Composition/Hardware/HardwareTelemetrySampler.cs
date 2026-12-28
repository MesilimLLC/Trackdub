using System.Globalization;
using System.Runtime.InteropServices;
using Microsoft.Extensions.Hosting;

namespace Trackdub.Composition.Hardware;

public sealed record HardwareTelemetrySample(
    DateTimeOffset SampledAtUtc,
    double? SystemCpuUtilization,
    long? AvailableRamMb);

/// <summary>Shared immutable reading published by the background telemetry sampler.</summary>
public sealed class HardwareTelemetryState
{
    private HardwareTelemetrySample? current;

    public HardwareTelemetrySample? Current => Volatile.Read(ref current);

    internal void Publish(HardwareTelemetrySample sample) => Volatile.Write(ref current, sample);
}

/// <summary>Samples portable CPU and RAM pressure without making routing depend on telemetry availability.</summary>
public sealed class HardwareTelemetrySampler(HardwareTelemetryState state) : IHostedService
{
    private const long BytesPerMegabyte = 1024L * 1024L;
    private readonly object gate = new();
    private CancellationTokenSource? stopSource;
    private Task? samplingTask;
    private (ulong Idle, ulong Total)? previousCpuCounters;

    public HardwareTelemetrySample? Current => state.Current;

    public Task StartAsync(CancellationToken cancellationToken)
    {
        cancellationToken.ThrowIfCancellationRequested();
        lock (gate)
        {
            if (samplingTask is not null)
            {
                return Task.CompletedTask;
            }

            stopSource = new CancellationTokenSource();
            SampleOnce();
            samplingTask = SampleLoopAsync(stopSource.Token);
        }

        return Task.CompletedTask;
    }

    public async Task StopAsync(CancellationToken cancellationToken)
    {
        Task? task;
        lock (gate)
        {
            stopSource?.Cancel();
            task = samplingTask;
        }

        if (task is not null)
        {
            try
            {
                await task.WaitAsync(cancellationToken).ConfigureAwait(false);
            }
            catch (OperationCanceledException) when (stopSource?.IsCancellationRequested == true)
            {
            }
        }

        lock (gate)
        {
            stopSource?.Dispose();
            stopSource = null;
            samplingTask = null;
        }
    }

    private async Task SampleLoopAsync(CancellationToken cancellationToken)
    {
        using var timer = new PeriodicTimer(TimeSpan.FromMilliseconds(500));
        try
        {
            while (await timer.WaitForNextTickAsync(cancellationToken).ConfigureAwait(false))
            {
                SampleOnce();
            }
        }
        catch (OperationCanceledException) when (cancellationToken.IsCancellationRequested)
        {
        }
    }

    private void SampleOnce()
    {
        (ulong Idle, ulong Total)? counters;
        try
        {
            counters = ReadSystemCpuCounters();
        }
        catch (Exception exception) when (exception is DllNotFoundException or EntryPointNotFoundException or BadImageFormatException)
        {
            counters = null;
        }
        double? utilization = null;
        if (counters is { } currentCounters && previousCpuCounters is { } previous
            && currentCounters.Total >= previous.Total && currentCounters.Idle >= previous.Idle)
        {
            ulong totalDelta = currentCounters.Total - previous.Total;
            ulong idleDelta = currentCounters.Idle - previous.Idle;
            if (totalDelta > 0 && idleDelta <= totalDelta)
            {
                utilization = Math.Clamp(1.0 - ((double)idleDelta / totalDelta), 0, 1);
            }
        }

        previousCpuCounters = counters;
        long? availableRamMb = ReadAvailableRamMb();
        state.Publish(new HardwareTelemetrySample(DateTimeOffset.UtcNow, utilization, availableRamMb));
    }

    private static long? ReadAvailableRamMb()
    {
        if (OperatingSystem.IsWindows())
        {
            var memoryStatus = new MemoryStatusEx
            {
                Length = checked((uint)Marshal.SizeOf<MemoryStatusEx>())
            };
            return GlobalMemoryStatusEx(ref memoryStatus)
                ? (long)(memoryStatus.AvailablePhysicalBytes / BytesPerMegabyte)
                : null;
        }

        if (OperatingSystem.IsLinux())
        {
            try
            {
                long? hostAvailableMb = ParseLinuxAvailableRamMb(File.ReadLines("/proc/meminfo"));
                long? containerAvailableMb = ReadLinuxContainerAvailableRamMb();

                if (hostAvailableMb is null)
                {
                    return containerAvailableMb;
                }

                if (containerAvailableMb is null)
                {
                    return hostAvailableMb;
                }

                // In a memory-limited container, /proc/meminfo reports host RAM.
                // Bound by the container's remaining headroom as well.
                return Math.Min(hostAvailableMb.Value, containerAvailableMb.Value);
            }
            catch (Exception exception) when (exception is IOException or UnauthorizedAccessException)
            {
                return null;
            }
        }

        // macOS remains conservative until we have a portable source for current available RAM.
        return null;
    }

    /// <summary>
    /// Returns live available host memory in bytes, or null when unavailable.
    /// Used for admission checks that must not rely on last-GC snapshots.
    /// </summary>
    public static long? ReadAvailableMemoryBytes()
    {
        long? availableMb = ReadAvailableRamMb();
        return availableMb.HasValue ? availableMb.Value * BytesPerMegabyte : null;
    }

    internal static long? ParseLinuxAvailableRamMb(IEnumerable<string> memoryInfoLines)
    {
        ArgumentNullException.ThrowIfNull(memoryInfoLines);
        foreach (string line in memoryInfoLines)
        {
            if (!line.StartsWith("MemAvailable:", StringComparison.Ordinal))
            {
                continue;
            }

            string[] fields = line.Split(' ', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries);
            return fields.Length >= 2
                && long.TryParse(fields[1], NumberStyles.None, CultureInfo.InvariantCulture, out long availableKb)
                && availableKb >= 0
                    ? availableKb / 1024
                    : null;
        }

        return null;
    }

    /// <summary>
    /// Returns the container's remaining memory headroom in megabytes when running
    /// under a cgroup memory limit (v2 or v1), or null when no limit applies.
    /// Reclaimable file cache (inactive_file) is excluded from charged usage since
    /// the kernel can discard clean pages to satisfy new allocations.
    /// </summary>
    private static long? ReadLinuxContainerAvailableRamMb()
    {
        // cgroup v2: memory.max ("max" = unlimited), memory.current, memory.stat
        string? limit = TryReadAllText("/sys/fs/cgroup/memory.max");
        string? usage = TryReadAllText("/sys/fs/cgroup/memory.current");
        if (limit is not null && usage is not null && limit != "max"
            && long.TryParse(limit, NumberStyles.None, CultureInfo.InvariantCulture, out long limitBytes)
            && long.TryParse(usage, NumberStyles.None, CultureInfo.InvariantCulture, out long usageBytes)
            && limitBytes > 0)
        {
            long? inactiveFile = ParseLinuxMemoryStatValue(
                TryReadAllText("/sys/fs/cgroup/memory.stat"), "inactive_file");
            long effectiveUsage = usageBytes - Math.Min(usageBytes, inactiveFile ?? 0);
            return Math.Max(0, limitBytes - effectiveUsage) / BytesPerMegabyte;
        }

        // cgroup v1: memory.limit_in_bytes (huge value = unlimited), memory.usage_in_bytes, memory.stat
        limit = TryReadAllText("/sys/fs/cgroup/memory/memory.limit_in_bytes");
        usage = TryReadAllText("/sys/fs/cgroup/memory/memory.usage_in_bytes");
        if (limit is not null && usage is not null
            && long.TryParse(limit, NumberStyles.None, CultureInfo.InvariantCulture, out limitBytes)
            && long.TryParse(usage, NumberStyles.None, CultureInfo.InvariantCulture, out usageBytes)
            && limitBytes > 0 && limitBytes < long.MaxValue / 2)
        {
            long? inactiveFile = ParseLinuxMemoryStatValue(
                TryReadAllText("/sys/fs/cgroup/memory/memory.stat"), "total_inactive_file");
            long effectiveUsage = usageBytes - Math.Min(usageBytes, inactiveFile ?? 0);
            return Math.Max(0, limitBytes - effectiveUsage) / BytesPerMegabyte;
        }

        return null;
    }

    /// <summary>Parses a single byte-value field from a cgroup memory.stat file.</summary>
    private static long? ParseLinuxMemoryStatValue(string? statContent, string key)
    {
        if (statContent is null)
        {
            return null;
        }

        foreach (string line in statContent.Split('\n', StringSplitOptions.RemoveEmptyEntries))
        {
            string[] fields = line.Split(' ', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries);
            if (fields.Length >= 2 && fields[0] == key
                && long.TryParse(fields[1], NumberStyles.None, CultureInfo.InvariantCulture, out long value)
                && value >= 0)
            {
                return value;
            }
        }

        return null;
    }

    private static string? TryReadAllText(string path)
    {
        try
        {
            return File.Exists(path) ? File.ReadAllText(path).Trim() : null;
        }
        catch (Exception exception) when (exception is IOException or UnauthorizedAccessException)
        {
            return null;
        }
    }

    internal static (ulong Idle, ulong Total)? ParseLinuxCpuCounters(string aggregateLine)
    {
        ArgumentNullException.ThrowIfNull(aggregateLine);
        string[] fields = aggregateLine.Split(' ', StringSplitOptions.RemoveEmptyEntries);
        if (fields.Length < 5)
        {
            return null;
        }

        ulong[] values = fields.Skip(1)
            .Select(value => ulong.TryParse(value, NumberStyles.None, CultureInfo.InvariantCulture, out ulong parsed)
                ? parsed
                : 0)
            .ToArray();
        // guest and guest_nice (fields 9 and 10) are already counted in user and nice.
        ulong total = values.Take(8).Aggregate(0UL, static (sum, value) => sum + value);
        ulong idle = values[3] + (values.Length > 4 ? values[4] : 0);
        return (idle, total);
    }

    private static (ulong Idle, ulong Total)? ReadSystemCpuCounters()
    {
        if (OperatingSystem.IsWindows())
        {
            if (!GetSystemTimes(out FileTime idle, out FileTime kernel, out FileTime user))
            {
                return null;
            }

            ulong idleTime = idle.ToUInt64();
            ulong kernelTime = kernel.ToUInt64();
            ulong userTime = user.ToUInt64();
            return (idleTime, kernelTime + userTime);
        }

        if (OperatingSystem.IsLinux())
        {
            try
            {
                string? aggregate = File.ReadLines("/proc/stat")
                    .FirstOrDefault(line => line.StartsWith("cpu ", StringComparison.Ordinal));
                if (aggregate is null)
                {
                    return null;
                }

                return ParseLinuxCpuCounters(aggregate);
            }
            catch (Exception exception) when (exception is IOException or UnauthorizedAccessException)
            {
                return null;
            }
        }

        return null;
    }

    [DllImport("kernel32.dll", SetLastError = true)]
    [return: MarshalAs(UnmanagedType.Bool)]
    private static extern bool GetSystemTimes(out FileTime idleTime, out FileTime kernelTime, out FileTime userTime);

    [DllImport("kernel32.dll", SetLastError = true, EntryPoint = "GlobalMemoryStatusEx")]
    [return: MarshalAs(UnmanagedType.Bool)]
    private static extern bool GlobalMemoryStatusEx(ref MemoryStatusEx buffer);

    [StructLayout(LayoutKind.Sequential)]
    private struct MemoryStatusEx
    {
        public uint Length;
        public uint MemoryLoad;
        public ulong TotalPhysicalBytes;
        public ulong AvailablePhysicalBytes;
        public ulong TotalPageFileBytes;
        public ulong AvailablePageFileBytes;
        public ulong TotalVirtualBytes;
        public ulong AvailableVirtualBytes;
        public ulong AvailableExtendedVirtualBytes;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct FileTime
    {
        public uint LowDateTime;
        public uint HighDateTime;

        public readonly ulong ToUInt64() => ((ulong)HighDateTime << 32) | LowDateTime;
    }
}
