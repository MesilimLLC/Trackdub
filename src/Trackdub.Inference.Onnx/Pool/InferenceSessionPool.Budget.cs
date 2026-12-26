namespace Trackdub.Inference.Onnx.Pool;

/// <summary>
/// Admission budget policy: default accelerator/host budgets, hardware scaling,
/// and VRAM detection. Hardware-dependent, resolved once per process.
/// </summary>
internal sealed partial class InferenceSessionPool
{
    internal static bool IsUnifiedMemoryHost { get; } = DetectUnifiedMemoryHost();

    private static bool DetectUnifiedMemoryHost()
    {
        if (!OperatingSystem.IsMacOS())
            return false;

        try
        {
            return AcceleratorVramProbe.QueryMacUnifiedMemoryInfo() is { IsUnifiedMemory: true, TotalPhysicalMemoryMb: > 0 };
        }
        catch (Exception ex) when (ex is InvalidOperationException or PlatformNotSupportedException or System.Runtime.InteropServices.ExternalException or System.ComponentModel.Win32Exception)
        {
            return false;
        }
    }

    /// <summary>
    /// Default accelerator (VRAM) admission budget per device when <c>enableMemoryAdmission</c> is on.
    /// Scaled with detected accelerator memory (dedicated VRAM for discrete GPUs, or dedicated + shared system memory for integrated/UMA on Windows; three-quarters of the largest adapter up to 16GB,
    /// 85% above that for large-memory cards above 16 GiB — a band that includes
    /// consumer cards such as the RTX 4090 (24GB) and RTX 5090 (32GB) as well as
    /// L4/L40S — floor 4GB, cap 64GB) so large bundles such as MADLAD-400 (~6.4GB quantized reservation at 2x, ~8.1GB
    /// for the external-data fp16 export on TensorRT RTX) fit on 12GB GPUs out-of-the-box,
    /// while small GPUs keep the conservative 4GB guard.
    /// Deliberately a larger fraction than the host-RAM default (quarter): VRAM is the
    /// working set's home, and reservations already include weights plus slack (2x on
    /// unmeasured providers, a measured 1.25x on TensorRT RTX and DirectML, 1.5x on CUDA — see
    /// <see cref="SessionPoolKey.ResidentPercentOfWeights"/>), while process-GPU observation
    /// charges any real usage beyond them.
    /// An explicit <c>TRACKDUB_SESSION_VRAM_BUDGET_MB</c> always wins over this default.
    /// Unknown/unavailable VRAM (non-Windows, no GPU, detection failure) falls back to
    /// the 4GB floor — never lower than the historical default.
    /// </summary>
    public static long DefaultMemoryBudgetMb { get; } = ResolveDefaultMemoryBudgetMb();

    /// <summary>Floor for the scaled accelerator budget: the historical conservative guard.</summary>
    public const long AcceleratorBudgetFloorMb = 4096;

    /// <summary>Cap for the scaled accelerator budget. Only binds on very large-memory
    /// cards; the binding constraint there is the 85% fraction.</summary>
    public const long AcceleratorBudgetCapMb = 65536;

    internal static long ScaleAcceleratorBudgetMb(long maxVramMb)
    {
        // Large-memory cards above 16 GiB (consumer RTX 4090/5090 as well as
        // L4/L40S/A100) have the headroom to keep 85% of VRAM for admission
        // instead of 75%: the old 16GB hard cap stranded two-thirds of an L40S.
        // Cards at or below 16 GiB keep the more conservative 75%.
        long scaled = maxVramMb > 16384 ? maxVramMb * 85 / 100 : maxVramMb * 3 / 4;
        return Math.Clamp(scaled, AcceleratorBudgetFloorMb, AcceleratorBudgetCapMb);
    }

    /// <summary>Floor for the scaled unified-memory budget on small UMA Macs (e.g., 8 GB).</summary>
    public const long UnifiedMemoryBudgetFloorMb = 2048;

    /// <summary>Minimum live OS/UI headroom preserved when tightening UMA admission under pressure.</summary>
    public const long UnifiedMemoryLiveOsReserveMb = 2048;

    /// <summary>
    /// Computes the static admission budget for a unified-memory host (Apple Silicon),
    /// reserving OS/UI headroom out of the shared physical pool. Missing telemetry
    /// (<paramref name="totalPhysicalMb"/> &lt;= 0) falls back to <see cref="HostMemoryBudgetFloorMb"/>.
    /// </summary>
    internal static long ScaleUnifiedMemoryBudgetMb(long totalPhysicalMb)
    {
        if (totalPhysicalMb <= 0)
            return HostMemoryBudgetFloorMb;

        long osHeadroomMb = totalPhysicalMb <= 16384
            ? Math.Max(5120L, totalPhysicalMb * 40 / 100)
            : totalPhysicalMb <= 24576
                ? Math.Max(6144L, totalPhysicalMb * 35 / 100)
                : Math.Max(8192L, totalPhysicalMb * 30 / 100);

        long usableMb = totalPhysicalMb - osHeadroomMb;
        return Math.Clamp(usableMb, UnifiedMemoryBudgetFloorMb, AcceleratorBudgetCapMb);
    }

    /// <summary>
    /// Tightens the unified-memory budget against live available OS memory while preserving
    /// <see cref="UnifiedMemoryLiveOsReserveMb"/> for macOS/UI. Adding back
    /// <paramref name="currentPoolResidentMb"/> avoids double-subtracting sessions already
    /// accounted for in the pool. Explicit user overrides and missing telemetry leave
    /// <paramref name="staticBudgetMb"/> unchanged.
    /// </summary>
    internal static long EffectiveUnifiedBudgetMb(
        long staticBudgetMb,
        long? availableMemoryMb,
        long currentPoolResidentMb,
        bool hasExplicitOverride)
    {
        if (hasExplicitOverride || availableMemoryMb is null or <= 0)
            return staticBudgetMb;

        long dynamicCapMb = Math.Max(0L, availableMemoryMb.Value - UnifiedMemoryLiveOsReserveMb) + Math.Max(0L, currentPoolResidentMb);
        return Math.Min(staticBudgetMb, dynamicCapMb);
    }

    internal static long DetectMaxAcceleratorVramMb()
    {
        if (OperatingSystem.IsWindows())
        {
            try
            {
                return AcceleratorVramProbe.QueryMaxDedicatedVramMb();
            }
            catch (Exception)
            {
                return 0;
            }
        }

        if (OperatingSystem.IsLinux())
        {
            try
            {
                return AcceleratorVramProbe.QueryLinuxMaxDedicatedVramMb();
            }
            catch (Exception)
            {
                return 0;
            }
        }

        if (OperatingSystem.IsMacOS())
        {
            try
            {
                return AcceleratorVramProbe.QueryMacUnifiedMemoryMb();
            }
            catch (Exception ex) when (ex is InvalidOperationException or PlatformNotSupportedException or System.Runtime.InteropServices.ExternalException or System.ComponentModel.Win32Exception)
            {
                return 0;
            }
        }

        return 0;
    }

    private static long ResolveDefaultMemoryBudgetMb()
    {
        try
        {
            return ScaleAcceleratorBudgetMb(DetectMaxAcceleratorVramMb());
        }
        catch (Exception)
        {
            return AcceleratorBudgetFloorMb;
        }
    }

    /// <summary>
    /// Default host RAM admission budget shared by CPU/DNNL and OpenVINO CPU-proxy sessions.
    /// Scaled with physical RAM (quarter of total, floor 4GB, cap 16GB) so large CPU
    /// bundles such as MADLAD-400 (~6.4GB reservation) are admissible out-of-the-box on
    /// ample machines, while small machines keep the conservative 4GB guard.
    /// An explicit <c>TRACKDUB_SESSION_RAM_BUDGET_MB</c> always wins over this default.
    /// </summary>
    public static long DefaultHostMemoryBudgetMb { get; } = ResolveDefaultHostMemoryBudgetMb();

    /// <summary>Floor for the scaled host RAM budget: the historical conservative guard.</summary>
    public const long HostMemoryBudgetFloorMb = 4096;

    /// <summary>Cap for the scaled host RAM budget.</summary>
    public const long HostMemoryBudgetCapMb = 16384;

    internal static long ScaleHostMemoryBudgetMb(long totalRamMb) =>
        Math.Clamp(totalRamMb / 4, HostMemoryBudgetFloorMb, HostMemoryBudgetCapMb);

    private static long ResolveDefaultHostMemoryBudgetMb()
    {
        try
        {
            if (IsUnifiedMemoryHost && AcceleratorVramProbe.QueryMacUnifiedMemoryInfo() is { TotalPhysicalMemoryMb: > 0 } mac)
                return ScaleUnifiedMemoryBudgetMb(mac.TotalPhysicalMemoryMb);

            long totalRamMb = (long)(GC.GetGCMemoryInfo().TotalAvailableMemoryBytes / (1024 * 1024));
            return ScaleHostMemoryBudgetMb(totalRamMb);
        }
        catch (Exception)
        {
            return HostMemoryBudgetFloorMb;
        }
    }
}
