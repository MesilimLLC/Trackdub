using System.Runtime.InteropServices;

namespace Trackdub.Inference.Runtime.Planning;

/// <summary>
/// Queries macOS physical and unified memory via sysctlbyname, Mach host_statistics64, and Metal.
/// </summary>
public sealed class MacOsUnifiedMemoryProbe : IMacUnifiedMemoryProbe
{
    public static MacOsUnifiedMemoryProbe Shared { get; } = new();

    private static readonly Lazy<MacUnifiedMemorySnapshot?> CachedMacStaticMemory = new(ProbeMacStaticMemory);
    private static readonly Lazy<uint> CachedMachTaskSelf = new(ReadMachTaskSelf);

    public MacUnifiedMemorySnapshot? Query()
    {
        if (CachedMacStaticMemory.Value is not { } info)
            return null;

        long availableMb = QueryMacAvailableMemoryMbCore(info.TotalPhysicalMemoryMb);
        return info with { AvailableMemoryMb = availableMb };
    }

    public long QueryUnifiedMemoryMb() =>
        CachedMacStaticMemory.Value is { } info
            ? (info.IsUnifiedMemory ? info.TotalPhysicalMemoryMb : info.RecommendedWorkingSetMb)
            : 0;

    public long QueryAvailableMemoryMb() =>
        CachedMacStaticMemory.Value is { } info
            ? QueryMacAvailableMemoryMbCore(info.TotalPhysicalMemoryMb)
            : 0;

    private static MacUnifiedMemorySnapshot? ProbeMacStaticMemory()
    {
        if (!OperatingSystem.IsMacOS())
            return null;

        long totalPhysicalMb = QueryMacTotalPhysicalMemoryMb();
        if (totalPhysicalMb <= 0)
            return null;

        bool isAppleSilicon = RuntimeInformation.OSArchitecture == Architecture.Arm64;
        bool isUnified = isAppleSilicon;
        long recommendedWorkingSetMb = 0;

        try
        {
            nint deviceArray = MacNativeMethods.MTLCopyAllDevices();
            if (deviceArray != nint.Zero)
            {
                try
                {
                    nint selCount = MacNativeMethods.sel_registerName("count");
                    nint selObjectAtIndex = MacNativeMethods.sel_registerName("objectAtIndex:");
                    nint selMaxWorkingSet = MacNativeMethods.sel_registerName("recommendedMaxWorkingSetSize");
                    nint selHasUnified = MacNativeMethods.sel_registerName("hasUnifiedMemory");

                    nuint count = MacNativeMethods.CallGetCount(deviceArray, selCount);
                    for (nuint i = 0; i < count; i++)
                    {
                        nint device = MacNativeMethods.CallObjectAtIndex(deviceArray, selObjectAtIndex, i);
                        if (device == nint.Zero)
                            continue;

                        if (isAppleSilicon && MacNativeMethods.CallGetHasUnifiedMemory(device, selHasUnified))
                            isUnified = true;

                        nuint workingSetBytes = MacNativeMethods.CallGetMaxWorkingSetSize(device, selMaxWorkingSet);
                        long workingSetMb = (long)(workingSetBytes / (1024UL * 1024UL));
                        if (workingSetMb > recommendedWorkingSetMb)
                            recommendedWorkingSetMb = workingSetMb;
                    }
                }
                finally
                {
                    nint selRelease = MacNativeMethods.sel_registerName("release");
                    MacNativeMethods.CallVoid(deviceArray, selRelease);
                }
            }
        }
        catch (Exception ex) when (ex is DllNotFoundException or EntryPointNotFoundException or BadImageFormatException or InvalidOperationException or ExternalException)
        {
            // Keep sysctl total and architecture-inferred IsUnifiedMemory when Metal is unavailable.
        }

        return new MacUnifiedMemorySnapshot(
            TotalPhysicalMemoryMb: totalPhysicalMb,
            AvailableMemoryMb: 0,
            RecommendedWorkingSetMb: recommendedWorkingSetMb,
            IsUnifiedMemory: isUnified);
    }

    private static long QueryMacTotalPhysicalMemoryMb()
    {
        try
        {
            ulong bytes = 0;
            nuint len = (nuint)sizeof(ulong);
            if (MacNativeMethods.sysctlbyname("hw.memsize", ref bytes, ref len, nint.Zero, 0) == 0 && bytes > 0)
                return (long)(bytes / (1024UL * 1024UL));
        }
        catch (Exception ex) when (ex is DllNotFoundException or EntryPointNotFoundException or BadImageFormatException or InvalidOperationException or ExternalException)
        {
            // Fall through to GC.GetGCMemoryInfo fallback below.
        }

        try
        {
            long gcBytes = GC.GetGCMemoryInfo().TotalAvailableMemoryBytes;
            return gcBytes > 0 ? gcBytes / (1024L * 1024L) : 0;
        }
        catch (Exception ex) when (ex is InvalidOperationException or NotSupportedException or ExternalException)
        {
            return 0;
        }
    }

    private static long QueryMacAvailableMemoryMbCore(long totalPhysicalMb)
    {
        if (!OperatingSystem.IsMacOS())
            return 0;

        try
        {
            ulong pageSize = 0;
            nuint pageLen = (nuint)sizeof(ulong);
            if (MacNativeMethods.sysctlbyname("hw.pagesize", ref pageSize, ref pageLen, nint.Zero, 0) != 0 || pageSize == 0)
                return 0;

            uint host = MacNativeMethods.mach_host_self();
            if (host == 0)
                return 0;

            try
            {
                // Verified on macOS 27.3 arm64: sizeof(vm_statistics64_data_t)=416,
                // HOST_VM_INFO64=4, HOST_VM_INFO64_COUNT=104 (uint32 ints).
                const int HostVmInfo64 = 4;
                const int HostVmInfo64Count = 104;
                uint[] vmStats = new uint[HostVmInfo64Count];
                uint count = HostVmInfo64Count;
                if (MacNativeMethods.host_statistics64(host, HostVmInfo64, vmStats, ref count) != 0)
                    return 0;

                // Offsets (in uint32 slots): free=0 (includes speculative), inactive=2, purgeable=22.
                ulong reclaimablePages =
                    (ulong)vmStats[0] +
                    vmStats[2] +
                    vmStats[22];
                ulong availableBytes = reclaimablePages * pageSize;
                long availableMb = (long)(availableBytes / (1024UL * 1024UL));
                return totalPhysicalMb > 0 ? Math.Clamp(availableMb, 0, totalPhysicalMb) : Math.Max(0, availableMb);
            }
            finally
            {
                uint taskSelf = CachedMachTaskSelf.Value;
                if (taskSelf != 0)
                    _ = MacNativeMethods.mach_port_deallocate(taskSelf, host);
            }
        }
        catch (Exception ex) when (ex is DllNotFoundException or EntryPointNotFoundException or BadImageFormatException or InvalidOperationException or OverflowException or ExternalException)
        {
            return 0;
        }
    }

    private static uint ReadMachTaskSelf()
    {
        if (!OperatingSystem.IsMacOS())
            return 0;

        if (!NativeLibrary.TryLoad("/usr/lib/libSystem.B.dylib", out nint lib))
            return 0;

        try
        {
            return NativeLibrary.TryGetExport(lib, "mach_task_self_", out nint sym) && sym != nint.Zero
                ? unchecked((uint)Marshal.ReadInt32(sym))
                : 0;
        }
        finally
        {
            NativeLibrary.Free(lib);
        }
    }

    private static class MacNativeMethods
    {
        [DllImport("/usr/lib/libSystem.B.dylib", EntryPoint = "sysctlbyname")]
        public static extern int sysctlbyname(
            [MarshalAs(UnmanagedType.LPUTF8Str)] string name,
            ref ulong oldp,
            ref nuint oldlenp,
            nint newp,
            nuint newlen);

        [DllImport("/usr/lib/libSystem.B.dylib", EntryPoint = "mach_host_self")]
        public static extern uint mach_host_self();

        [DllImport("/usr/lib/libSystem.B.dylib", EntryPoint = "mach_port_deallocate")]
        public static extern int mach_port_deallocate(uint task, uint name);

        [DllImport("/usr/lib/libSystem.B.dylib", EntryPoint = "host_statistics64")]
        public static extern int host_statistics64(
            uint hostPriv,
            int flavor,
            [Out] uint[] hostInfoOut,
            ref uint hostInfoOutCnt);

        [DllImport("/System/Library/Frameworks/Metal.framework/Metal", EntryPoint = "MTLCopyAllDevices")]
        public static extern nint MTLCopyAllDevices();

        [DllImport("/usr/lib/libobjc.A.dylib", EntryPoint = "sel_registerName")]
        public static extern nint sel_registerName([MarshalAs(UnmanagedType.LPUTF8Str)] string name);

        [DllImport("/usr/lib/libobjc.A.dylib", EntryPoint = "objc_msgSend")]
        public static extern nuint CallGetCount(nint self, nint sel);

        [DllImport("/usr/lib/libobjc.A.dylib", EntryPoint = "objc_msgSend")]
        public static extern nint CallObjectAtIndex(nint self, nint sel, nuint index);

        [DllImport("/usr/lib/libobjc.A.dylib", EntryPoint = "objc_msgSend")]
        public static extern nuint CallGetMaxWorkingSetSize(nint self, nint sel);

        [DllImport("/usr/lib/libobjc.A.dylib", EntryPoint = "objc_msgSend")]
        [return: MarshalAs(UnmanagedType.U1)]
        public static extern bool CallGetHasUnifiedMemory(nint self, nint sel);

        [DllImport("/usr/lib/libobjc.A.dylib", EntryPoint = "objc_msgSend")]
        public static extern void CallVoid(nint self, nint sel);
    }
}
