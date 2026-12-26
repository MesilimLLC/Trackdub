using System.Runtime.InteropServices;
using System.Text;

namespace Trackdub.Inference.Onnx.Pool;

/// <summary>
/// DI-free GPU VRAM probes for static pool defaults. Self-contained (raw DXGI
/// P/Invoke on Windows, plain /sys + /proc file reads on Linux) so the portable
/// TFM, which excludes the full device enumerators, can still scale the
/// accelerator admission budget. Every probe returns 0 on unknown/failure and
/// the caller treats 0 as unknown (floor budget).
/// </summary>
internal static class AcceleratorVramProbe
{
    /// <summary>
    /// Largest accelerator memory (MB) across hardware DXGI adapters used to size the
    /// admission budget. Discrete GPUs report dedicated VRAM only; integrated/UMA GPUs
    /// with a small pre-allocated aperture report dedicated + system + shared memory so a
    /// shared-memory Arc/APU is not treated as a 128 MB / 4 GB-floor device. Windows only.
    /// </summary>
    internal static long QueryMaxDedicatedVramMb()
    {
        if (!OperatingSystem.IsWindows())
            return 0;

        try
        {
            int hr = NativeMethods.CreateDXGIFactory1(ref NativeMethods.IID_IDXGIFactory1, out nint factoryPtr);
            if (hr < 0 || factoryPtr == 0)
                return 0;

            try
            {
                ulong maxDiscreteBytes = 0;
                ulong maxUmaBytes = 0;
                for (uint adapterIndex = 0; ; adapterIndex++)
                {
                    hr = NativeMethods.IDXGIFactory1_EnumAdapters1(factoryPtr, adapterIndex, out nint adapterPtr);
                    if (hr < 0)
                        break;

                    try
                    {
                        var desc = new DxgiAdapterDesc1();
                        hr = NativeMethods.IDXGIAdapter1_GetDesc1(adapterPtr, ref desc);
                        if (hr < 0)
                            continue;

                        if ((desc.Flags & NativeMethods.DXGI_ADAPTER_FLAG_SOFTWARE) != 0)
                            continue;

                        ulong dedicatedVideo = desc.DedicatedVideoMemory;
                        ulong adapterBudgetBytes = SelectAdapterBudgetBytes(
                            dedicatedVideo,
                            desc.DedicatedSystemMemory,
                            desc.SharedSystemMemory);

                        // Keep UMA shared capacity separate from real VRAM. On a hybrid
                        // iGPU + discrete system the iGPU's half-RAM shared pool is not
                        // memory a dGPU EP can allocate, yet the pool applies one default
                        // budget to every accelerator bucket, so it must not set the dGPU
                        // ceiling. UMA shared capacity is tracked separately and only used
                        // when no discrete adapter is present.
                        if (dedicatedVideo >= IntegratedDedicatedVramThresholdBytes)
                        {
                            if (adapterBudgetBytes > maxDiscreteBytes)
                                maxDiscreteBytes = adapterBudgetBytes;
                        }
                        else if (adapterBudgetBytes > maxUmaBytes)
                        {
                            maxUmaBytes = adapterBudgetBytes;
                        }
                    }
                    catch
                    {
                        continue;
                    }
                    finally
                    {
                        Marshal.Release(adapterPtr);
                    }
                }

                return (long)(SelectHybridSafeBudgetBytes(maxDiscreteBytes, maxUmaBytes) / (1024 * 1024));
            }
            finally
            {
                Marshal.Release(factoryPtr);
            }
        }
        catch
        {
            return 0;
        }
    }

    /// <summary>Dedicated VRAM at/above this is discrete/real VRAM; below it, an adapter is an integrated/UMA aperture.</summary>
    internal const ulong IntegratedDedicatedVramThresholdBytes = 1024UL * 1024 * 1024; // 1 GiB

    /// <summary>
    /// DXGI reports three disjoint memory categories per adapter. Discrete GPUs carry
    /// multi-GB dedicated VRAM; their WDDM shared system memory is the half-RAM fallback
    /// and must not inflate the VRAM admission budget. Integrated/UMA GPUs (Intel Arc/Iris
    /// and AMD APUs) expose only a small pre-allocated dedicated aperture (e.g. 128 MB) and
    /// run on system memory, so dedicated + dedicated-system + shared is the real pool.
    /// </summary>
    internal static ulong SelectAdapterBudgetBytes(
        ulong dedicatedVideoMemory,
        ulong dedicatedSystemMemory,
        ulong sharedSystemMemory)
    {
        if (dedicatedVideoMemory >= IntegratedDedicatedVramThresholdBytes)
            return dedicatedVideoMemory;

        // A zero dedicated reading is the unknown/driver-anomaly signal (the DXGI factory already
        // skips SOFTWARE/WARP adapters). Do not infer UMA shared memory from it: that would hand a
        // discrete driver reporting 0 half of system RAM. Return 0 so the caller applies the
        // historical 4 GiB unknown/floor budget. Real integrated carve-outs (Arc/Iris/APU) report a
        // positive dedicated aperture/sideport and take the shared system-memory path below.
        if (dedicatedVideoMemory == 0)
            return 0;

        // Integrated/UMA (Intel Arc/Iris, AMD APU): the small dedicated carve-out/sideport plus the
        // shared system-memory pool is the usable memory. DXGI 1.1 DXGI_ADAPTER_DESC1 has no
        // UMA/integrated flag, so a legacy sub-1 GiB discrete GPU is architecturally indistinguishable
        // here; such unsupported EP targets are bounded by the 4096 MiB floor/clamp and runtime
        // eviction/process observation. IDXGIAdapter3 memory-segment groups are the precise future
        // per-adapter UMA/discrete association if legacy discrete targets become supported.
        return dedicatedVideoMemory + dedicatedSystemMemory + sharedSystemMemory;
    }

    /// <summary>
    /// Global admission ceiling across a hybrid adapter set. Real discrete VRAM wins:
    /// integrated/UMA shared system memory is not VRAM a discrete-GPU EP can allocate, and
    /// the pool applies one default budget to every accelerator bucket, so an iGPU shared
    /// pool must not inflate the dGPU ceiling. UMA shared capacity is the fallback only for
    /// integrated/APU-only systems with no discrete adapter.
    /// </summary>
    internal static ulong SelectHybridSafeBudgetBytes(ulong maxDiscreteBytes, ulong maxUmaBytes) =>
        maxDiscreteBytes > 0 ? maxDiscreteBytes : maxUmaBytes;

    /// <summary>
    /// Largest dedicated video memory (MB) across PCI GPU devices on Linux:
    /// NVIDIA via /proc/driver/nvidia, AMD via amdgpu sysfs, Intel iGPU reports 0
    /// (shared memory — floor budget applies). Pure managed file IO so it compiles
    /// on every leg; returns 0 off-Linux or on any failure.
    /// </summary>
    internal static long QueryLinuxMaxDedicatedVramMb()
    {
        long sysfsMb = QueryLinuxSysfsMaxDedicatedVramMb();
        if (sysfsMb > 0)
            return sysfsMb;

        // Container runtimes often hide /proc/driver/nvidia even with --gpus all,
        // which silently dropped the budget to the floor. NVML is injected by the
        // NVIDIA container toolkit whenever a GPU is passed through, so it is the
        // reliable in-container source.
        return QueryNvmlMaxDedicatedVramMb();
    }

    private static long QueryLinuxSysfsMaxDedicatedVramMb()
    {
        if (!OperatingSystem.IsLinux())
            return 0;

        try
        {
            const string pciBase = "/sys/bus/pci/devices";
            if (!Directory.Exists(pciBase))
                return 0;

            long maxMb = 0;
            foreach (string deviceDir in Directory.EnumerateDirectories(pciBase))
            {
                try
                {
                    string? classText = ReadTextFile(Path.Join(deviceDir, "class"))?.Trim();
                    if (classText is null || !TryParseHex(classText, out uint classCode))
                        continue;

                    uint classGroup = classCode & 0xFFFF00;
                    if (classGroup != PciClassVga && classGroup != PciClass3DCtrl && classGroup != PciClassDisplay)
                        continue;

                    string? vendorText = ReadTextFile(Path.Join(deviceDir, "vendor"))?.Trim();
                    if (vendorText is null || !TryParseHex(vendorText, out uint vendorId))
                        continue;

                    long vramMb = vendorId switch
                    {
                        VendorNvidia => ReadNvidiaVramMb(Path.GetFileName(deviceDir)),
                        VendorAmd => ReadAmdVramMb(deviceDir),
                        _ => 0,
                    };
                    if (vramMb > maxMb)
                        maxMb = vramMb;
                }
                catch
                {
                    continue;
                }
            }

            return maxMb;
        }
        catch
        {
            return 0;
        }
    }

    private const uint PciClassVga = 0x030000;
    private const uint PciClass3DCtrl = 0x030200;
    private const uint PciClassDisplay = 0x038000;

    private const uint VendorNvidia = 0x10de;
    private const uint VendorAmd = 0x1002;

    private static long ReadNvidiaVramMb(string address)
    {
        // /proc format: "Video Memory:      8192 MB"
        string? text = ReadTextFile($"/proc/driver/nvidia/gpus/{address}/information");
        return text is null ? 0 : ParseNvidiaInformationMb(text);
    }

    internal static long ParseNvidiaInformationMb(string text)
    {
        foreach (string line in text.Split('\n'))
        {
            if (!line.StartsWith("Video Memory:", StringComparison.OrdinalIgnoreCase))
                continue;

            // Formats observed: "8192 MB", "8192MB", "8192 MiB".
            string token = line["Video Memory:".Length..].Trim()
                .Split(' ', StringSplitOptions.RemoveEmptyEntries)
                .FirstOrDefault() ?? string.Empty;
            token = token.TrimEnd("mMbBiI".ToCharArray());
            if (long.TryParse(token, out long mb) && mb > 0)
                return mb;
        }

        return 0;
    }

    internal static long MbFromNvmlMemoryInfo(ulong totalBytes) =>
        (long)(totalBytes / 1024 / 1024);

    /// <summary>
    /// Decodes an NVML fixed-size string buffer: NUL-padded UTF-8, terminated
    /// at the first NUL. Returns null for null/empty/whitespace-only buffers
    /// so callers treat the value as unknown.
    /// </summary>
    internal static string? DecodeNvmlString(byte[]? buffer)
    {
        if (buffer is null || buffer.Length == 0)
            return null;

        int length = Array.IndexOf(buffer, (byte)0);
        if (length < 0)
            length = buffer.Length;
        if (length == 0)
            return null;

        string decoded = Encoding.UTF8.GetString(buffer, 0, length).Trim();
        return decoded.Length == 0 ? null : decoded;
    }

    private static bool TryLoadNvmlLibrary(out nint library)
    {
        if (NativeLibrary.TryLoad("libnvidia-ml.so.1", out library))
            return true;

        library = nint.Zero;
        return NativeLibrary.TryLoad("libnvidia-ml.so", out library);
    }

    private static readonly Lazy<(string? DeviceName, string? DriverVersion)> CachedNvmlGpuIdentity =
        new(ProbeNvmlGpuIdentity);

    /// <summary>
    /// Device name and driver version of the first NVIDIA device via NVML
    /// (libnvidia-ml.so.1, injected by the NVIDIA container toolkit with
    /// --gpus all), plus the system driver version. Linux only; returns
    /// (null, null) on any failure (library absent, NVML error, empty
    /// strings) so callers treat identity as unknown. Sysfs/proc do not
    /// expose a usable GPU name or driver version inside containers, which
    /// left the hardware fingerprint at Unknown/unknown there. The result is
    /// computed once per process: NVML init/shutdown blocks on driver device
    /// initialization without persistence mode, and identity does not change.
    /// </summary>
    internal static (string? DeviceName, string? DriverVersion) QueryNvmlGpuIdentity() =>
        CachedNvmlGpuIdentity.Value;

    private static (string? DeviceName, string? DriverVersion) ProbeNvmlGpuIdentity()
    {
        if (!OperatingSystem.IsLinux())
            return (null, null);

        nint library = nint.Zero;
        try
        {
            if (!TryLoadNvmlLibrary(out library))
                return (null, null);

            if (!TryGetExport<NvmlInitDelegate>(library, "nvmlInit_v2", out var init) ||
                !TryGetExport<NvmlDeviceGetHandleDelegate>(library, "nvmlDeviceGetHandleByIndex_v2", out var getHandle) ||
                !TryGetExport<NvmlSystemGetDriverVersionDelegate>(library, "nvmlSystemGetDriverVersion", out var getDriverVersion) ||
                !TryGetExport<NvmlDeviceGetNameDelegate>(library, "nvmlDeviceGetName", out var getName))
            {
                return (null, null);
            }

            if (init() != 0)
                return (null, null);

            try
            {
                string? driverVersion = null;
                byte[] driverBuffer = new byte[80];
                if (getDriverVersion(driverBuffer, (uint)driverBuffer.Length) == 0)
                    driverVersion = DecodeNvmlString(driverBuffer);

                string? deviceName = null;
                if (getHandle(0, out nint device) == 0 && device != nint.Zero)
                {
                    byte[] nameBuffer = new byte[128];
                    if (getName(device, nameBuffer, (uint)nameBuffer.Length) == 0)
                        deviceName = DecodeNvmlString(nameBuffer);
                }

                return (deviceName, driverVersion);
            }
            finally
            {
                if (TryGetExport<NvmlShutdownDelegate>(library, "nvmlShutdown", out var shutdown))
                    _ = shutdown();
            }
        }
        catch (Exception ex) when (ex is DllNotFoundException or EntryPointNotFoundException
            or BadImageFormatException or InvalidOperationException or ArgumentException
            or NotSupportedException or MarshalDirectiveException or SEHException)
        {
            return (null, null);
        }
        finally
        {
            if (library != nint.Zero)
                NativeLibrary.Free(library);
        }
    }

    /// <summary>
    /// Largest dedicated VRAM (MB) across NVIDIA devices via NVML
    /// (libnvidia-ml.so.1, injected by the NVIDIA container toolkit with
    /// --gpus all). Linux only; returns 0 on any failure (library absent,
    /// no devices, NVML error) so callers treat it as unknown.
    /// </summary>
    internal static long QueryNvmlMaxDedicatedVramMb()
    {
        if (!OperatingSystem.IsLinux())
            return 0;

        nint library = nint.Zero;
        try
        {
            if (!TryLoadNvmlLibrary(out library))
            {
                return 0;
            }

            if (!TryGetExport<NvmlInitDelegate>(library, "nvmlInit_v2", out var init) ||
                !TryGetExport<NvmlDeviceGetCountDelegate>(library, "nvmlDeviceGetCount_v2", out var getCount) ||
                !TryGetExport<NvmlDeviceGetHandleDelegate>(library, "nvmlDeviceGetHandleByIndex_v2", out var getHandle) ||
                !TryGetExport<NvmlDeviceGetMemoryInfoDelegate>(library, "nvmlDeviceGetMemoryInfo", out var getMemoryInfo))
            {
                return 0;
            }

            if (init() != 0)
                return 0;

            try
            {
                if (getCount(out uint count) != 0 || count == 0)
                    return 0;

                long maxMb = 0;
                for (uint i = 0; i < count; i++)
                {
                    if (getHandle(i, out nint device) != 0)
                        continue;

                    if (getMemoryInfo(device, out NvmlMemory memory) != 0)
                        continue;

                    long mb = MbFromNvmlMemoryInfo(memory.Total);
                    if (mb > maxMb)
                        maxMb = mb;
                }

                return maxMb;
            }
            finally
            {
                if (TryGetExport<NvmlShutdownDelegate>(library, "nvmlShutdown", out var shutdown))
                    _ = shutdown();
            }
        }
        catch (Exception ex) when (ex is DllNotFoundException or EntryPointNotFoundException
            or BadImageFormatException or InvalidOperationException or ArgumentException
            or NotSupportedException or MarshalDirectiveException or SEHException)
        {
            return 0;
        }
        finally
        {
            if (library != nint.Zero)
                NativeLibrary.Free(library);
        }
    }

    private static bool TryGetExport<TDelegate>(nint library, string name, out TDelegate fn)
        where TDelegate : Delegate
    {
        fn = null!;
        if (!NativeLibrary.TryGetExport(library, name, out nint address) || address == nint.Zero)
            return false;

        fn = Marshal.GetDelegateForFunctionPointer<TDelegate>(address);
        return true;
    }

    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    private delegate int NvmlInitDelegate();

    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    private delegate int NvmlShutdownDelegate();

    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    private delegate int NvmlDeviceGetCountDelegate(out uint count);

    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    private delegate int NvmlDeviceGetHandleDelegate(uint index, out nint device);

    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    private delegate int NvmlDeviceGetMemoryInfoDelegate(nint device, out NvmlMemory memory);

    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    private delegate int NvmlSystemGetDriverVersionDelegate(byte[] buffer, uint length);

    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    private delegate int NvmlDeviceGetNameDelegate(nint device, byte[] buffer, uint length);

    /// <summary>nvmlMemory_t: total/free/used bytes, in that order.</summary>
    [StructLayout(LayoutKind.Sequential)]
    private struct NvmlMemory
    {
        public ulong Total;
        public ulong Free;
        public ulong Used;
    }

    private static long ReadAmdVramMb(string deviceDir)
    {
        string? bytesText = null;
        try
        {
            string? drmLink = Directory.EnumerateDirectories(deviceDir)
                .FirstOrDefault(d => Path.GetFileName(d).StartsWith("drm", StringComparison.Ordinal));
            if (drmLink is null)
                return 0;

            bytesText = ReadTextFile(Path.Join(deviceDir, "mem_info_vram_total"));
        }
        catch
        {
            return 0;
        }

        return ParseAmdVramBytes(bytesText);
    }

    internal static long ParseAmdVramBytes(string? bytesText) =>
        bytesText is not null && long.TryParse(bytesText.Trim(), out long bytes) && bytes > 0
            ? bytes / 1024 / 1024
            : 0;

    internal static bool TryParseHex(string text, out uint value)
    {
        ReadOnlySpan<char> span = text.AsSpan().TrimStart("0x").TrimStart("0X");
        return uint.TryParse(span, System.Globalization.NumberStyles.HexNumber, null, out value);
    }

    private static string? ReadTextFile(string path)
    {
        try
        {
            return File.Exists(path) ? File.ReadAllText(path) : null;
        }
        catch (IOException)
        {
            return null;
        }
        catch (UnauthorizedAccessException)
        {
            return null;
        }
    }

    private static class NativeMethods
    {
        public static Guid IID_IDXGIFactory1 = new("770aae78-f26f-4dba-a829-253c83d1b387");

        public const uint DXGI_ADAPTER_FLAG_SOFTWARE = 2;

        [DllImport("dxgi.dll", ExactSpelling = true, PreserveSig = true)]
        public static extern int CreateDXGIFactory1(ref Guid riid, out nint ppFactory);

        public static int IDXGIFactory1_EnumAdapters1(nint factory, uint adapterIndex, out nint adapter)
        {
            // IDXGIFactory1::EnumAdapters1 is vtable slot 12.
            nint vtable = Marshal.ReadIntPtr(factory);
            nint fnPtr = Marshal.ReadIntPtr(vtable, 12 * nint.Size);

            var fn = Marshal.GetDelegateForFunctionPointer<EnumAdapters1Delegate>(fnPtr);
            return fn(factory, adapterIndex, out adapter);
        }

        public static int IDXGIAdapter1_GetDesc1(nint adapter, ref DxgiAdapterDesc1 desc)
        {
            // IDXGIAdapter1::GetDesc1 is vtable slot 10.
            nint vtable = Marshal.ReadIntPtr(adapter);
            nint fnPtr = Marshal.ReadIntPtr(vtable, 10 * nint.Size);

            var fn = Marshal.GetDelegateForFunctionPointer<GetDesc1Delegate>(fnPtr);
            return fn(adapter, ref desc);
        }

        [UnmanagedFunctionPointer(CallingConvention.StdCall)]
        public delegate int EnumAdapters1Delegate(nint thisPtr, uint adapterIndex, out nint adapter);

        [UnmanagedFunctionPointer(CallingConvention.StdCall)]
        public delegate int GetDesc1Delegate(nint thisPtr, ref DxgiAdapterDesc1 desc);
    }

    /// <summary>
    /// Snapshot of Apple Silicon unified memory (or Intel Mac Metal working set).
    /// </summary>
    internal readonly record struct MacUnifiedMemoryInfo(
        long TotalPhysicalMemoryMb,
        long AvailableMemoryMb,
        long RecommendedWorkingSetMb,
        bool IsUnifiedMemory);

    private static readonly Lazy<MacUnifiedMemoryInfo?> CachedMacStaticMemory = new(ProbeMacStaticMemory);

    private static MacUnifiedMemoryInfo? ProbeMacStaticMemory()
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
        catch (Exception ex) when (ex is DllNotFoundException or EntryPointNotFoundException or BadImageFormatException or InvalidOperationException or System.Runtime.InteropServices.ExternalException)
        {
            // Keep sysctl total and architecture-inferred IsUnifiedMemory when Metal is unavailable.
        }

        return new MacUnifiedMemoryInfo(
            TotalPhysicalMemoryMb: totalPhysicalMb,
            AvailableMemoryMb: 0,
            RecommendedWorkingSetMb: recommendedWorkingSetMb,
            IsUnifiedMemory: isUnified);
    }

    internal static MacUnifiedMemoryInfo? QueryMacUnifiedMemoryInfo()
    {
        if (CachedMacStaticMemory.Value is not { } info)
            return null;

        long availableMb = QueryMacAvailableMemoryMbCore(info.TotalPhysicalMemoryMb);
        return info with { AvailableMemoryMb = availableMb };
    }

    internal static long QueryMacUnifiedMemoryMb() =>
        CachedMacStaticMemory.Value is { } info
            ? (info.IsUnifiedMemory ? info.TotalPhysicalMemoryMb : info.RecommendedWorkingSetMb)
            : 0;

    internal static long QueryMacAvailableMemoryMb() =>
        CachedMacStaticMemory.Value is { } info
            ? QueryMacAvailableMemoryMbCore(info.TotalPhysicalMemoryMb)
            : 0;

    private static long QueryMacTotalPhysicalMemoryMb()
    {
        try
        {
            ulong bytes = 0;
            nuint len = (nuint)sizeof(ulong);
            if (MacNativeMethods.sysctlbyname("hw.memsize", ref bytes, ref len, nint.Zero, 0) == 0 && bytes > 0)
                return (long)(bytes / (1024UL * 1024UL));
        }
        catch (Exception ex) when (ex is DllNotFoundException or EntryPointNotFoundException or BadImageFormatException or InvalidOperationException or System.Runtime.InteropServices.ExternalException)
        {
            // Fall through to GC.GetGCMemoryInfo fallback below.
        }

        try
        {
            long gcBytes = GC.GetGCMemoryInfo().TotalAvailableMemoryBytes;
            return gcBytes > 0 ? gcBytes / (1024L * 1024L) : 0;
        }
        catch (Exception ex) when (ex is InvalidOperationException or NotSupportedException or System.Runtime.InteropServices.ExternalException)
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
        catch (Exception ex) when (ex is DllNotFoundException or EntryPointNotFoundException or BadImageFormatException or InvalidOperationException or OverflowException or System.Runtime.InteropServices.ExternalException)
        {
            return 0;
        }
    }

    private static readonly Lazy<uint> CachedMachTaskSelf = new(ReadMachTaskSelf);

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

    /// <summary>
    /// Mirrors the native DXGI_ADAPTER_DESC1 prefix through DedicatedVideoMemory;
    /// field order must match the native layout.
    /// </summary>
    [StructLayout(LayoutKind.Sequential, CharSet = CharSet.Unicode)]
    private struct DxgiAdapterDesc1
    {
        [MarshalAs(UnmanagedType.ByValTStr, SizeConst = 128)]
        public string Description;

        public uint VendorId;
        public uint DeviceId;
        public uint SubSysId;
        public uint Revision;
        public nuint DedicatedVideoMemory;
        public nuint DedicatedSystemMemory;
        public nuint SharedSystemMemory;
        public long AdapterLuid;
        public uint Flags;
    }
}
