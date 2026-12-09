using System.Collections.Concurrent;
using System.Runtime.InteropServices;

namespace Trackdub.Contracts.Diagnostics;

/// <summary>
/// NVTX ranges that show up in an NVIDIA Nsight Systems timeline. Dormant unless a profiler
/// attaches: when <c>NVTX_INJECTION64_PATH</c> is not set (the profiler sets it for the launched
/// process), every call is a null check and no native code is touched. Set <c>TRACKDUB_NVTX=0</c>
/// to refuse an attached profiler.
/// </summary>
/// <remarks>
/// The CUDA 13 toolkit and Nsight Systems ship NVTX as headers only, so there is no library to
/// P/Invoke. This type performs the documented NVTX3 injection handshake directly: it loads the
/// profiler's injection library, calls <c>InitializeInjectionNvtx2</c> with an export-table
/// callback, and lets the profiler write its <c>RangeStartA</c>/<c>RangeEnd</c> implementations
/// into function-pointer slots owned by this process. Ranges use start/end ids rather than the
/// per-thread push/pop stack, because most instrumented phases await across threads.
/// </remarks>
public static class NvtxRange
{
    private const int NvtxVersion = 3;
    private const uint ExportTableCallbacks = 1;
    private const uint ExportTableVersionInfo = 3;
    private const int CallbackModuleCore = 1;
    private const int CoreIdRangeStartA = 5;
    private const int CoreIdRangeEnd = 7;
    private const int MaxCachedNames = 4096;

    // Callback id count (the header's *_SIZE enumerator) per module, indexed by module number:
    // 1 core, 2 cuda, 3 opencl, 4 cudart, 5 core2, 6 sync. Profilers request every module during
    // initialization and some reject the attach when any is refused, so all are served; only the
    // core range functions are ever called.
    private static readonly int[] ModuleSizes = [0, 16, 9, 15, 7, 16, 7];

    private static readonly NvtxRuntime? Runtime;

    static NvtxRange()
    {
        Runtime = Initialize(out string status);
        Status = status;
    }

    /// <summary>True when a profiler is attached and ranges are being delivered to it.</summary>
    public static bool IsEnabled => Runtime is not null;

    /// <summary>Why ranges are or are not active, for diagnostics logs.</summary>
    public static string Status { get; }

    /// <summary>Opens a range that closes when the returned scope is disposed. No-op when no profiler is attached.</summary>
    public static Scope Begin(string name) => new(BeginRange(name));

    internal static ulong BeginRange(string name)
    {
        NvtxRuntime? runtime = Runtime;
        if (runtime is null || string.IsNullOrEmpty(name))
        {
            return 0;
        }

        nint message = runtime.GetMessage(name);
        return message == 0 ? 0 : runtime.RangeStart(message);
    }

    internal static void EndRange(ulong id)
    {
        if (id != 0)
        {
            Runtime?.RangeEnd(id);
        }
    }

    /// <summary>A range opened by <see cref="Begin"/>.</summary>
    public readonly struct Scope : IDisposable
    {
        private readonly ulong id;

        internal Scope(ulong id) => this.id = id;

        public void Dispose() => EndRange(id);
    }

    private static NvtxRuntime? Initialize(out string status)
    {
        string? injectionPath = Environment.GetEnvironmentVariable("NVTX_INJECTION64_PATH");
        if (string.IsNullOrWhiteSpace(injectionPath))
        {
            status = "disabled: no profiler attached";
            return null;
        }

        string? optOut = Environment.GetEnvironmentVariable("TRACKDUB_NVTX");
        if (optOut is "0" || string.Equals(optOut, "false", StringComparison.OrdinalIgnoreCase))
        {
            status = "disabled: TRACKDUB_NVTX=0";
            return null;
        }

        try
        {
            return NvtxRuntime.Connect(injectionPath, out status);
        }
        catch (Exception ex) when (ex is DllNotFoundException or EntryPointNotFoundException or BadImageFormatException
            or MarshalDirectiveException or InvalidOperationException or ArgumentException)
        {
            // Profiling aids must never break a run.
            status = $"unavailable: {ex.GetType().Name}";
            return null;
        }
    }

    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    private delegate int InitializeInjectionDelegate(nint getExportTable);

    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    private delegate nint GetExportTableDelegate(uint tableId);

    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    private delegate int GetModuleFunctionTableDelegate(int module, nint outTable, nint outSize);

    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    private delegate void SetInjectionVersionDelegate(uint version);

    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    private delegate ulong RangeStartADelegate(nint message);

    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    private delegate void RangeEndDelegate(ulong id);

    /// <summary>Native state kept alive for the life of the process (the profiler holds these pointers).</summary>
    private sealed class NvtxRuntime
    {
        private readonly ConcurrentDictionary<string, nint> messages = new(StringComparer.Ordinal);
        private readonly GetExportTableDelegate getExportTable;
        private readonly GetModuleFunctionTableDelegate getModuleFunctionTable;
        private readonly SetInjectionVersionDelegate setInjectionVersion;
        private readonly nint callbacksTable;
        private readonly nint versionTable;
        private readonly nint[] moduleTables = new nint[ModuleSizes.Length];
        private readonly nint[] moduleSlots = new nint[ModuleSizes.Length];
        private RangeStartADelegate? rangeStart;
        private RangeEndDelegate? rangeEnd;

        private NvtxRuntime()
        {
            getExportTable = GetExportTable;
            getModuleFunctionTable = GetModuleFunctionTable;
            setInjectionVersion = SetInjectionVersion;

            // NvtxExportTableCallbacks { size_t struct_size; fn GetModuleFunctionTable; }
            callbacksTable = AllocateZeroed(2 * nint.Size);
            Marshal.WriteIntPtr(callbacksTable, 0, 2 * nint.Size);
            Marshal.WriteIntPtr(callbacksTable, nint.Size, Marshal.GetFunctionPointerForDelegate(getModuleFunctionTable));

            // NvtxExportTableVersionInfo { size_t struct_size; uint32 version; uint32 reserved; fn SetInjectionNvtxVersion; }
            versionTable = AllocateZeroed(3 * nint.Size);
            Marshal.WriteIntPtr(versionTable, 0, 3 * nint.Size);
            Marshal.WriteInt32(versionTable, nint.Size, NvtxVersion);
            Marshal.WriteIntPtr(versionTable, 2 * nint.Size, Marshal.GetFunctionPointerForDelegate(setInjectionVersion));

            // One function table per module: entries 1..size-1 point at slots the profiler fills;
            // entry 0 and the final entry stay null (the header reserves one extra null so a tool
            // reading past the end fails loudly instead of corrupting memory).
            for (int module = 1; module < ModuleSizes.Length; module++)
            {
                int size = ModuleSizes[module];
                moduleSlots[module] = AllocateZeroed((size - 1) * nint.Size);
                moduleTables[module] = AllocateZeroed((size + 1) * nint.Size);
                for (int id = 1; id < size; id++)
                {
                    Marshal.WriteIntPtr(moduleTables[module], id * nint.Size, moduleSlots[module] + ((id - 1) * nint.Size));
                }
            }
        }

        public static NvtxRuntime? Connect(string injectionPath, out string status)
        {
            if (!NativeLibrary.TryLoad(injectionPath, out nint library))
            {
                status = "unavailable: profiler injection library did not load";
                return null;
            }

            if (!NativeLibrary.TryGetExport(library, "InitializeInjectionNvtx2", out nint entryPoint))
            {
                status = "unavailable: injection library has no InitializeInjectionNvtx2";
                return null;
            }

            var runtime = new NvtxRuntime();
            var initialize = Marshal.GetDelegateForFunctionPointer<InitializeInjectionDelegate>(entryPoint);
            if (initialize(Marshal.GetFunctionPointerForDelegate(runtime.getExportTable)) == 0)
            {
                status = "unavailable: profiler rejected initialization";
                return null;
            }

            nint coreSlots = runtime.moduleSlots[CallbackModuleCore];
            nint startPointer = Marshal.ReadIntPtr(coreSlots, (CoreIdRangeStartA - 1) * nint.Size);
            nint endPointer = Marshal.ReadIntPtr(coreSlots, (CoreIdRangeEnd - 1) * nint.Size);
            if (startPointer == 0 || endPointer == 0)
            {
                status = "unavailable: profiler did not provide range functions";
                return null;
            }

            runtime.rangeStart = Marshal.GetDelegateForFunctionPointer<RangeStartADelegate>(startPointer);
            runtime.rangeEnd = Marshal.GetDelegateForFunctionPointer<RangeEndDelegate>(endPointer);
            status = "enabled";
            return runtime;
        }

        public ulong RangeStart(nint message) => rangeStart!(message);

        public void RangeEnd(ulong id) => rangeEnd!(id);

        public nint GetMessage(string name)
        {
            if (messages.TryGetValue(name, out nint cached))
            {
                return cached;
            }

            if (messages.Count >= MaxCachedNames)
            {
                return 0;
            }

            nint created = Marshal.StringToCoTaskMemUTF8(name);
            if (messages.TryAdd(name, created))
            {
                return created;
            }

            Marshal.FreeCoTaskMem(created);
            return messages[name];
        }

        private static nint AllocateZeroed(int bytes)
        {
            nint memory = Marshal.AllocHGlobal(bytes);
            for (int offset = 0; offset < bytes; offset++)
            {
                Marshal.WriteByte(memory, offset, 0);
            }

            return memory;
        }

        private nint GetExportTable(uint tableId) => tableId switch
        {
            ExportTableCallbacks => callbacksTable,
            ExportTableVersionInfo => versionTable,
            _ => 0,
        };

        private int GetModuleFunctionTable(int module, nint outTable, nint outSize)
        {
            if (module < 1 || module >= ModuleSizes.Length)
            {
                return 0;
            }

            if (outSize != 0)
            {
                Marshal.WriteInt32(outSize, ModuleSizes[module]);
            }

            if (outTable != 0)
            {
                Marshal.WriteIntPtr(outTable, moduleTables[module]);
            }

            return 1;
        }

        private static void SetInjectionVersion(uint version)
        {
            // The header documents this value as currently ignored.
            _ = version;
        }
    }
}
