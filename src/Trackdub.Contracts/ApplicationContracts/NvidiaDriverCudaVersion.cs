using System.Runtime.InteropServices;

namespace Trackdub.Contracts.ApplicationContracts;

/// <summary>
/// The maximum CUDA version the installed NVIDIA driver supports, read from the driver itself. CUDA
/// toolkits install side by side and never change this value; only the driver does. Every CUDA major
/// choice (TensorRT RTX bundle variant, toolkit runtime, cuDNN build) must stay at or below it,
/// because a CUDA runtime newer than the driver fails with CUDA_ERROR_INSUFFICIENT_DRIVER.
/// </summary>
public static class NvidiaDriverCudaVersion
{
    private const int CudaErrorNotInitialized = 3;

    private static int s_cached;

    /// <summary>
    /// The driver API integer (major * 1000 + minor * 10, so CUDA 12.8 is 12080), or null when no
    /// NVIDIA driver answers. A successful read is process-cached because the driver cannot change
    /// under a running process; a failed read is not, so a later call retries.
    /// </summary>
    public static int? Current
    {
        get
        {
            int cached = Volatile.Read(ref s_cached);
            if (cached > 0)
            {
                return cached;
            }

            int? queried = Query();
            if (queried is int version)
            {
                Volatile.Write(ref s_cached, version);
            }

            return queried;
        }
    }

    /// <summary>The driver-supported CUDA major, or null when no NVIDIA driver answers.</summary>
    public static int? CurrentMajor => Current is int version ? Major(version) : null;

    public static int Major(int version) => version / 1000;

    public static int Minor(int version) => (version % 1000) / 10;

    /// <summary>
    /// Queries cuDriverGetVersion, which answers without cuInit on current drivers, so the common
    /// path never initializes CUDA in this process. Only if the driver reports
    /// CUDA_ERROR_NOT_INITIALIZED does it call cuInit(0) and ask once more.
    /// </summary>
    private static int? Query()
    {
        nint handle;
        if (OperatingSystem.IsWindows())
        {
            // The driver installs nvcuda.dll only into System32. A copy beside the app or on PATH
            // (redistributed with another tool, or left behind by an old install) would report a
            // CUDA version the real driver cannot run, so load from System32 alone.
            if (!NativeLibrary.TryLoad("nvcuda.dll", typeof(NvidiaDriverCudaVersion).Assembly, DllImportSearchPath.System32, out handle))
            {
                return null;
            }
        }
        else if (OperatingSystem.IsLinux())
        {
            // A toolkit stub libcuda.so.1 on the library path answers CUDA_ERROR_STUB_LIBRARY, which
            // the non-zero check below treats as no driver.
            if (!NativeLibrary.TryLoad("libcuda.so.1", out handle))
            {
                return null;
            }
        }
        else
        {
            return null;
        }

        bool keepLoaded = false;
        try
        {
            if (!NativeLibrary.TryGetExport(handle, "cuDriverGetVersion", out nint export))
            {
                return null;
            }

            var query = Marshal.GetDelegateForFunctionPointer<CuDriverGetVersionDelegate>(export);
            int status = query(out int version);
            if (status == CudaErrorNotInitialized &&
                NativeLibrary.TryGetExport(handle, "cuInit", out nint initExport) &&
                Marshal.GetDelegateForFunctionPointer<CuInitDelegate>(initExport)(0) == 0)
            {
                // cuInit leaves driver state live in this process; unloading the library under
                // it could destabilize a provider that loads CUDA later, so keep it loaded.
                keepLoaded = true;
                status = query(out version);
            }

            return status == 0 && version > 0 ? version : null;
        }
        catch
        {
            return null;
        }
        finally
        {
            if (!keepLoaded)
            {
                NativeLibrary.Free(handle);
            }
        }
    }

    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    private delegate int CuDriverGetVersionDelegate(out int version);

    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    private delegate int CuInitDelegate(uint flags);
}
