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
    private static readonly Lazy<int?> s_current = new(Query);

    /// <summary>
    /// The driver API integer (major * 1000 + minor * 10, so CUDA 12.8 is 12080), or null when no
    /// NVIDIA driver answers. Process-cached because the driver cannot change under a running process.
    /// </summary>
    public static int? Current => s_current.Value;

    /// <summary>The driver-supported CUDA major, or null when no NVIDIA driver answers.</summary>
    public static int? CurrentMajor => Current is int version ? Major(version) : null;

    public static int Major(int version) => version / 1000;

    public static int Minor(int version) => (version % 1000) / 10;

    /// <summary>
    /// Queries cuDriverGetVersion, which does not require cuInit, so this never initializes CUDA.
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

        try
        {
            if (!NativeLibrary.TryGetExport(handle, "cuDriverGetVersion", out nint export))
            {
                return null;
            }

            var query = Marshal.GetDelegateForFunctionPointer<CuDriverGetVersionDelegate>(export);
            return query(out int version) == 0 && version > 0 ? version : null;
        }
        catch
        {
            return null;
        }
        finally
        {
            NativeLibrary.Free(handle);
        }
    }

    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    private delegate int CuDriverGetVersionDelegate(out int version);
}
