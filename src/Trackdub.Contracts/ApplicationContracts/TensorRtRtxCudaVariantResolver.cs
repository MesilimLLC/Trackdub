using System.Runtime.InteropServices;

namespace Trackdub.Contracts.ApplicationContracts;

/// <summary>
/// Resolves which CUDA variant of the TensorRT RTX EP ABI bundle this machine can run. The bundle
/// is published per CUDA major line (cu12, cu13) and the variant must not exceed the NVIDIA driver's
/// CUDA capability: a cu13 binary requires a CUDA-13-capable driver. Selection is automatic from
/// the driver-reported CUDA version via cuDriverGetVersion, preferring the newer line when the
/// driver supports it. <see cref="OverrideEnvironmentVariable"/> forces a variant for testing or
/// for machines where the driver query is unreliable. The result is process-cached because the
/// driver cannot change underneath a running process.
/// </summary>
public static class TensorRtRtxCudaVariantResolver
{
    public const string OverrideEnvironmentVariable = "TRACKDUB_TRT_RTX_CUDA_VARIANT";

    public const string PreferredVariant = "cu13";

    private static readonly Lazy<TensorRtRtxCudaVariantResolution> s_resolution = new(ResolveCore);

    /// <summary>
    /// The runtime identifier segment for this machine's OS and architecture: win-x64, win-arm64,
    /// linux-x64, or linux-arm64. NVIDIA publishes the EP ABI bundle for exactly these four.
    /// </summary>
    public static string ResolveRuntimeIdentifier()
    {
        string osSegment = OperatingSystem.IsWindows() ? "win"
            : OperatingSystem.IsLinux() ? "linux"
            : throw new PlatformNotSupportedException(
                "TensorRT RTX EP ABI is supported on Windows and Linux only.");
        string archSegment = RuntimeInformation.OSArchitecture switch
        {
            Architecture.X64 => "x64",
            Architecture.Arm64 => "arm64",
            var other => throw new PlatformNotSupportedException(
                $"TensorRT RTX EP ABI is not published for architecture {other}; NVIDIA ships x64 and arm64 only."),
        };
        return $"{osSegment}-{archSegment}";
    }

    /// <summary>The CUDA variant selected for this machine: "cu13" or "cu12".</summary>
    public static string ResolvedVariant => s_resolution.Value.Variant;

    /// <summary>The full resolution with driver evidence, for diagnostics and user-facing detail.</summary>
    public static TensorRtRtxCudaVariantResolution Resolution => s_resolution.Value;

    private static TensorRtRtxCudaVariantResolution ResolveCore()
    {
        string? overrideValue = Environment.GetEnvironmentVariable(OverrideEnvironmentVariable);
        if (IsKnownVariant(overrideValue))
        {
            return new TensorRtRtxCudaVariantResolution(
                overrideValue!.Trim().ToLowerInvariant(),
                DriverCudaMajor: null,
                $"Variant forced to {overrideValue.Trim().ToLowerInvariant()} by {OverrideEnvironmentVariable}.");
        }

        int? driverVersion = QueryDriverCudaVersion();
        if (driverVersion is null)
        {
            // No driver answer means no usable NVIDIA driver at all; the hardware gate reports that
            // separately. Default to the preferred line so install layout and fingerprints stay stable.
            return new TensorRtRtxCudaVariantResolution(
                PreferredVariant,
                DriverCudaMajor: null,
                $"NVIDIA driver CUDA version could not be queried; assuming {PreferredVariant}. "
                + "If the machine only has a CUDA 12 driver, set " + OverrideEnvironmentVariable + "=cu12.");
        }

        int major = driverVersion.Value / 1000;
        int minor = (driverVersion.Value % 1000) / 10;
        string variant = major >= 13 ? "cu13" : "cu12";
        return new TensorRtRtxCudaVariantResolution(
            variant,
            major,
            $"NVIDIA driver supports CUDA {major}.{minor}; selected {variant}.");
    }

    private static bool IsKnownVariant(string? value) =>
        string.Equals(value?.Trim(), "cu13", StringComparison.OrdinalIgnoreCase)
        || string.Equals(value?.Trim(), "cu12", StringComparison.OrdinalIgnoreCase);

    /// <summary>
    /// The maximum CUDA version the installed NVIDIA driver supports, as the driver API integer
    /// (major * 1000 + minor * 10, so CUDA 12.8 is 12080), or null when no NVIDIA driver answers.
    /// cuDriverGetVersion does not require cuInit, so this never initializes CUDA in the process.
    /// </summary>
    private static int? QueryDriverCudaVersion()
    {
        string libraryName = OperatingSystem.IsWindows()
            ? "nvcuda.dll"
            : OperatingSystem.IsLinux() ? "libcuda.so.1" : string.Empty;
        if (libraryName.Length == 0)
        {
            return null;
        }

        if (!NativeLibrary.TryLoad(libraryName, out nint handle))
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

/// <param name="Variant">"cu13" or "cu12".</param>
/// <param name="DriverCudaMajor">Driver-reported CUDA major when the query succeeded, else null.</param>
public sealed record TensorRtRtxCudaVariantResolution(string Variant, int? DriverCudaMajor, string Detail);
