using System.Runtime.InteropServices;

namespace Trackdub.Contracts.ApplicationContracts;

/// <summary>
/// Resolves which CUDA variant of the TensorRT RTX EP ABI bundle this machine can run. The bundle
/// is published per CUDA major line (cu12, cu13) and the variant must not exceed the NVIDIA driver's
/// CUDA capability: a cu13 binary requires a CUDA-13-capable driver. Selection is automatic from
/// the driver-reported CUDA version (<see cref="NvidiaDriverCudaVersion"/>), preferring the newer
/// line when the driver supports it. Installed CUDA toolkits play no part: they install side by side
/// and say nothing about what the driver can run. <see cref="OverrideEnvironmentVariable"/> forces a
/// variant for testing or for machines where the driver query is unreliable, but a forced cu13 on a
/// driver that reports CUDA 12 falls back to cu12, since that pairing cannot load. The result is
/// process-cached because the driver cannot change underneath a running process.
/// </summary>
public static class TensorRtRtxCudaVariantResolver
{
    public const string OverrideEnvironmentVariable = "TRACKDUB_TRT_RTX_CUDA_VARIANT";

    public const string PreferredVariant = "cu13";

    private static readonly Lazy<TensorRtRtxCudaVariantResolution> s_resolution = new(() =>
        Resolve(Environment.GetEnvironmentVariable(OverrideEnvironmentVariable), NvidiaDriverCudaVersion.Current));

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

    /// <summary>
    /// Selects the variant from an override value and the driver API CUDA version
    /// (major * 1000 + minor * 10), either of which may be absent.
    /// </summary>
    public static TensorRtRtxCudaVariantResolution Resolve(string? overrideValue, int? driverCudaVersion)
    {
        string? forced = NormalizeVariant(overrideValue);
        int? driverMajor = driverCudaVersion is int version ? NvidiaDriverCudaVersion.Major(version) : null;
        string? driverText = driverCudaVersion is int known
            ? $"NVIDIA driver supports CUDA {NvidiaDriverCudaVersion.Major(known)}.{NvidiaDriverCudaVersion.Minor(known)}"
            : null;

        if (forced is not null)
        {
            if (forced == "cu13" && driverMajor is < 13)
            {
                return new TensorRtRtxCudaVariantResolution(
                    "cu12",
                    driverMajor,
                    $"{OverrideEnvironmentVariable}=cu13 ignored: {driverText}, and the cu13 bundle needs a CUDA 13 driver; selected cu12.");
            }

            return new TensorRtRtxCudaVariantResolution(
                forced,
                driverMajor,
                $"Variant forced to {forced} by {OverrideEnvironmentVariable}." + (driverText is null ? string.Empty : $" {driverText}."));
        }

        string ignoredOverride = string.IsNullOrWhiteSpace(overrideValue)
            ? string.Empty
            : $" Ignored unrecognized {OverrideEnvironmentVariable}='{overrideValue.Trim()}'; expected cu12 or cu13.";

        if (driverMajor is null)
        {
            // No driver answer means no usable NVIDIA driver at all; the hardware gate reports that
            // separately. Default to the preferred line so install layout and fingerprints stay stable.
            return new TensorRtRtxCudaVariantResolution(
                PreferredVariant,
                DriverCudaMajor: null,
                $"NVIDIA driver CUDA version could not be queried; assuming {PreferredVariant}. "
                + "If the machine only has a CUDA 12 driver, set " + OverrideEnvironmentVariable + "=cu12."
                + ignoredOverride);
        }

        string variant = driverMajor >= 13 ? "cu13" : "cu12";
        return new TensorRtRtxCudaVariantResolution(
            variant,
            driverMajor,
            $"{driverText}; selected {variant}.{ignoredOverride}");
    }

    private static string? NormalizeVariant(string? value)
    {
        string? trimmed = value?.Trim();
        return string.Equals(trimmed, "cu13", StringComparison.OrdinalIgnoreCase) ? "cu13"
            : string.Equals(trimmed, "cu12", StringComparison.OrdinalIgnoreCase) ? "cu12"
            : null;
    }
}

/// <param name="Variant">"cu13" or "cu12".</param>
/// <param name="DriverCudaMajor">Driver-reported CUDA major when the query succeeded, else null. Reported even when the variant is forced.</param>
public sealed record TensorRtRtxCudaVariantResolution(string Variant, int? DriverCudaMajor, string Detail);
