using System.Runtime.InteropServices;
using System.Text;
using Trackdub.Domain;

namespace Trackdub.Inference.Onnx;

/// <summary>The enumerated adapter that is CUDA device 0 in this process.</summary>
public sealed record CudaPrimaryDevice(
    int DeviceIndex,
    string? HardwareBindingKey,
    uint? HardwareVendorId = null,
    uint? HardwareDeviceId = null);

/// <summary>
/// Finds the adapter that is CUDA device 0. The CUDA driver is asked directly because its ordinals
/// follow <c>CUDA_VISIBLE_DEVICES</c> and <c>CUDA_DEVICE_ORDER</c>, which adapter and NVML
/// enumeration ignore.
/// </summary>
public static class CudaPrimaryDeviceResolver
{
    internal readonly record struct CudaDeviceAddress(long? AdapterLuid, string? PciBusId);

    public static CudaPrimaryDevice? Resolve(IReadOnlyList<DeviceEntry> devices) =>
        Match(devices, QueryDeviceZero());

    internal static CudaPrimaryDevice? Match(IReadOnlyList<DeviceEntry> devices, CudaDeviceAddress? address)
    {
        if (address is not { } found)
        {
            return null;
        }

        DeviceEntry[] matches = devices
            .Where(device => device.Kind is DeviceKind.DiscreteGpu or DeviceKind.IntegratedGpu)
            .Where(device =>
                (found.AdapterLuid is long luid && device.AdapterLuid == luid)
                || (found.PciBusId is string busId
                    && string.Equals(device.PciAddress, busId, StringComparison.OrdinalIgnoreCase)))
            .ToArray();
        return matches.Length == 1
            ? new CudaPrimaryDevice(
                matches[0].DeviceIndex,
                matches[0].HardwareBindingKey,
                matches[0].HardwareVendorId,
                matches[0].HardwareDeviceId)
            : null;
    }

    [UnmanagedFunctionPointer(CallingConvention.Winapi)]
    private delegate int CuInit(uint flags);

    [UnmanagedFunctionPointer(CallingConvention.Winapi)]
    private delegate int CuDeviceGet(out int device, int ordinal);

    [UnmanagedFunctionPointer(CallingConvention.Winapi)]
    private delegate int CuDeviceGetLuid([Out] byte[] luid, out uint deviceNodeMask, int device);

    [UnmanagedFunctionPointer(CallingConvention.Winapi)]
    private delegate int CuDeviceGetPciBusId([Out] byte[] pciBusId, int length, int device);

    private static CudaDeviceAddress? QueryDeviceZero()
    {
        string? library = OperatingSystem.IsWindows() ? "nvcuda.dll"
            : OperatingSystem.IsLinux() ? "libcuda.so.1"
            : null;
        // The driver library stays loaded: CUDA does not support unloading it after cuInit.
        if (library is null || !NativeLibrary.TryLoad(library, out nint handle))
        {
            return null;
        }

        try
        {
            if (Bind<CuInit>(handle, "cuInit")(0) != 0
                || Bind<CuDeviceGet>(handle, "cuDeviceGet")(out int device, 0) != 0)
            {
                return null;
            }

            if (OperatingSystem.IsWindows())
            {
                byte[] luid = new byte[sizeof(long)];
                return Bind<CuDeviceGetLuid>(handle, "cuDeviceGetLuid")(luid, out _, device) == 0
                    ? new CudaDeviceAddress(BitConverter.ToInt64(luid), null)
                    : null;
            }

            byte[] busId = new byte[32];
            if (Bind<CuDeviceGetPciBusId>(handle, "cuDeviceGetPCIBusId")(busId, busId.Length, device) != 0)
            {
                return null;
            }

            int end = Array.IndexOf(busId, (byte)0);
            return new CudaDeviceAddress(null, Encoding.ASCII.GetString(busId, 0, end < 0 ? busId.Length : end));
        }
        catch (EntryPointNotFoundException)
        {
            return null;
        }
    }

    private static T Bind<T>(nint handle, string name)
        where T : Delegate =>
        Marshal.GetDelegateForFunctionPointer<T>(NativeLibrary.GetExport(handle, name));
}
