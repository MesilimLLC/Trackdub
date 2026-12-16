using Microsoft.ML.OnnxRuntime;
using Trackdub.Inference.Runtime.WinMlCatalog;

namespace Trackdub.Inference.Onnx.WinMlCatalog;

internal static class AmdGpuOrtDevice
{
    internal static bool Matches(string name, OrtHardwareDeviceType type) =>
        type is OrtHardwareDeviceType.GPU &&
        string.Equals(name, AmdGpuProviderConstants.OrtExecutionProviderName, StringComparison.Ordinal);

    internal static bool Matches(OrtEpDevice? device) =>
        device is not null && Matches(device.EpName, device.HardwareDevice.Type);

#if WINDOWS
    internal static OrtEpDevice? Find(OrtEnv environment) => environment.GetEpDevices()
        .FirstOrDefault(Matches);
#endif

    internal static bool TryAppend(SessionOptions options, out string? failure)
    {
#if WINDOWS && !TRACKDUB_ORT_STOCK
        try
        {
            WindowsMl.WindowsMlOnnxRuntimeNativeResolver.EnsureInitialized();
            OrtEnv environment = OrtEnv.Instance();
            if (Find(environment) is { } device)
            {
                options.AppendExecutionProvider(environment, [device], null);
                failure = null;
                return true;
            }
        }
        catch (Exception ex) when (ex is OnnxRuntimeException or InvalidOperationException or DllNotFoundException or EntryPointNotFoundException)
        {
            failure = ex.Message;
            return false;
        }
#endif
        failure = "No Windows ML AMDGPUExecutionProvider GPU device is registered.";
        return false;
    }
}
