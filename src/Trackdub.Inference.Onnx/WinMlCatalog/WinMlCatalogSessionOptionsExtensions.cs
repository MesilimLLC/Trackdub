using Microsoft.ML.OnnxRuntime;
using Trackdub.Domain;
using Trackdub.Inference.Runtime.WinMlCatalog;

namespace Trackdub.Inference.Onnx.WinMlCatalog;

internal static class WinMlCatalogSessionOptionsExtensions
{
    public static bool TryAppendOpenVinoCatalogProvider(SessionOptions options, out string? failureReason) =>
        TryAppendCatalogProvider(
            options,
            OpenVinoCatalogProviderConstants.OrtExecutionProviderName,
            preferredDeviceTypes: [OrtHardwareDeviceType.NPU, OrtHardwareDeviceType.GPU, OrtHardwareDeviceType.CPU],
            out failureReason);

    public static ExecutionProviderKind AppendOpenVinoCatalogOrFallback(SessionOptions options) =>
        TryAppendOpenVinoCatalogProvider(options, out _)
            ? ExecutionProviderKind.OpenVinoCatalog
            : ExecutionProviderKind.Cpu;

    public static bool TryAppendQnnProvider(SessionOptions options, out string? failureReason) =>
        TryAppendCatalogProvider(
            options,
            QnnProviderConstants.OrtExecutionProviderName,
            preferredDeviceTypes: [OrtHardwareDeviceType.NPU, OrtHardwareDeviceType.GPU],
            out failureReason);

    public static ExecutionProviderKind AppendQnnOrFallback(SessionOptions options) =>
        TryAppendQnnProvider(options, out _) ? ExecutionProviderKind.Qnn : ExecutionProviderKind.Cpu;

    public static bool TryAppendVitisAiProvider(SessionOptions options, out string? failureReason) =>
        TryAppendCatalogProvider(
            options,
            VitisAiProviderConstants.OrtExecutionProviderName,
            preferredDeviceTypes: [OrtHardwareDeviceType.NPU],
            out failureReason);

    public static ExecutionProviderKind AppendVitisAiOrFallback(SessionOptions options) =>
        TryAppendVitisAiProvider(options, out _) ? ExecutionProviderKind.VitisAi : ExecutionProviderKind.Cpu;

    internal static IReadOnlyDictionary<string, string>? BuildDefaultProviderOptions(
        string ortExecutionProviderName,
        OrtHardwareDeviceType deviceType)
    {
        if (string.Equals(ortExecutionProviderName, QnnProviderConstants.OrtExecutionProviderName, StringComparison.OrdinalIgnoreCase) &&
            deviceType == OrtHardwareDeviceType.NPU)
        {
            return new Dictionary<string, string>(StringComparer.Ordinal)
            {
                ["htp_performance_mode"] = "burst",
                ["htp_graph_finalization_optimization_mode"] = "3",
            };
        }

        return null;
    }

    internal static IReadOnlyDictionary<string, string>? GetDefaultQnnProviderOptionsForSelectedDevice()
    {
        try
        {
            IReadOnlyList<OrtEpDevice> devices = OrtEnv.Instance().GetEpDevices();
            OrtEpDevice? selectedDevice = FindPreferredCatalogDevice(
                devices,
                QnnProviderConstants.OrtExecutionProviderName,
                [OrtHardwareDeviceType.NPU, OrtHardwareDeviceType.GPU]);
            return selectedDevice is null
                ? null
                : BuildDefaultProviderOptions(
                    QnnProviderConstants.OrtExecutionProviderName,
                    selectedDevice.HardwareDevice.Type);
        }
        catch (Exception ex) when (ex is OnnxRuntimeException or InvalidOperationException or DllNotFoundException or EntryPointNotFoundException)
        {
            return null;
        }
    }

    private static bool TryAppendCatalogProvider(
        SessionOptions options,
        string ortExecutionProviderName,
        OrtHardwareDeviceType[] preferredDeviceTypes,
        out string? failureReason)
    {
        failureReason = null;

#if WINDOWS
        Trackdub.Inference.Onnx.WindowsMl.WindowsMlOnnxRuntimeNativeResolver.EnsureInitialized();
#endif

        try
        {
            IReadOnlyList<OrtEpDevice> devices = OrtEnv.Instance().GetEpDevices();
            OrtEpDevice? selectedDevice = FindPreferredCatalogDevice(
                devices,
                ortExecutionProviderName,
                preferredDeviceTypes);
            if (selectedDevice is not null)
            {
                IReadOnlyDictionary<string, string>? providerOptions =
                    BuildDefaultProviderOptions(ortExecutionProviderName, selectedDevice.HardwareDevice.Type);
                options.AppendExecutionProvider(OrtEnv.Instance(), [selectedDevice], providerOptions);
                return true;
            }

            if (devices.Any(candidate =>
                    string.Equals(candidate.EpName, ortExecutionProviderName, StringComparison.OrdinalIgnoreCase)))
            {
                options.AppendExecutionProvider(ortExecutionProviderName);
                return true;
            }

            failureReason = $"{ortExecutionProviderName} is not registered with ONNX Runtime.";
            return false;
        }
        catch (Exception ex) when (ex is OnnxRuntimeException or InvalidOperationException or DllNotFoundException or EntryPointNotFoundException)
        {
            failureReason = ex.Message;
            return false;
        }
    }

    private static OrtEpDevice? FindPreferredCatalogDevice(
        IReadOnlyList<OrtEpDevice> devices,
        string ortExecutionProviderName,
        IReadOnlyList<OrtHardwareDeviceType> preferredDeviceTypes)
    {
        foreach (OrtHardwareDeviceType deviceType in preferredDeviceTypes)
        {
            OrtEpDevice? device = devices.FirstOrDefault(candidate =>
                string.Equals(candidate.EpName, ortExecutionProviderName, StringComparison.OrdinalIgnoreCase) &&
                candidate.HardwareDevice.Type == deviceType);
            if (device is not null)
            {
                return device;
            }
        }

        return null;
    }
}
