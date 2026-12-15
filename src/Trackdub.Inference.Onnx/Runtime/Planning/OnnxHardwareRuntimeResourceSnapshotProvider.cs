using Trackdub.Contracts.Hardware;
using Trackdub.Domain;
using Trackdub.Inference.Onnx.Pool;

namespace Trackdub.Inference.Onnx.Runtime.Planning;

/// <summary>Exposes the ONNX pool and CPU gate's current admission accounting without changing it.</summary>
public sealed class OnnxHardwareRuntimeResourceSnapshotProvider : IHardwareRuntimeResourceSnapshotProvider
{
    public HardwareRuntimeResourceSnapshot Capture(IReadOnlyList<DeviceEntry> devices) =>
        InferenceSessionPool.CaptureSharedResourceSnapshot(devices);
}
