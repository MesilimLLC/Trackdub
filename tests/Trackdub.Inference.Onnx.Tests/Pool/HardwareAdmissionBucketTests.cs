using Trackdub.Domain;
using Trackdub.Inference.Onnx.Pool;

namespace Trackdub.Inference.Onnx.Tests.Pool;

public sealed class HardwareAdmissionBucketTests
{
    [Fact]
    public void BucketOf_BoundDevice_UsesPhysicalBindingAcrossOrdinalChanges()
    {
        InferenceSessionPool.AdmissionBucket beforeReorder = InferenceSessionPool.BucketOf(Key(deviceId: 0, bindingKey: "binding-a"));
        InferenceSessionPool.AdmissionBucket afterReorder = InferenceSessionPool.BucketOf(Key(deviceId: 2, bindingKey: "binding-a"));

        Assert.Equal(beforeReorder, afterReorder);
        Assert.Equal("binding-a", afterReorder.HardwareBindingKey);
        Assert.NotEqual(beforeReorder, InferenceSessionPool.BucketOf(Key(deviceId: 2, bindingKey: "binding-b")));
    }

    [Fact]
    public void BucketOf_UnboundDevice_RemainsScopedToItsOrdinal()
    {
        InferenceSessionPool.AdmissionBucket first = InferenceSessionPool.BucketOf(Key(deviceId: 0, bindingKey: null));
        InferenceSessionPool.AdmissionBucket second = InferenceSessionPool.BucketOf(Key(deviceId: 1, bindingKey: null));

        Assert.NotEqual(first, second);
    }

    private static SessionPoolKey Key(int deviceId, string? bindingKey) => new(
        engineFamily: "matrix-test",
        modelId: null,
        variant: null,
        provider: ExecutionProviderKind.Cuda,
        pathHash: "path-hash",
        deviceId: deviceId,
        graphRole: "default",
        optionsFingerprint: "options")
    {
        HardwareBindingKey = bindingKey
    };
}
