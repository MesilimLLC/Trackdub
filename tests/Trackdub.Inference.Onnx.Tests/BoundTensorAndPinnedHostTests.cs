using Microsoft.ML.OnnxRuntime;
using Trackdub.Inference.Onnx.Pool;

namespace Trackdub.Inference.Onnx.Tests;

public sealed class BoundTensorAndPinnedHostTests
{
    // x (float32 [1]) -> Identity -> y (float32 [1]); ir_version 7, opset 9.
    private static readonly byte[] IdentityOnnxModel =
    [
        0x08, 0x07, 0x3A, 0x3A, 0x0A, 0x10, 0x0A, 0x01, 0x78, 0x12, 0x01, 0x79, 0x22, 0x08,
        0x49, 0x64, 0x65, 0x6E, 0x74, 0x69, 0x74, 0x79, 0x12, 0x04, 0x74, 0x65, 0x73, 0x74,
        0x5A, 0x0F, 0x0A, 0x01, 0x78, 0x12, 0x0A, 0x0A, 0x08, 0x08, 0x01, 0x12, 0x04, 0x0A,
        0x02, 0x08, 0x01, 0x62, 0x0F, 0x0A, 0x01, 0x79, 0x12, 0x0A, 0x0A, 0x08, 0x08, 0x01,
        0x12, 0x04, 0x0A, 0x02, 0x08, 0x01, 0x42, 0x04, 0x0A, 0x00, 0x10, 0x09,
    ];

    [Fact]
    public void PinnedHostAllocatorResolver_ReturnsNullCleanlyOnCpuSession()
    {
        using var session = new InferenceSession(IdentityOnnxModel);
        OrtAllocator? allocator = PinnedHostAllocatorResolver.TryResolve(session);
        Assert.Null(allocator);
    }

    [Fact]
    public void DeviceBoundTensor_ManagedFallback_SupportsSpanAndBacking()
    {
        using var tensor = new DeviceBoundTensor<float>(OrtAllocator.DefaultInstance, [1, 4]);

        Assert.False(tensor.IsPageLockedHost);
        Assert.Equal(4, tensor.Length);
        tensor.CopyFrom([1f, 2f, 3f, 4f]);
        Assert.Equal([1f, 2f, 3f, 4f], tensor.Backing);
        Assert.Equal([1f, 2f, 3f, 4f], tensor.Span.ToArray());

        tensor.Clear();
        Assert.All(tensor.Backing, static v => Assert.Equal(0f, v));
    }

    [Fact]
    public void DeviceBoundTensor_WithAllocatedHostAllocator_UsesSpanWithoutManagedBacking()
    {
        using var tensor = new DeviceBoundTensor<float>(
            OrtAllocator.DefaultInstance,
            [1, 3],
            pinnedHostAllocator: OrtAllocator.DefaultInstance);

        Assert.True(tensor.IsPageLockedHost);
        Assert.Equal(3, tensor.Length);
        tensor.CopyFrom([10f, 20f, 30f]);
        Assert.Equal([10f, 20f, 30f], tensor.Host.GetTensorDataAsSpan<float>().ToArray());
        Assert.Throws<InvalidOperationException>(() => _ = tensor.Backing);

        tensor.Clear();
        Assert.Equal([0f, 0f, 0f], tensor.Span.ToArray());
    }
}
