using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using Trackdub.Inference.Onnx.Runtime;

namespace Trackdub.Inference.Onnx.Tests;

public sealed class CudaProbeModelTests
{
    [Fact]
    public void Probe_model_bytes_create_a_valid_cpu_session()
    {
        // The sacrificial CUDA probe depends on these bytes being a valid ONNX model.
        // A CPU round-trip pins the hand-built protobuf encoding independent of any GPU:
        // Conv of a -2.5 plane with an all-ones 3x3 kernel is -22.5 everywhere, and Relu
        // clamps every output element to exactly 0.
        using var sessionOptions = new SessionOptions();
        using var session = new InferenceSession(CudaProbeModel.BuildProbeModel(), sessionOptions);
        var inputs = new List<NamedOnnxValue>
        {
            NamedOnnxValue.CreateFromTensor("x", new DenseTensor<float>(Enumerable.Repeat(CudaProbeModel.ProbeInputValue, 64).ToArray(), new[] { 1, 1, 8, 8 })),
            NamedOnnxValue.CreateFromTensor("w", new DenseTensor<float>(Enumerable.Repeat(CudaProbeModel.ProbeWeightValue, 9).ToArray(), new[] { 1, 1, 3, 3 })),
        };
        using IDisposableReadOnlyCollection<DisposableNamedOnnxValue> results = session.Run(inputs);
        float[] output = results[0].AsTensor<float>().ToArray();
        Assert.Equal(36, output.Length);
        Assert.All(output, value => Assert.Equal(0f, value));
    }
}
