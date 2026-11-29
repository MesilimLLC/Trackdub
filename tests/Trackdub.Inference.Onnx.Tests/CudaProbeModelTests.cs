using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using Trackdub.Inference.Onnx.NativeCudaTensorRt;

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
        // The conv weight must be a constant initializer, not a graph input: classic TensorRT
        // only assigns a Conv whose weights are constant, so an input 'w' would silently move
        // the Conv to CPU and the TensorRT probe would validate nothing on the conv path.
        Assert.Equal(["x"], session.InputMetadata.Keys);
        using IDisposableReadOnlyCollection<DisposableNamedOnnxValue> results = session.Run(CudaProbeModel.CreateInputs());
        float[] output = results[0].AsTensor<float>().ToArray();
        Assert.Equal(36, output.Length);
        Assert.All(output, value => Assert.Equal(0f, value));
    }
}
