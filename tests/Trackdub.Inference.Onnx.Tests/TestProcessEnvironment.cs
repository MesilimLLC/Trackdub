using System.Runtime.CompilerServices;
using Trackdub.Inference.Onnx;

namespace Trackdub.Inference.Onnx.Tests;

internal static class TestProcessEnvironment
{
    /// <summary>
    /// TRACKDUB_TRT_RTX_CUDA_GRAPHS overrides enable_cuda_graph at every call site, and
    /// TRACKDUB_CUDA_EP_CUDA_GRAPHS does the same for native CUDA sessions, so a developer who
    /// leaves either set in the shell would flip every test that asserts the option value. These
    /// tests assert the call sites' own choices; the overrides have their own explicit-value tests.
    /// </summary>
    [ModuleInitializer]
    internal static void ClearCudaGraphOverride()
    {
        Environment.SetEnvironmentVariable(OnnxExecutionSessionFactory.CudaGraphsOverrideEnvironmentVariable, null);
        Environment.SetEnvironmentVariable(OnnxExecutionSessionFactory.CudaEpCudaGraphsOverrideEnvironmentVariable, null);
    }
}
