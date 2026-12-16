using System.Runtime.CompilerServices;
using Trackdub.Contracts.Diagnostics;
using Trackdub.Inference.Onnx;

namespace Trackdub.Inference.Tests;

internal static class TestProcessEnvironment
{
    /// <summary>
    /// TensorRT-RTX environment overrides replace caller options during option construction, so a
    /// developer who leaves them set in the shell would make option tests environment-dependent.
    /// </summary>
    [ModuleInitializer]
    internal static void ClearTensorRtRtxOverrides()
    {
        Environment.SetEnvironmentVariable(OnnxExecutionSessionFactory.CudaGraphsOverrideEnvironmentVariable, null);
        Environment.SetEnvironmentVariable(TrackdubEnvironmentVariables.TensorRtRtxWeightStreaming, null);
        Environment.SetEnvironmentVariable(TrackdubEnvironmentVariables.TensorRtRtxPersistentContextMemory, null);
        Environment.SetEnvironmentVariable(TrackdubEnvironmentVariables.TensorRtRtxMaxWorkspaceMb, null);
    }
}
