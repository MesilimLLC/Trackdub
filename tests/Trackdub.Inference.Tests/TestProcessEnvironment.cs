using System.Runtime.CompilerServices;
using Trackdub.Contracts.Diagnostics;
using Trackdub.Inference.Ggml.Runtime;
using Trackdub.Inference.Onnx;
using Trackdub.Inference.Onnx.Runtime.Planning;

namespace Trackdub.Inference.Tests;

internal static class TestProcessEnvironment
{
    /// <summary>
    /// TensorRT-RTX environment overrides replace caller options during option construction, so a
    /// developer who leaves them set in the shell would make option tests environment-dependent.
    /// Also ensures the ONNX runtime policy contributors are registered in
    /// <see cref="Trackdub.Inference.Runtime.Planning.RuntimePolicyRegistry.Default"/> before any
    /// pure-Trackdub.Inference test runs.
    /// </summary>
    [ModuleInitializer]
    internal static void ClearTensorRtRtxOverrides()
    {
        OnnxRuntimePolicyRegistration.EnsureRegistered();
        GgmlRuntimePolicyRegistration.EnsureRegistered();
        Environment.SetEnvironmentVariable(OnnxExecutionSessionFactory.CudaGraphsOverrideEnvironmentVariable, null);
        Environment.SetEnvironmentVariable(TrackdubEnvironmentVariables.TensorRtRtxWeightStreaming, null);
        Environment.SetEnvironmentVariable(TrackdubEnvironmentVariables.TensorRtRtxPersistentContextMemory, null);
        Environment.SetEnvironmentVariable(TrackdubEnvironmentVariables.TensorRtRtxMaxWorkspaceMb, null);
    }
}
