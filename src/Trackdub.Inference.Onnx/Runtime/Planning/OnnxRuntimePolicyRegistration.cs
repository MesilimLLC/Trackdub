using System.Runtime.CompilerServices;
using Trackdub.Inference.Runtime.Planning;

namespace Trackdub.Inference.Onnx.Runtime.Planning;

public static class OnnxRuntimePolicyRegistration
{
#pragma warning disable CA2255 // Registers ONNX policy contributors with RuntimePolicyRegistry.Default when Trackdub.Inference.Onnx loads.
    [ModuleInitializer]
#pragma warning restore CA2255
    internal static void InitializeModule() => EnsureRegistered();

    public static void EnsureRegistered()
    {
        RuntimePolicyRegistry.RegisterDefaultProviderContributor(OnnxRuntimeProviderPolicyContributor.Instance);
        RuntimePolicyRegistry.RegisterDefaultEngineFamilyContributor(OnnxRuntimeEngineFamilyPolicyContributor.Instance);
    }
}
