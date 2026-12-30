using System.Runtime.CompilerServices;
using Trackdub.Inference.Runtime.Planning;

namespace Trackdub.Inference.Ggml.Runtime;

public static class GgmlRuntimePolicyRegistration
{
#pragma warning disable CA2255 // Registers GGML policy contributors with RuntimePolicyRegistry.Default when Trackdub.Inference.Ggml loads.
    [ModuleInitializer]
#pragma warning restore CA2255
    internal static void InitializeModule() => EnsureRegistered();

    public static void EnsureRegistered()
    {
        RuntimePolicyRegistry.RegisterDefaultProviderContributor(GgmlRuntimeProviderPolicyContributor.Instance);
        RuntimePolicyRegistry.RegisterDefaultEngineFamilyContributor(GgmlEngineFamilyPolicyContributor.Instance);
    }
}
