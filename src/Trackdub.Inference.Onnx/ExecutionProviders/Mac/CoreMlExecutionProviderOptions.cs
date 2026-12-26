using System.Runtime.InteropServices;
using Microsoft.ML.OnnxRuntime;

namespace Trackdub.Inference.Onnx.ExecutionProviders.Mac;

/// <summary>
/// Resolves Core ML session flags. Default policy lets Core ML choose the best compute units;
/// ANE-only is an opt-in benchmark policy, not the production default.
/// </summary>
internal static class CoreMlExecutionProviderOptions
{
    internal const string ExecutionProviderName = "CoreMLExecutionProvider";
    internal const string ComputeUnitsEnvironmentVariable =
        Trackdub.Contracts.Diagnostics.TrackdubEnvironmentVariables.CoreMlComputeUnits;

    internal static CoreMLFlags ResolveFlags() =>
        BuildFlags(
            isAppleSilicon: OperatingSystem.IsMacOS()
                && RuntimeInformation.ProcessArchitecture == Architecture.Arm64,
            supportsMlProgram: OperatingSystem.IsMacOSVersionAtLeast(12),
            computeUnits: Environment.GetEnvironmentVariable(ComputeUnitsEnvironmentVariable));

    internal static CoreMLFlags BuildFlags(
        bool isAppleSilicon,
        bool supportsMlProgram,
        string? computeUnits)
    {
        CoreMLFlags flags = CoreMLFlags.COREML_FLAG_USE_NONE;

        if (supportsMlProgram)
        {
            flags |= CoreMLFlags.COREML_FLAG_CREATE_MLPROGRAM;
        }

        if (isAppleSilicon && RequestsAneOnly(computeUnits))
        {
            // ORT maps this to MLComputeUnits.cpuAndNeuralEngine; it is not a literal
            // ANE-only execution guarantee.
            flags |= CoreMLFlags.COREML_FLAG_ONLY_ENABLE_DEVICE_WITH_ANE;
        }

        return flags;
    }

    private static bool RequestsAneOnly(string? computeUnits) =>
        string.Equals(computeUnits, "ane", StringComparison.OrdinalIgnoreCase)
        || string.Equals(computeUnits, "ane-only", StringComparison.OrdinalIgnoreCase)
        || string.Equals(computeUnits, "cpu_and_neural_engine", StringComparison.OrdinalIgnoreCase);
}
