using System.Runtime.InteropServices;
using Microsoft.ML.OnnxRuntime;
using Trackdub.Domain;
using Trackdub.Inference.Onnx.ExecutionProviders.Mac;
using Trackdub.Inference.Runtime.ModelManifest;
using Trackdub.Inference.Runtime.Planning;
using Trackdub.Inference.Runtime.TensorRtRtx;

namespace Trackdub.Inference.Onnx.Runtime.Planning;

public sealed class OnnxRuntimeProviderPolicyContributor : IRuntimeProviderPolicyContributor
{
    public const string OnnxBackendId = "onnx";
    private const string KokoroCudaRule = "Kokoro Blackwell Windows CUDA requires the verified FP32 default export; FP16 returned silent speech on RTX 5070.";
    private const string PhiGpuRule = "Phi GenAI takes Windows CUDA only with its gpu-int4 export";

    public static OnnxRuntimeProviderPolicyContributor Instance { get; } = new();

    public string BackendId => OnnxBackendId;

    public int Priority => 100;

    public IReadOnlyList<ExecutionProviderKind> DefaultProviderOrder { get; } =
    [
        ExecutionProviderKind.TensorRTRtx,
        ExecutionProviderKind.AmdGpu,
        ExecutionProviderKind.OpenVinoCatalog,
        ExecutionProviderKind.Qnn,
        ExecutionProviderKind.VitisAi,
        ExecutionProviderKind.TensorRt,
        ExecutionProviderKind.Cuda,
        ExecutionProviderKind.Migraphx,
        ExecutionProviderKind.OpenVino,
        ExecutionProviderKind.CoreMl,
        ExecutionProviderKind.DirectMl,
        ExecutionProviderKind.Dnnl,
        ExecutionProviderKind.Cpu
    ];

    public IReadOnlyList<ExecutionProviderKind> SupportedProviders { get; } =
    [
        ExecutionProviderKind.TensorRTRtx,
        ExecutionProviderKind.AmdGpu,
        ExecutionProviderKind.OpenVinoCatalog,
        ExecutionProviderKind.Qnn,
        ExecutionProviderKind.VitisAi,
        ExecutionProviderKind.TensorRt,
        ExecutionProviderKind.Cuda,
        ExecutionProviderKind.Migraphx,
        ExecutionProviderKind.OpenVino,
        ExecutionProviderKind.CoreMl,
        ExecutionProviderKind.DirectMl,
        ExecutionProviderKind.Dnnl,
        ExecutionProviderKind.Cpu,
        ExecutionProviderKind.Vulkan
    ];

    public bool? IsAutomaticProviderForPlatform(ExecutionProviderKind provider, bool isWindows) =>
        provider switch
        {
            ExecutionProviderKind.AmdGpu => isWindows,
            ExecutionProviderKind.Migraphx => !isWindows,
            _ => true,
        };

    public bool IsHostFatalPairing(string? engineFamily, ExecutionProviderKind provider, bool isWindows) =>
        isWindows &&
        provider is ExecutionProviderKind.Cuda &&
        string.Equals(engineFamily, "whisper-genai", StringComparison.OrdinalIgnoreCase);

    public bool IsWindowsMlPolicyDependent(ExecutionProviderKind provider) =>
        provider is ExecutionProviderKind.Qnn
            or ExecutionProviderKind.VitisAi
            or ExecutionProviderKind.OpenVinoCatalog
            or ExecutionProviderKind.Migraphx
            or ExecutionProviderKind.AmdGpu;

    public bool UsesLocalGraphForWindowsRtx(string? modelId, ExecutionProviderKind provider) =>
        provider == ExecutionProviderKind.TensorRTRtx &&
        (string.Equals(modelId, "tonythethompson/qwen3-asr-0.6b-onnx", StringComparison.OrdinalIgnoreCase) ||
         string.Equals(modelId, "cgus/diar_streaming_sortformer_4spk-v2.1-onnx", StringComparison.OrdinalIgnoreCase));

    public string? GetTensorRtRtxIdentity(ExecutionProviderKind provider) =>
        provider is ExecutionProviderKind.TensorRTRtx
            ? TensorRtRtxProviderConstants.ActiveFingerprintVersion
            : TensorRtRtxProviderConstants.BundledFingerprintVersion;

    public string? GetRequiredVariantAliasForProvider(
        BundledModelManifestEntry entry,
        ExecutionProviderKind provider,
        HardwareProfile hardwareProfile) =>
        RequiresKokoroFp32Export(entry, provider, hardwareProfile) ? "default" :
        RequiresPhiGpuExport(entry, provider, hardwareProfile) ? "gpu-int4" : null;

    public RuntimePlanFallback? DescribeProviderExportSkip(
        BundledModelManifestEntry entry,
        ExecutionProviderKind provider,
        HardwareProfile hardwareProfile,
        string? requestedVariantAlias,
        RuntimePlanFallback? cacheFailure)
    {
        if (RequiresKokoroFp32Export(entry, provider, hardwareProfile))
        {
            string? requestedKokoroVariant = requestedVariantAlias?.Trim();
            if (!string.IsNullOrEmpty(requestedKokoroVariant) &&
                !requestedKokoroVariant.Equals("default", StringComparison.OrdinalIgnoreCase))
            {
                return new RuntimePlanFallback(RuntimePlanFallbackCode.NoCompatibleVariant,
                    $"{KokoroCudaRule} Variant '{requestedKokoroVariant}' was requested.");
            }

            return cacheFailure is null ? null : new RuntimePlanFallback(cacheFailure.Code,
                $"{KokoroCudaRule} {cacheFailure.Detail}");
        }

        if (!RequiresPhiGpuExport(entry, provider, hardwareProfile))
        {
            return null;
        }

        string? requested = requestedVariantAlias?.Trim();
        if (!string.IsNullOrEmpty(requested) && !requested.Equals("gpu-int4", StringComparison.OrdinalIgnoreCase))
        {
            return new RuntimePlanFallback(
                RuntimePlanFallbackCode.NoCompatibleVariant,
                $"{PhiGpuRule}; variant '{requested}' was requested.");
        }

        if (!entry.Variants.Any(variant => variant.Alias.Equals("gpu-int4", StringComparison.OrdinalIgnoreCase)))
        {
            return new RuntimePlanFallback(
                RuntimePlanFallbackCode.NoCompatibleVariant,
                $"{PhiGpuRule}, which '{entry.ModelId}' does not have.");
        }

        return new RuntimePlanFallback(
            cacheFailure?.Code ?? RuntimePlanFallbackCode.ModelNotCached,
            $"{PhiGpuRule}, which is not ready in the model cache. {cacheFailure?.Detail}".TrimEnd());
    }

    public RuntimeProviderGuardDecision? EvaluateRuntimeProviderGuard(RuntimeProviderGuardContext context)
    {
        ArgumentNullException.ThrowIfNull(context);
        if (context.Provider is not ExecutionProviderKind.CoreMl)
        {
            return null;
        }

        CoreMLFlags flags = CoreMlExecutionProviderOptions.BuildFlags(
            isAppleSilicon: context.IsAppleSilicon,
            supportsMlProgram: context.IsMacOs && context.OsMajorVersion >= 12,
            computeUnits: context.ComputeUnitsOverride ?? Environment.GetEnvironmentVariable(CoreMlExecutionProviderOptions.ComputeUnitsEnvironmentVariable));

        if (!CoreMlExecutionProviderOptions.IsWhisperDefaultCoreMlUnsafe(
                context.EngineFamily,
                context.IsMacOs,
                context.IsAppleSilicon,
                context.OsMajorVersion,
                flags))
        {
            return null;
        }

        if (context.RequirePreferredExecutionProvider)
        {
            return new RuntimeProviderGuardDecision(
                SelectedProvider: ExecutionProviderKind.CoreMl,
                RequestedProviderOverride: null,
                FallbackDetail: null,
                ThrowNotSupported: true,
                RefusalMessage: CoreMlExecutionProviderOptions.WhisperDefaultCoreMlUnsafeMessage);
        }

        return new RuntimeProviderGuardDecision(
            SelectedProvider: ExecutionProviderKind.Cpu,
            RequestedProviderOverride: ProviderNames.FormatProviderLabel(ExecutionProviderKind.CoreMl),
            FallbackDetail: CoreMlExecutionProviderOptions.WhisperDefaultCoreMlUnsafeMessage);
    }

    public bool MatchesVariantProviderToken(string normalizedToken, ExecutionProviderKind provider) =>
        normalizedToken switch
        {
            "openvino" or "openvino-catalog" => provider is ExecutionProviderKind.OpenVinoCatalog or ExecutionProviderKind.OpenVino,
            _ => false
        };

    public bool IsExpectedRuntimeTokenCompatible(string normalizedToken, ExecutionProviderKind provider) =>
        normalizedToken switch
        {
            "onnxruntime-cpu" => provider is ExecutionProviderKind.Cpu,
            "onnxruntime-dnnl" => provider is ExecutionProviderKind.Dnnl,
            "onnxruntime-directml" => provider is ExecutionProviderKind.DirectMl,
            "windows-ml" => provider is ExecutionProviderKind.DirectMl or ExecutionProviderKind.Migraphx
                or ExecutionProviderKind.Qnn or ExecutionProviderKind.OpenVinoCatalog or ExecutionProviderKind.VitisAi or ExecutionProviderKind.AmdGpu,
            "onnxruntime-cuda" or "python-cuda" => provider is ExecutionProviderKind.Cuda,
            "onnxruntime-tensorrt" => provider is ExecutionProviderKind.TensorRt,
            "tensorrt-rtx" or "trt-rtx" => provider is ExecutionProviderKind.TensorRTRtx,
            "onnxruntime-migraphx" => provider is ExecutionProviderKind.Migraphx,
            "onnxruntime-coreml" or "coreml" => provider is ExecutionProviderKind.CoreMl,
            "audiocpp-vulkan" => provider is ExecutionProviderKind.Vulkan,
            _ => false
        };

    public bool IsRecognizedExpectedRuntimeToken(string normalizedToken) =>
        normalizedToken is
            "onnxruntime-cpu" or
            "onnxruntime-dnnl" or
            "onnxruntime-directml" or
            "windows-ml" or
            "onnxruntime-cuda" or
            "python-cuda" or
            "onnxruntime-tensorrt" or
            "tensorrt-rtx" or
            "trt-rtx" or
            "onnxruntime-migraphx" or
            "onnxruntime-coreml" or
            "coreml" or
            "audiocpp-vulkan";

    public IReadOnlyList<ExecutionProviderKind> GetMacDeviceSupportedProviders(DeviceKind deviceKind) =>
        deviceKind switch
        {
            DeviceKind.IntegratedGpu or DeviceKind.DiscreteGpu => [ExecutionProviderKind.CoreMl],
            DeviceKind.Cpu => RuntimeInformation.ProcessArchitecture == Architecture.X64 && Dnnl.DnnlOrtProbe.IsProviderListed()
                ? [ExecutionProviderKind.Cpu, ExecutionProviderKind.Dnnl]
                : [ExecutionProviderKind.Cpu],
            _ => []
        };

    private static bool RequiresKokoroFp32Export(
        BundledModelManifestEntry entry,
        ExecutionProviderKind provider,
        HardwareProfile hardwareProfile) =>
        provider == ExecutionProviderKind.Cuda &&
        hardwareProfile.OperatingSystem.Equals("windows", StringComparison.OrdinalIgnoreCase) &&
        (hardwareProfile.NvidiaGpuArchitecture == NvidiaGpuArchitectureBucket.Unknown
            ? NvidiaGpuArchitectureClassifier.ClassifyFromGpuDescription(hardwareProfile.GpuDescription)
            : hardwareProfile.NvidiaGpuArchitecture) == NvidiaGpuArchitectureBucket.Blackwell &&
        entry.ModelId.Equals("onnx-community/Kokoro-82M-v1.0-ONNX", StringComparison.OrdinalIgnoreCase) &&
        entry.EngineFamily.Equals("kokoro", StringComparison.OrdinalIgnoreCase);

    private static bool RequiresPhiGpuExport(
        BundledModelManifestEntry entry,
        ExecutionProviderKind provider,
        HardwareProfile hardwareProfile) =>
        provider == ExecutionProviderKind.Cuda &&
        hardwareProfile.OperatingSystem.Equals("windows", StringComparison.OrdinalIgnoreCase) &&
        entry.EngineFamily.Equals("phi-genai", StringComparison.OrdinalIgnoreCase);
}
