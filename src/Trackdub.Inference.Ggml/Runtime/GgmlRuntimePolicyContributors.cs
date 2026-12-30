using Trackdub.Domain;
using Trackdub.Inference.Ggml.Whisper;
using Trackdub.Inference.Runtime.ModelManifest;
using Trackdub.Inference.Runtime.Planning;

namespace Trackdub.Inference.Ggml.Runtime;

/// <summary>Provider policy owned by the GGML-native backend.</summary>
public sealed class GgmlRuntimeProviderPolicyContributor : IRuntimeProviderPolicyContributor
{
    public const string WhisperCppVulkanExpectedRuntimeToken = ModelExpectedRuntime.WhisperCppVulkan;

    public static GgmlRuntimeProviderPolicyContributor Instance { get; } = new();

    public string BackendId => RuntimeBackendIds.Ggml;

    public int Priority => 200;

    // Vulkan is not a global automatic provider: it enters only through an engine-family allow-list.
    public IReadOnlyList<ExecutionProviderKind> DefaultProviderOrder { get; } = [];

    public IReadOnlyList<ExecutionProviderKind> SupportedProviders { get; } = [ExecutionProviderKind.Vulkan];

    public bool IsExpectedRuntimeTokenCompatible(string normalizedToken, ExecutionProviderKind provider) =>
        normalizedToken == WhisperCppVulkanExpectedRuntimeToken && provider is ExecutionProviderKind.Vulkan;

    public bool IsRecognizedExpectedRuntimeToken(string normalizedToken) =>
        normalizedToken == WhisperCppVulkanExpectedRuntimeToken;
}

/// <summary>Engine-family policy for models executed directly by GGML-family native runtimes.</summary>
public sealed class GgmlEngineFamilyPolicyContributor : IRuntimeEngineFamilyPolicyContributor
{
    public static GgmlEngineFamilyPolicyContributor Instance { get; } = new();

    public string BackendId => RuntimeBackendIds.Ggml;

    public int Priority => 200;

    public IReadOnlyDictionary<RuntimeStage, StageRuntimeRequirements> GetStageRequirements(
        IReadOnlyList<ExecutionProviderKind> defaultProviderOrder) =>
        new Dictionary<RuntimeStage, StageRuntimeRequirements>
        {
            [RuntimeStage.Asr] = new(
                RuntimeStage.Asr,
                ModelTask.Asr,
                [],
                [],
                [],
                [],
                new Dictionary<string, IReadOnlyList<ExecutionProviderKind>>(StringComparer.OrdinalIgnoreCase)
                {
                    [WhisperCppAudioTranscriptionEngine.EngineFamilyName] = [ExecutionProviderKind.Vulkan],
                },
                AllowedEngineFamilies: [WhisperCppAudioTranscriptionEngine.EngineFamilyName]),
        };
}
