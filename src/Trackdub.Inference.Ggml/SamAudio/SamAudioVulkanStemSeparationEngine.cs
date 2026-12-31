using Trackdub.Contracts.ApplicationContracts;
using Trackdub.Inference.Ggml.AudioCpp;
using Trackdub.Inference.Runtime.Planning;
using Trackdub.Inference.SamAudio;

namespace Trackdub.Inference.Ggml.SamAudio;

/// <summary>
/// SAM-Audio separation on a Vulkan GPU through audio.cpp, for GPUs the ONNX lane does not support. Unlike the ONNX
/// lane, audio.cpp does not embed the model's output watermark.
/// </summary>
public sealed class SamAudioVulkanStemSeparationEngine : SamAudioStemSeparationEngineBase
{
    public const string EngineFamilyName = "sam-audio-vulkan";

    private static readonly SamAudioLane VulkanLane = new(EngineFamilyName, "audiocpp", "SAM-Audio Vulkan");

    internal SamAudioVulkanStemSeparationEngine(
        ISamAudioCppRuntime runtime,
        IRuntimePlanner runtimePlanner,
        IRuntimePlanningPreferences? runtimePlanningPreferences = null)
        : base(
            VulkanLane,
            new SamAudioVulkanSeparator(runtime),
            runtimePlanner,
            runtimePlanningPreferences)
    {
    }

    internal SamAudioVulkanStemSeparationEngine(ISamAudioSeparator separator)
        : base(VulkanLane, separator, runtimePlanner: null, runtimePlanningPreferences: null)
    {
    }
}
