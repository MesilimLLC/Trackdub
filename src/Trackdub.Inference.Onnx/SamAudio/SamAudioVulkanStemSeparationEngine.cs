using Trackdub.Contracts.ApplicationContracts;
using Trackdub.Inference.Onnx.AudioCpp;
using Trackdub.Inference.Runtime.Planning;

namespace Trackdub.Inference.Onnx.SamAudio;

/// <summary>
/// SAM-Audio separation on a Vulkan GPU through audio.cpp, for GPUs the ONNX lane does not support. Unlike the ONNX
/// lane, audio.cpp does not embed the model's output watermark.
/// </summary>
public sealed class SamAudioVulkanStemSeparationEngine : SamAudioStemSeparationEngineBase
{
    public const string EngineFamilyName = "sam-audio-vulkan";

    private static readonly SamAudioLane VulkanLane = new(EngineFamilyName, "audiocpp", "SAM-Audio Vulkan");

    /// <param name="managedLibraryDirectory">Component directory the audio.cpp library is installed in.</param>
    public SamAudioVulkanStemSeparationEngine(
        string managedLibraryDirectory,
        IRuntimePlanner runtimePlanner,
        IRuntimePlanningPreferences? runtimePlanningPreferences = null)
        : base(
            VulkanLane,
            new SamAudioVulkanSeparator(new SamAudioCppRuntime(AudioCppLibraryLocator.FromEnvironment(managedLibraryDirectory))),
            runtimePlanner,
            runtimePlanningPreferences)
    {
    }

    internal SamAudioVulkanStemSeparationEngine(ISamAudioSeparator separator)
        : base(VulkanLane, separator, runtimePlanner: null, runtimePlanningPreferences: null)
    {
    }
}
