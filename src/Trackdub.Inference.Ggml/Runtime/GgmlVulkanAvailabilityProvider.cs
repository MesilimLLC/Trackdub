using Trackdub.Domain;
using Trackdub.Inference.Ggml.AudioCpp;
using Trackdub.Inference.Ggml.Whisper;
using Trackdub.Inference.Runtime.Planning;

namespace Trackdub.Inference.Ggml.Runtime;

/// <summary>Merges the readiness of audio.cpp and whisper.cpp into one Vulkan availability.</summary>
public sealed class GgmlVulkanAvailabilityProvider(
    IAudioCppVulkanReadinessProbe? audioCpp = null,
    IWhisperCppVulkanReadinessProbe? whisperCpp = null) : IVulkanAvailabilityProvider
{
    public ExecutionProviderAvailability? Resolve()
    {
        List<ExecutionProviderAvailability> probes = [];
        if (audioCpp is not null)
        {
            probes.Add(audioCpp.Probe());
        }

        if (whisperCpp is not null)
        {
            probes.Add(whisperCpp.Probe());
        }

        if (probes.Count == 0)
        {
            return null;
        }

        ExecutionProviderAvailability[] available = [.. probes.Where(static probe => probe.IsAvailable)];
        string[] engineFamilies = [.. (available.Length > 0 ? available : [.. probes])
            .SelectMany(static probe => probe.EngineFamilies ?? [])
            .Distinct(StringComparer.OrdinalIgnoreCase)];
        return new ExecutionProviderAvailability(
            ExecutionProviderKind.Vulkan,
            available.Length > 0,
            string.Join(" ", probes.Select(static probe => probe.Detail).Where(static detail => !string.IsNullOrWhiteSpace(detail))),
            engineFamilies);
    }
}
