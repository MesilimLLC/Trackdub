namespace Trackdub.Inference.Runtime.Planning;

/// <summary>Reports whether any installed native runtime can use Vulkan here, and for which engine families.</summary>
public interface IVulkanAvailabilityProvider
{
    /// <summary>Null when no runtime was composed to ask.</summary>
    ExecutionProviderAvailability? Resolve();
}
