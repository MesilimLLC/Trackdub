using Microsoft.Extensions.DependencyInjection;
using Trackdub.Contracts.Pipeline;
using Trackdub.Domain;
using Trackdub.Inference.Runtime.Routing;
using Trackdub.Inference.Ggml.Runtime;
using Trackdub.Inference.Ggml.Whisper;
using Trackdub.Inference.Runtime.Planning;

namespace Trackdub.Composition.Tests.Runtime;

/// <summary>Resolves the GGML planner, probe, smoke and ASR adapter registrations through the real composition root.</summary>
public sealed class GgmlRuntimeCompositionTests
{
    [Fact]
    public void CompositionRoot_ResolvesWhisperCppPlannerProbeSmokeTesterAndAdapter()
    {
        var services = new ServiceCollection();
        services.AddTrackdub();
        using ServiceProvider provider = services.BuildServiceProvider(
            new ServiceProviderOptions { ValidateOnBuild = true, ValidateScopes = true });

        Assert.IsType<CompositeRuntimePlanner>(provider.GetRequiredService<IRuntimePlanner>());
        Assert.Single(
            provider.GetServices<IRuntimeBackendPlanContributor>(),
            contributor => contributor is GgmlRuntimePlanContributor);
        Assert.NotNull(provider.GetRequiredService<IWhisperCppVulkanReadinessProbe>());
        Assert.NotNull(provider.GetRequiredService<IWhisperCppRuntime>());
        Assert.IsType<WhisperCppSmokeTester>(provider.GetRequiredService<IExecutionProviderSmokeTester>());

        using IServiceScope scope = provider.CreateScope();
        Assert.Single(
            scope.ServiceProvider.GetServices<IAudioTranscriptionEngineAdapter>(),
            adapter => adapter is WhisperCppAudioTranscriptionEngine);
    }

    [Fact]
    public void RuntimePolicyRegistry_AddsWhisperCppAsAnExplicitVulkanOnlyAsrFamily()
    {
        var services = new ServiceCollection();
        services.AddTrackdub();
        using ServiceProvider provider = services.BuildServiceProvider(
            new ServiceProviderOptions { ValidateOnBuild = true, ValidateScopes = true });

        RuntimePolicyRegistry registry = provider.GetRequiredService<RuntimePolicyRegistry>();
        StageRuntimeRequirements asr = registry.StageRequirements[RuntimeStage.Asr];

        Assert.Contains("whisper-cpp", asr.AllowedEngineFamilies ?? [], StringComparer.OrdinalIgnoreCase);
        Assert.NotNull(asr.AllowedProvidersByEngineFamily);
        Assert.True(asr.AllowedProvidersByEngineFamily.TryGetValue("whisper-cpp", out IReadOnlyList<ExecutionProviderKind>? providers));
        Assert.Equal([ExecutionProviderKind.Vulkan], providers);
        Assert.DoesNotContain(ExecutionProviderKind.Vulkan, asr.AllowedProvidersThisMilestone);
    }
}
