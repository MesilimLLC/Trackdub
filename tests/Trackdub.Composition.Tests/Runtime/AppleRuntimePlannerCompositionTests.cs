using Microsoft.Extensions.DependencyInjection;
using Trackdub.Composition;
using Trackdub.Contracts.ApplicationContracts;
using Trackdub.Inference.Apple;
using Trackdub.Inference.Runtime.Planning;
using Xunit;

namespace Trackdub.Composition.Tests.Runtime;

/// <summary>
/// Resolves the composite planner, Apple contributor, and consumers from the real composition root, so a missing
/// registration (concrete <see cref="RuntimePlanner"/>, optional <see cref="IAppleWorkerClient"/>) fails here.
/// </summary>
public sealed class AppleRuntimePlannerCompositionTests
{
    [Fact]
    public void CompositionRoot_ResolvesCompositePlannerAndAppleContributor()
    {
        var services = new ServiceCollection();
        services.AddTrackdub();
        using ServiceProvider provider = services.BuildServiceProvider(
            new ServiceProviderOptions { ValidateOnBuild = true, ValidateScopes = true });

        Assert.IsType<CompositeRuntimePlanner>(provider.GetRequiredService<IRuntimePlanner>());
        Assert.Single(provider.GetServices<IRuntimeBackendPlanContributor>(), contributor => contributor is AppleNativeRuntimePlanContributor);
        Assert.NotNull(provider.GetRequiredService<RuntimePlanner>());
    }

    [Fact]
    public void RuntimeModelBootstrapService_ResolvesWithTheApplePlannerRegistered()
    {
        var services = new ServiceCollection();
        services.AddTrackdub();
        using ServiceProvider provider = services.BuildServiceProvider(
            new ServiceProviderOptions { ValidateScopes = true });
        using IServiceScope scope = provider.CreateScope();

        Assert.NotNull(scope.ServiceProvider.GetRequiredService<IRuntimeModelBootstrapService>());
    }
}
