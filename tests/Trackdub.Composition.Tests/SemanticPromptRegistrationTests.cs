using Microsoft.Extensions.DependencyInjection;
using Trackdub.Application.SemanticPrompts;

namespace Trackdub.Composition.Tests;

public sealed class SemanticPromptRegistrationTests
{
    [Fact]
    public void SharedSemanticPromptHandoffIsProjectScoped()
    {
        var services = new ServiceCollection();
        services.AddTrackdub();
        var registration = Assert.Single(services, descriptor => descriptor.ServiceType == typeof(SemanticSamPromptService));
        Assert.Equal(ServiceLifetime.Scoped, registration.Lifetime);
    }
    [Fact]
    public void AudioEventTaggerIsProjectScopedAndNative()
    {
        var services = new ServiceCollection();
        services.AddTrackdub();
        var registration = Assert.Single(services,
            descriptor => descriptor.ServiceType == typeof(Trackdub.Contracts.SemanticPrompts.IAudioEventTagger));
        Assert.Equal(ServiceLifetime.Scoped, registration.Lifetime);
        Assert.Equal(typeof(Trackdub.Inference.Onnx.Ced.CedAudioTagger), registration.ImplementationType);
    }


}
