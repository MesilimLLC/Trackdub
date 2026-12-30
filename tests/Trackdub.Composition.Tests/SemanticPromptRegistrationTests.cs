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
    [Fact]
    public void NativeFlorenceAndReviewedPromptServicesAreRegisteredWithoutAutoRouting()
    {
        var services = new ServiceCollection();
        services.AddTrackdub();
        var visual = Assert.Single(services, d => d.ServiceType ==
            typeof(Trackdub.Contracts.SemanticPrompts.IVisualSemanticAnalyzer));
        Assert.Equal(ServiceLifetime.Scoped, visual.Lifetime);
        Assert.Equal(typeof(Trackdub.Inference.Onnx.Florence.FlorenceVisualAnalyzer), visual.ImplementationType);
        var orchestration = Assert.Single(services, d => d.ServiceType == typeof(NativeSemanticSamPromptService));
        Assert.Equal(ServiceLifetime.Scoped, orchestration.Lifetime);
        var decoder = Assert.Single(services, d => d.ServiceType ==
            typeof(Trackdub.Contracts.SemanticPrompts.ISemanticSourceDecoder));
        Assert.Equal(ServiceLifetime.Singleton, decoder.Lifetime);
        Assert.Equal(typeof(Trackdub.Media.Extraction.FfmpegSemanticSourceDecoder), decoder.ImplementationType);
    }
}
