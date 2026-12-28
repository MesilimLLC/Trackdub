using Microsoft.Extensions.DependencyInjection;
using Trackdub.Composition;
using Trackdub.Contracts;
using Trackdub.Contracts.Pipeline;
using Trackdub.Inference.OpenVino;
using Trackdub.Inference.Runtime.Routing;

namespace Trackdub.Composition.Tests;

public sealed class NativeOpenVinoAdapterRegistrationTests
{
    [Fact]
    public void AddTrackdub_registers_native_openvino_whisper_adapter()
    {
        var services = new ServiceCollection();
        services.AddTrackdub();

        using ServiceProvider provider = services.BuildServiceProvider(new ServiceProviderOptions
        {
            ValidateOnBuild = true,
            ValidateScopes = true
        });
        using IServiceScope scope = provider.CreateScope();

        Assert.NotNull(scope.ServiceProvider.GetRequiredService<IAudioSegmentExtractor>());
        IAudioTranscriptionEngineAdapter adapter = Assert.Single(
            scope.ServiceProvider.GetServices<IAudioTranscriptionEngineAdapter>(),
            static candidate => candidate is OpenVinoWhisperEngine);

        Assert.Equal(OpenVinoRuntimePlanContributor.WhisperFamily, adapter.EngineFamily);
    }
}
