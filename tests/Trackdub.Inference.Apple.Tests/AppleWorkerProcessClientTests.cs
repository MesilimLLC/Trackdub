namespace Trackdub.Inference.Apple.Tests;

public sealed class AppleWorkerProcessClientTests
{
    [Theory]
    [InlineData(null)]
    [InlineData("")]
    [InlineData(" ")]
    public async Task Session_AcquireEngineVariantAsync_RejectsMissingEngineFamily(string? engineFamily)
    {
        var client = new AppleWorkerProcessClient(static () => null);
        await using IAppleWorkerSession session = client.CreateSession();

        await Assert.ThrowsAnyAsync<ArgumentException>(() =>
            session.AcquireEngineVariantAsync(engineFamily!, "en-US", cancellationToken: TestContext.Current.CancellationToken));
    }

    [Theory]
    [InlineData(null)]
    [InlineData("")]
    [InlineData(" ")]
    public async Task Client_AcquireEngineVariantAsync_RejectsMissingLocale(string? locale)
    {
        var client = new AppleWorkerProcessClient(static () => null);

        await Assert.ThrowsAnyAsync<ArgumentException>(() =>
            client.AcquireEngineVariantAsync("speech-analyzer", locale!, cancellationToken: TestContext.Current.CancellationToken));
    }

    [Fact]
    public async Task PersistentAcquireEngineVariantAsync_ForwardsBlankLocaleToSenderForFluidAudio()
    {
        AppleWorkerRequest? sentRequest = null;
        AppleWorkerCommandSender send = (request, _, _) =>
        {
            sentRequest = request;
            return Task.FromResult(new AppleWorkerResponse(
                request.Id,
                AppleWorkerConstants.ProtocolVersion,
                AppleWorkerConstants.DefaultWorkerVersion,
                "test",
                true));
        };

        await AppleWorkerCommandFactory.AcquireEngineVariantAsync(
            send,
            AppleWorkerConstants.FluidAudioEngineFamily,
            string.Empty,
            modelVariant: null,
            modelDirectory: null,
            requestedAcceleration: null,
            allowUnquantizedTurbo: false,
            timeoutSeconds: null,
            maxCacheGb: null,
            cancellationToken: TestContext.Current.CancellationToken);

        Assert.NotNull(sentRequest);
        Assert.Equal("acquire", sentRequest.Command);
        Assert.Equal(AppleWorkerConstants.FluidAudioEngineFamily, sentRequest.EngineFamily);
        Assert.Equal(string.Empty, sentRequest.Locale);
    }
}
