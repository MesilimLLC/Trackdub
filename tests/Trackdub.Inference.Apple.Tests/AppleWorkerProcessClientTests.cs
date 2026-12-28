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
    public async Task Session_AcquireEngineVariantAsync_RejectsMissingLocale(string? locale)
    {
        var client = new AppleWorkerProcessClient(static () => null);
        await using IAppleWorkerSession session = client.CreateSession();

        await Assert.ThrowsAnyAsync<ArgumentException>(() =>
            session.AcquireEngineVariantAsync("speech-analyzer", locale!, cancellationToken: TestContext.Current.CancellationToken));
    }
}
