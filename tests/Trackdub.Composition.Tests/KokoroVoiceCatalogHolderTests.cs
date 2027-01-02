using Trackdub.Composition.Tts;
using Trackdub.Contracts.Pipeline;
using Trackdub.Inference.Onnx;

namespace Trackdub.Composition.Tests;

public sealed class KokoroVoiceCatalogHolderTests
{
    [Fact]
    public void Current_returns_known_available_catalog_before_initialization()
    {
        var holder = new KokoroVoiceCatalogHolder(
            new BenchmarkModelPathResolver(manifestRegistry: null, modelCacheDirectory: null),
            new NoopLogger());

        IVoiceCatalog catalog = holder.Current;

        Assert.NotEmpty(catalog.GetVoices());
        Assert.True(catalog.TryGetVoice("af_heart", out _));
    }

    [Fact]
    public async Task InitializeAsync_publishes_catalog_and_is_idempotent_under_concurrency()
    {
        var holder = new KokoroVoiceCatalogHolder(
            new BenchmarkModelPathResolver(manifestRegistry: null, modelCacheDirectory: null),
            new NoopLogger());

        Task[] initializers = Enumerable.Range(0, 8)
            .Select(_ => Task.Run(
                () => holder.InitializeAsync(TestContext.Current.CancellationToken),
                TestContext.Current.CancellationToken))
            .ToArray();
        Task[] readers = Enumerable.Range(0, 8)
            .Select(_ => Task.Run(
                () => Assert.NotNull(holder.Current),
                TestContext.Current.CancellationToken))
            .ToArray();

        await Task.WhenAll(initializers.Concat(readers));

        IVoiceCatalog published = holder.Current;
        Assert.NotNull(published);

        await holder.InitializeAsync(TestContext.Current.CancellationToken);

        Assert.Same(published, holder.Current);
    }

    [Fact]
    public async Task InitializeAsync_with_absent_model_publishes_empty_catalog()
    {
        // No Kokoro model is discoverable in this test host: the honest published
        // state is no voices, not the known-available list (which would advertise
        // voices that cannot be synthesized). The pre-initialization Current stays
        // the known-available listing. An isolated Apple cache keeps host FluidAudio
        // voice packs from leaking into this assertion.
        string emptyAppleCache = Path.Join(Path.GetTempPath(), $"trackdub-kokoro-empty-{Guid.NewGuid():N}");
        Directory.CreateDirectory(emptyAppleCache);
        try
        {
            var holder = new KokoroVoiceCatalogHolder(
                new BenchmarkModelPathResolver(manifestRegistry: null, modelCacheDirectory: null),
                new NoopLogger(),
                emptyAppleCache);

            await holder.InitializeAsync(TestContext.Current.CancellationToken);

            Assert.Empty(holder.Current.GetVoices());
        }
        finally
        {
            Directory.Delete(emptyAppleCache, recursive: true);
        }
    }

    [Fact]
    public async Task InitializeAsync_publishes_apple_kokoro_voices_when_onnx_model_is_absent()
    {
        string appleCache = Path.Join(Path.GetTempPath(), $"trackdub-kokoro-apple-{Guid.NewGuid():N}");
        string voicesDirectory = Path.Join(appleCache, "kokoro-82m-coreml", "en", "voices");
        Directory.CreateDirectory(voicesDirectory);
        await File.WriteAllBytesAsync(Path.Join(voicesDirectory, "af_heart.bin"), [1, 2, 3], TestContext.Current.CancellationToken);
        await File.WriteAllBytesAsync(Path.Join(voicesDirectory, "ef_dora.bin"), [4, 5, 6], TestContext.Current.CancellationToken);
        await File.WriteAllBytesAsync(Path.Join(appleCache, "weight.bin"), [7], TestContext.Current.CancellationToken);
        try
        {
            var holder = new KokoroVoiceCatalogHolder(
                new BenchmarkModelPathResolver(manifestRegistry: null, modelCacheDirectory: null),
                new NoopLogger(),
                appleCache);

            await holder.InitializeAsync(TestContext.Current.CancellationToken);

            Assert.True(holder.Current.TryGetVoice("af_heart", out VoiceCatalogEntry? english));
            Assert.Equal("en-us", english!.LanguageCode);
            Assert.True(holder.Current.TryGetVoice("ef_dora", out VoiceCatalogEntry? spanish));
            Assert.Equal("es", spanish!.LanguageCode);
            Assert.False(holder.Current.TryGetVoice("weight", out _));
        }
        finally
        {
            Directory.Delete(appleCache, recursive: true);
        }
    }

    private sealed class NoopLogger : IApplicationLogger
    {
        public void LogDebug(string message) { }

        public void LogInformation(string message) { }

        public void LogWarning(string message, Exception? exception = null) { }

        public void LogError(string message, Exception? exception = null) { }
    }
}
