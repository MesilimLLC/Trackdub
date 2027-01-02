using System.Collections.Concurrent;
using Trackdub.Inference.Onnx.Qwen3Tts;

namespace Trackdub.Inference.Onnx.Tests.Qwen3Tts;

public sealed class Qwen3TtsPooledSessionsTests
{
    // The speech tokenizer is pinned and admission-checked only for ICL requests on a Base
    // bundle that actually ships the graph; speaker-embedding-only cloning and CustomVoice
    // must not pay its CPU-bucket estimate.
    [Theory]
    [InlineData(true, true, true, true)]
    [InlineData(true, false, true, false)]
    [InlineData(true, true, false, false)]
    [InlineData(false, true, true, false)]
    [InlineData(false, false, false, false)]
    public void RequiresSpeechTokenizerPin_only_for_base_icl_requests_with_tokenizer_file(
        bool isBaseModel,
        bool requestCarriesRefText,
        bool speechTokenizerFileExists,
        bool expected)
    {
        Assert.Equal(
            expected,
            Qwen3TtsPooledSessions.RequiresSpeechTokenizerPin(isBaseModel, requestCarriesRefText, speechTokenizerFileExists));
    }

    [Fact]
    public async Task AcquireAllAsync_starts_every_acquirer_before_any_finishes_and_keeps_order()
    {
        CancellationToken cancellationToken = TestContext.Current.CancellationToken;
        const int count = 4;
        var gate = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        var allStarted = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        int started = 0;
        List<Func<Task<int>>> acquirers =
        [
            .. Enumerable.Range(0, count).Select(index => (Func<Task<int>>)(async () =>
            {
                if (Interlocked.Increment(ref started) == count)
                {
                    allStarted.SetResult();
                }

                // Each acquirer blocks here. Loading them one after another would never reach
                // the full count, because the next would not start until this one returned.
                await gate.Task;
                return index * 10;
            })),
        ];

        Task<int[]> run = Qwen3TtsPooledSessions.AcquireAllAsync(acquirers, _ => { });
        await allStarted.Task.WaitAsync(TimeSpan.FromSeconds(10), cancellationToken);
        gate.SetResult();

        int[] result = await run;
        Assert.Equal([0, 10, 20, 30], result);
    }

    [Fact]
    public async Task AcquireAllAsync_does_not_release_anything_when_every_acquirer_succeeds()
    {
        var released = new ConcurrentBag<int>();
        List<Func<Task<int>>> acquirers = [() => Task.FromResult(1), () => Task.FromResult(2)];

        int[] result = await Qwen3TtsPooledSessions.AcquireAllAsync(acquirers, released.Add);

        Assert.Equal([1, 2], result);
        Assert.Empty(released);
    }

    [Fact]
    public async Task AcquireAllAsync_releases_the_successful_results_and_rethrows_when_one_fails()
    {
        var released = new ConcurrentBag<int>();
        List<Func<Task<int>>> acquirers =
        [
            () => Task.FromResult(1),
            () => Task.FromException<int>(new InvalidOperationException("boom")),
            async () =>
            {
                // Finishes after the failure: it must still be released, not leaked.
                await Task.Delay(50);
                return 3;
            },
        ];

        InvalidOperationException error = await Assert.ThrowsAsync<InvalidOperationException>(
            () => Qwen3TtsPooledSessions.AcquireAllAsync(acquirers, released.Add));

        Assert.Equal("boom", error.Message);
        Assert.Equal([1, 3], released.OrderBy(static value => value).ToArray());
    }
}
