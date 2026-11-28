using System.Runtime.CompilerServices;
using BenchmarkDotNet.Attributes;

namespace Trackdub.Benchmarks.Micro;

/// <summary>
/// Compares compiler-generated async machinery with runtime-native async. Run once normally and
/// once with -p:Features=runtime-async=on, keeping the benchmark source and host unchanged.
/// </summary>
[BenchmarkCategory("RuntimeAsync")]
[MemoryDiagnoser]
public class RuntimeAsyncBenchmarks
{
    private const int CompletedIterations = 64;
    private const int CompletedIteratorIterations = 32;
    private const int SuspendedIterations = 32;
    private const int YieldingIterations = 8;

    [Benchmark]
    public Task<int> CompletedTaskChain() =>
        RunTaskChainAsync<CompletedTaskStep>(CompletedIterations);

    [Benchmark]
    public Task<int> CompletedValueTaskChain() =>
        RunValueTaskChainAsync<CompletedValueTaskStep>(CompletedIterations);

    [Benchmark]
    public Task<int> SynchronousContinuationTaskChain() =>
        RunSuspendedTaskChainAsync<InlineSignalStep, InlineSignal>();

    [Benchmark]
    public Task<int> TaskCompletionSourceTaskChain() =>
        RunSuspendedTaskChainAsync<TaskCompletionSourceStep, TaskCompletionSource<int>>();

    [Benchmark]
    public async Task<int> CompletedAsyncIteratorConsumption()
    {
        int sum = 0;
        await foreach (int value in EnumerateCompletedAsync().ConfigureAwait(false))
        {
            sum += value;
        }

        return sum;
    }

    [Benchmark]
    public Task<int> YieldingTaskChain() =>
        RunTaskChainAsync<YieldingTaskStep>(YieldingIterations);

    private static async Task<int> RunTaskChainAsync<TStep>(int iterations)
        where TStep : ITaskStep
    {
        int value = 0;
        for (int index = 0; index < iterations; index++)
        {
            value = await TStep.StepAsync(value).ConfigureAwait(false);
        }

        return value;
    }

    private static async Task<int> RunValueTaskChainAsync<TStep>(int iterations)
        where TStep : IValueTaskStep
    {
        int value = 0;
        for (int index = 0; index < iterations; index++)
        {
            value = await TStep.StepAsync(value).ConfigureAwait(false);
        }

        return value;
    }

    private static async Task<int> RunSuspendedTaskChainAsync<TStep, TSignal>()
        where TStep : ISuspendedStep<TSignal>
    {
        int value = 0;
        for (int index = 0; index < SuspendedIterations; index++)
        {
            TSignal signal = TStep.CreateSignal(value);
            Task<int> step = TStep.StartStepAsync(signal);
            TStep.CompleteSignal(signal, value);
            value = await step.ConfigureAwait(false);
        }

        return value;
    }

    private static async IAsyncEnumerable<int> EnumerateCompletedAsync()
    {
        for (int index = 0; index < CompletedIteratorIterations; index++)
        {
            await Task.CompletedTask.ConfigureAwait(false);
            yield return index;
        }
    }

    private interface ITaskStep
    {
        static abstract Task<int> StepAsync(int value);
    }

    private interface IValueTaskStep
    {
        static abstract ValueTask<int> StepAsync(int value);
    }

    private interface ISuspendedStep<TSignal>
    {
        static abstract TSignal CreateSignal(int value);

        static abstract Task<int> StartStepAsync(TSignal signal);

        static abstract void CompleteSignal(TSignal signal, int value);
    }

    private readonly struct CompletedTaskStep : ITaskStep
    {
        [MethodImpl(MethodImplOptions.NoInlining)]
        public static async Task<int> StepAsync(int value)
        {
            await Task.CompletedTask.ConfigureAwait(false);
            return value + 1;
        }
    }

    private readonly struct CompletedValueTaskStep : IValueTaskStep
    {
        [MethodImpl(MethodImplOptions.NoInlining)]
        public static async ValueTask<int> StepAsync(int value)
        {
            await Task.CompletedTask.ConfigureAwait(false);
            return value + 1;
        }
    }

    private readonly struct YieldingTaskStep : ITaskStep
    {
        [MethodImpl(MethodImplOptions.NoInlining)]
        public static async Task<int> StepAsync(int value)
        {
            await Task.Yield();
            return value + 1;
        }
    }

    private readonly struct InlineSignalStep : ISuspendedStep<InlineSignal>
    {
        public static InlineSignal CreateSignal(int value) => new(value + 1);

        [MethodImpl(MethodImplOptions.NoInlining)]
        public static async Task<int> StartStepAsync(InlineSignal signal)
        {
            int value = await signal;
            return value;
        }

        public static void CompleteSignal(InlineSignal signal, int value) => signal.Complete();
    }

    private readonly struct TaskCompletionSourceStep : ISuspendedStep<TaskCompletionSource<int>>
    {
        public static TaskCompletionSource<int> CreateSignal(int value) => new();

        [MethodImpl(MethodImplOptions.NoInlining)]
        public static async Task<int> StartStepAsync(TaskCompletionSource<int> completion)
        {
            int value = await completion.Task.ConfigureAwait(false);
            return value;
        }

        public static void CompleteSignal(TaskCompletionSource<int> completion, int value) =>
            completion.SetResult(value + 1);
    }

    private sealed class InlineSignal(int result)
    {
        private readonly InlineSignalAwaiter awaiter = new(result);

        public InlineSignalAwaiter GetAwaiter() => awaiter;

        public void Complete() => awaiter.Complete();
    }

    private sealed class InlineSignalAwaiter(int result) : INotifyCompletion
    {
        private Action? continuation;
        private bool completed;

        public bool IsCompleted => completed;

        public void OnCompleted(Action continuation)
        {
            this.continuation = continuation;
            if (completed)
            {
                continuation();
            }
        }

        public int GetResult() => result;

        public void Complete()
        {
            completed = true;
            continuation?.Invoke();
        }
    }
}
