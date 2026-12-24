using Trackdub.Inference.Runtime.Planning;

namespace Trackdub.Inference.Tests;

public sealed class PipelineDeviceExclusionProviderTests
{
    [Fact]
    public async Task ConcurrentRuns_KeepExclusionsIsolated()
    {
        var provider = new PipelineDeviceExclusionProvider();
        using var ready = new CountdownEvent(2);
        using var release = new ManualResetEventSlim();

        Task first = Task.Run(() => ExerciseRunAsync(1));
        Task second = Task.Run(() => ExerciseRunAsync(2));

        bool bothRunsStarted = ready.Wait(TimeSpan.FromSeconds(5));
        release.Set();
        Assert.True(bothRunsStarted);
        await Task.WhenAll(first, second);

        async Task ExerciseRunAsync(int deviceIndex)
        {
            DeviceExclusionSet exclusions = provider.BeginRun();
            try
            {
                exclusions.MarkFailed(deviceIndex, "test");
                ready.Signal();
                release.Wait();
                Assert.True(provider.CurrentExclusions!.IsExcluded(deviceIndex));
                Assert.False(provider.CurrentExclusions.IsExcluded(deviceIndex == 1 ? 2 : 1));
                await Task.Yield();
                Assert.Same(exclusions, provider.CurrentExclusions);
            }
            finally
            {
                provider.EndRun();
            }
        }
    }

    [Fact]
    public void NestedRuns_RestoreParentExclusions()
    {
        var provider = new PipelineDeviceExclusionProvider();
        DeviceExclusionSet parent = provider.BeginRun();
        parent.MarkFailed(1, "parent");

        DeviceExclusionSet child = provider.BeginRun();
        child.MarkFailed(2, "child");
        Assert.Same(child, provider.CurrentExclusions);

        provider.EndRun();

        Assert.Same(parent, provider.CurrentExclusions);
        Assert.True(parent.IsExcluded(1));
        provider.EndRun();
        Assert.Null(provider.CurrentExclusions);
    }
}
