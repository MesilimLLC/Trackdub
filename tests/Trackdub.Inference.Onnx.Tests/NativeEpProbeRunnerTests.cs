using System.Diagnostics;
using Trackdub.Inference.Onnx.NativeCudaTensorRt;

namespace Trackdub.Inference.Onnx.Tests;

public sealed class NativeEpProbeRunnerTests
{
    // A probe that outlives the worker can hold a CUDA context while a replacement worker starts.
    [Fact]
    public void Probe_process_is_tied_to_the_lifetime_of_its_parent()
    {
        ProcessStartInfo startInfo = NativeEpProbeRunner.CreateStartInfo("worker", NativeGpuProbeKind.Cuda);

        Assert.True(startInfo.KillOnParentExit);
    }

    // A future timestamp must not keep a stale entry fresh after a clock rollback.
    [Fact]
    public void Cache_entry_with_a_future_timestamp_is_not_fresh()
    {
        var entry = new ProbeCacheEntry("fingerprint", true, [], "detail")
        {
            TimestampUtc = DateTimeOffset.UtcNow.AddDays(1),
        };

        Assert.False(entry.IsFresh());
    }

    [Fact]
    public void Cache_entry_with_missing_prepend_directory_is_not_usable()
    {
        var entry = new ProbeCacheEntry(
            "fingerprint",
            true,
            [Path.Join(Path.GetTempPath(), Guid.NewGuid().ToString())],
            "detail");

        Assert.False(entry.PrependDirectoriesExist());
    }

    [Fact]
    public void Cache_entry_with_existing_prepend_directory_is_usable()
    {
        var entry = new ProbeCacheEntry("fingerprint", true, [Path.GetTempPath()], "detail");

        Assert.True(entry.PrependDirectoriesExist());
    }

    // A corrupt cache that deserializes an explicit null Prepend must read as a miss, not throw.
    [Fact]
    public void Cache_entry_with_null_prepend_is_not_usable()
    {
        var entry = new ProbeCacheEntry { Prepend = null! };

        Assert.False(entry.PrependDirectoriesExist());
    }
}
