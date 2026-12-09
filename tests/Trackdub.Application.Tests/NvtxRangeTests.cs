using Trackdub.Contracts.Benchmarking;
using Trackdub.Contracts.Diagnostics;

namespace Trackdub.Application.Tests;

public sealed class NvtxRangeTests
{
    [Fact]
    public void Ranges_are_dormant_when_no_profiler_is_attached()
    {
        // NVTX_INJECTION64_PATH is only set for a process launched under a profiler.
        Assert.False(NvtxRange.IsEnabled);
        Assert.StartsWith("disabled", NvtxRange.Status, StringComparison.Ordinal);
    }

    [Fact]
    public void Begin_and_dispose_are_safe_no_ops_when_dormant()
    {
        using (NvtxRange.Begin("stage-warmup:Tts"))
        {
        }

        using (NvtxRange.Begin(string.Empty))
        {
        }
    }

    [Fact]
    public void Phase_timers_still_record_when_no_profiler_is_attached()
    {
        var capture = new BenchmarkPhaseCapture();
        using (BenchmarkPhaseCapture.Activate(capture))
        using (BenchmarkPhaseCapture.Start("session-create:qwen3-tts/talker_decode"))
        {
        }

        Assert.Contains("phase:session-create:qwen3-tts/talker_decode", capture.SnapshotMilliseconds().Keys);
    }
}
