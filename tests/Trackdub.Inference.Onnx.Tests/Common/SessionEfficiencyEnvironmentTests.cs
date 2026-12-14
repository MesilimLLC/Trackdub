namespace Trackdub.Inference.Onnx.Tests.Common;

public sealed class SessionEfficiencyEnvironmentTests
{
    [Theory]
    [InlineData(null, false)]
    [InlineData("", false)]
    [InlineData("0", false)]
    [InlineData("1", true)]
    [InlineData("true", false)]   // strictly "1", matching TRACKDUB_RESIDENT_WARMUP=0 convention
    public void IsDisableCpuMemArenaEnabled_accepts_only_exact_1(string? value, bool expected)
    {
        Assert.Equal(expected, Trackdub.Inference.Onnx.Common.SessionEfficiencyEnvironment
            .IsDisableCpuMemArenaEnabled(value));
    }

    [Theory]
    [InlineData(true, "1", false)]
    [InlineData(false, "0", true)]
    [InlineData(null, "1", true)]
    [InlineData(null, "0", false)]
    [InlineData(null, null, false)]
    public void Saved_cpu_arena_preference_precedes_environment(
        bool? preference,
        string? environmentValue,
        bool expectedDisable)
    {
        Assert.Equal(
            expectedDisable,
            Trackdub.Inference.Onnx.Common.SessionEfficiencyEnvironment
                .ResolveDisableCpuMemArena(preference, environmentValue));
    }
}
