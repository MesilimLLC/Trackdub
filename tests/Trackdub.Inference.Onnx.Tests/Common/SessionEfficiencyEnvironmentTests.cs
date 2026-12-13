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
    [InlineData(false, null, true)]
    [InlineData(false, "0", true)]
    [InlineData(true, "1", false)]
    [InlineData(null, "1", true)]
    [InlineData(null, null, false)]
    public void ResolveDisableCpuMemArena_saved_preference_beats_environment(bool? enableArena, string? env, bool disabled) =>
        Assert.Equal(
            disabled,
            Trackdub.Inference.Onnx.Common.SessionEfficiencyEnvironment.ResolveDisableCpuMemArena(enableArena, env));
}
