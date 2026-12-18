using Trackdub.Contracts.Pipeline;
using Trackdub.Inference.Onnx.Madlad;

namespace Trackdub.Inference.Onnx.Tests;

public sealed class MadladSegmentDiagnosticsTests
{
    private const string LongSource =
        "Okay, we're gonna come back. Uh gentleman here. Uh do you hear the mic behind you? He's name and affiliation, please.";

    [Fact]
    public void Much_shorter_output_on_a_long_segment_is_flagged()
    {
        Assert.True(MadladSegmentDiagnostics.LooksTruncated(LongSource, "Señor aquí, ¿oyen el micrófono detrás de ustedes?", "<2es>"));
    }

    [Fact]
    public void Output_of_normal_length_is_not_flagged()
    {
        Assert.False(MadladSegmentDiagnostics.LooksTruncated(
            LongSource,
            "Bien, vamos a volver. Señor aquí, ¿oyen el micrófono detrás de ustedes? Su nombre y afiliación, por favor.",
            "<2es>"));
    }

    [Theory]
    [InlineData("to", "a")]
    [InlineData("Thank you.", "Gracias.")]
    public void Short_segments_are_never_flagged(string source, string target) =>
        Assert.False(MadladSegmentDiagnostics.LooksTruncated(source, target, "<2es>"));

    [Fact]
    public void Empty_output_is_not_flagged_because_it_is_reported_elsewhere() =>
        Assert.False(MadladSegmentDiagnostics.LooksTruncated(LongSource, "", "<2es>"));

    [Fact]
    public void Chinese_targets_are_exempt_because_they_are_naturally_shorter() =>
        Assert.False(MadladSegmentDiagnostics.LooksTruncated(LongSource, "好的，我们会回来。", "<2zh>"));

    [Fact]
    public void Truncated_segments_appear_in_the_stage_detail()
    {
        var execution = new MadladExecutionSummary();
        execution.Record(new MadladSegmentExecution("x", Summary()));
        execution.RecordTiming(MadladSegmentDiagnostics.Measure(26, LongSource, "Señor aquí.", "<2es>", TimeSpan.FromMilliseconds(40)));
        execution.RecordTiming(MadladSegmentDiagnostics.Measure(27, "Hola.", "Hello.", "<2es>", TimeSpan.FromMilliseconds(5)));

        string? detail = execution.Summary!.BootstrapDetail;

        Assert.Contains("1 segment(s)", detail);
        Assert.Contains("segment 26", detail);
        Assert.Equal(2, execution.Timings.Count);
    }

    [Fact]
    public void Clean_runs_add_no_detail()
    {
        var execution = new MadladExecutionSummary();
        execution.Record(new MadladSegmentExecution("x", Summary()));
        execution.RecordTiming(MadladSegmentDiagnostics.Measure(0, "Hola.", "Hello.", "<2es>", TimeSpan.Zero));

        Assert.Null(execution.Summary!.BootstrapDetail);
    }

    [Fact]
    public void Format_lists_every_field()
    {
        string line = MadladSegmentDiagnostics.Format(new MadladSegmentTiming(6, 120, 80, 3, 1234.4, false));

        Assert.Equal("madlad-segment index=6 src_chars=120 tgt_chars=80 sentences=3 ms=1234 truncated=False", line);
    }

    private static StageRuntimeExecutionSummary Summary() =>
        new("Cuda", "Cuda", "model-id", "madlad400", "int4-kv", null);
}
