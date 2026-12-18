using Trackdub.Benchmarks.Metrics;

namespace Trackdub.Benchmarks.Tests.Metrics;

public sealed class ChrFMetricTests
{
    [Fact]
    public void Identical_text_scores_one() =>
        Assert.Equal(1d, ChrFMetric.Score("el gato", "el gato"));

    [Fact]
    public void Transposition_scores_one_half() =>
        Assert.Equal(0.5d, ChrFMetric.Score("ab", "ba"), precision: 10);

    [Fact]
    public void Empty_edges_are_defined()
    {
        Assert.Equal(1d, ChrFMetric.Score("", ""));
        Assert.Equal(0d, ChrFMetric.Score("", "a"));
        Assert.Equal(0d, ChrFMetric.Score("a", ""));
    }

    [Fact]
    public void Different_text_scores_below_one()
    {
        double score = ChrFMetric.Score("el gato sat", "el perro sat");
        Assert.InRange(score, 0d, 1d);
        Assert.True(score < 1d);
    }
}
