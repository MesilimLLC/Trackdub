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
    public void Candidate_only_ngram_orders_do_not_lower_the_score() =>
        Assert.Equal(5d / 7d, ChrFMetric.Score("a", "abc"), precision: 10);

    [Fact]
    public void Whitespace_does_not_participate_in_character_ngrams() =>
        Assert.Equal(1d, ChrFMetric.Score("a b", "ab"));

    [Fact]
    public void Canonically_equivalent_text_scores_one() =>
        Assert.Equal(1d, ChrFMetric.Score("é", "e\u0301"));

    [Fact]
    public void Distinct_supplementary_characters_do_not_share_utf16_ngrams() =>
        Assert.Equal(0d, ChrFMetric.Score("\U00010400", "\U00010401"));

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
