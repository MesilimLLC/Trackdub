using Trackdub.Benchmarks.Metrics;

namespace Trackdub.Benchmarks.Tests.Metrics;

public sealed class TextErrorRateTests
{
    [Fact]
    public void WordErrorRate_identical_text_is_zero() =>
        Assert.Equal(0d, TextErrorRate.WordErrorRate("the cat sat", "the cat sat"));

    [Fact]
    public void WordErrorRate_counts_substitutions() =>
        Assert.Equal(1d / 3d, TextErrorRate.WordErrorRate("the cat sat", "the dog sat"), precision: 10);

    [Fact]
    public void WordErrorRate_normalizes_all_whitespace_separators() =>
        Assert.Equal(0d, TextErrorRate.WordErrorRate("hello world", "hello\n\tworld"));

    [Fact]
    public void WordErrorRate_empty_reference_is_defined()
    {
        Assert.Equal(0d, TextErrorRate.WordErrorRate("", ""));
        Assert.Equal(1d, TextErrorRate.WordErrorRate("", "a"));
    }

    [Fact]
    public void CharacterErrorRate_identical_text_is_zero() =>
        Assert.Equal(0d, TextErrorRate.CharacterErrorRate("abc", "abc"));

    [Fact]
    public void Error_rates_preserve_unicode_combining_marks()
    {
        Assert.Equal(1d, TextErrorRate.WordErrorRate("की", "का"));
        Assert.Equal(0.5d, TextErrorRate.CharacterErrorRate("की", "का"));
    }

    [Fact]
    public void Error_rates_normalize_canonically_equivalent_and_supplementary_letters()
    {
        Assert.Equal(0d, TextErrorRate.WordErrorRate("é", "e\u0301"));
        Assert.Equal(0d, TextErrorRate.CharacterErrorRate("é", "e\u0301"));
        Assert.Equal(1d, TextErrorRate.WordErrorRate("\U00010400", string.Empty));
        Assert.Equal(1d, TextErrorRate.CharacterErrorRate("\U00010400", string.Empty));
        Assert.Equal(1d, TextErrorRate.CharacterErrorRate("\U00010400", "\U00010401"));
    }

    [Fact]
    public void Error_rates_tolerate_malformed_utf16()
    {
        string malformed = "\uD800";
        Assert.Equal(1d, TextErrorRate.WordErrorRate(malformed, "x"));
        Assert.Equal(1d, TextErrorRate.CharacterErrorRate(malformed, "x"));
        Assert.Equal(0d, TextErrorRate.CharacterErrorRate(malformed + "é", malformed + "e\u0301"));
    }

    [Fact]
    public void RepetitionRate_detects_repeated_tokens()
    {
        Assert.Equal(0d, TextErrorRate.RepetitionRate("hello world"));
        Assert.Equal(1d, TextErrorRate.RepetitionRate("a a a"));
    }
}
