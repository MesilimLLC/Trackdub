using Trackdub.Inference.Onnx.Madlad;

namespace Trackdub.Inference.Onnx.Tests;

public sealed class MadladSentenceSplitterTests
{
    [Fact]
    public void Single_sentence_is_returned_whole()
    {
        Assert.Equal(["You got it easy hanging there."], MadladSentenceSplitter.Split("You got it easy hanging there."));
    }

    [Fact]
    public void Multi_sentence_segment_splits_on_terminators()
    {
        var pieces = MadladSentenceSplitter.Split(
            "What does it say? And how effectively does it say it? But there's a third thing. Don't tell me. Show me.");

        Assert.Equal(
            ["What does it say?", "And how effectively does it say it?", "But there's a third thing.", "Don't tell me. Show me."],
            pieces);
    }

    [Fact]
    public void Abbreviations_and_decimals_do_not_split()
    {
        Assert.Single(MadladSentenceSplitter.Split("Dr. Smith measured 3.5 meters across the crater floor."));
    }

    [Fact]
    public void Short_fragments_merge_into_a_neighbour()
    {
        var pieces = MadladSentenceSplitter.Split("Okay. We are going to come back to the gentleman here.");

        Assert.Single(pieces);
        Assert.Equal("Okay. We are going to come back to the gentleman here.", pieces[0]);
    }

    [Fact]
    public void Trailing_short_fragment_attaches_to_the_previous_piece()
    {
        var pieces = MadladSentenceSplitter.Split("We are going to start with the first question. Okay.");

        Assert.Single(pieces);
    }

    [Theory]
    [InlineData("")]
    [InlineData("   ")]
    public void Blank_input_yields_no_pieces(string text) => Assert.Empty(MadladSentenceSplitter.Split(text));

    [Fact]
    public void Chinese_terminators_split_without_whitespace()
    {
        var pieces = MadladSentenceSplitter.Split("我们现在开始接受媒体提问，请大家依次发言。请先介绍你的姓名和所在单位，然后再提出问题。");

        Assert.Equal(2, pieces.Count);
    }

    [Theory]
    [InlineData("<2es>", "Hola. Adiós.")]
    [InlineData("<2zh>", "Hola.Adiós.")]
    public void Join_uses_the_target_languages_separator(string tag, string expected) =>
        Assert.Equal(expected, MadladSentenceSplitter.Join(["Hola.", "Adiós."], tag));

    [Fact]
    public void Join_skips_empty_pieces()
    {
        Assert.Equal("Hola.", MadladSentenceSplitter.Join(["Hola.", "  ", ""], "<2es>"));
    }
}
