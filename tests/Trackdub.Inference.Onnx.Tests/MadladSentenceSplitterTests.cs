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

    [Theory]
    [InlineData("We spoke with Dr. Smith about the proposal yesterday.")]
    [InlineData("He said, \"Dr. Smith will see you now.\"")]
    [InlineData("Nous avons parl\u00e9 avec M. Dupont de la nouvelle proposition hier.")]
    [InlineData("The meeting starts at 9 a.m. Tuesday and ends before noon.")]
    [InlineData("We thanked John F. Kennedy staff for their help yesterday.")]
    public void Abbreviation_before_the_boundary_does_not_split_even_in_a_long_sentence(string text) =>
        Assert.Single(MadladSentenceSplitter.Split(text));

    [Fact]
    public void Caseless_scripts_split_on_their_own_terminators()
    {
        Assert.Equal(2, MadladSentenceSplitter.Split("\uc548\ub155\ud558\uc138\uc694. \ub9cc\ub098\uc11c \ubc18\uac11\uc2b5\ub2c8\ub2e4.").Count);
        Assert.Equal(2, MadladSentenceSplitter.Split("\u0645\u0631\u062d\u0628\u0627 \u0628\u0643\u0645 \u062c\u0645\u064a\u0639\u0627 \u0627\u0644\u064a\u0648\u0645\u061f \u0647\u0644 \u0623\u0646\u062a\u0645 \u0645\u0633\u062a\u0639\u062f\u0648\u0646 \u0644\u0644\u0628\u062f\u0621\u061f").Count);
    }

    [Theory]
    [InlineData("She said, \"We are ready to launch.\" Then the room went quiet.", "She said, \"We are ready to launch.\"")]
    [InlineData("The sample came back (it landed in Utah.) Then the team opened it.", "The sample came back (it landed in Utah.)")]
    public void Closing_punctuation_after_a_terminator_still_ends_the_sentence(string text, string first)
    {
        var pieces = MadladSentenceSplitter.Split(text);

        Assert.Equal(2, pieces.Count);
        Assert.Equal(first, pieces[0]);
    }

    [Fact]
    public void Closing_quote_after_a_cjk_terminator_stays_with_its_sentence()
    {
        var pieces = MadladSentenceSplitter.Split(
            "\u4ed6\u8bf4\uff1a\u201c\u6211\u4eec\u4eca\u5929\u5728\u8fd9\u91cc\u8ba8\u8bba\u8fd9\u4e2a\u975e\u5e38\u91cd\u8981\u7684\u95ee\u9898\u3002\u201d\u7136\u540e\u6211\u4eec\u5f00\u59cb\u3002");

        Assert.Equal(2, pieces.Count);
        Assert.EndsWith("\u3002\u201d", pieces[0]);
        Assert.DoesNotContain(pieces, static piece => piece.StartsWith('\u201d'));
    }

    [Theory]
    [InlineData("第一句在这里。\"第二句在这里。\"", "第一句在这里。", "\"第二句在这里。\"")]
    [InlineData("他说：\"第一句在这里。\"然后我们开始。", "他说：\"第一句在这里。\"", "然后我们开始。")]
    public void Ascii_quotes_after_a_cjk_terminator_stay_with_the_sentence_they_belong_to(string text, string first, string second) =>
        Assert.Equal([first, second], MadladSentenceSplitter.Split(text));

    [Theory]
    [InlineData("\"第一句在这里。第二句在这里。\"然后我们开始。", "第二句在这里。\"")]
    [InlineData("'第一句在这里。第二句在这里。'然后我们开始。", "第二句在这里。'")]
    public void Closing_ascii_quote_of_a_multi_sentence_quotation_stays_with_its_last_sentence(string text, string second)
    {
        var pieces = MadladSentenceSplitter.Split(text);

        Assert.Equal(3, pieces.Count);
        Assert.Equal(second, pieces[1]);
        Assert.Equal("然后我们开始。", pieces[2]);
    }

    [Theory]
    [InlineData("“はい。”うん。")]
    [InlineData("\"はい。\"うん。")]
    [InlineData("はい。「うん。」")]
    public void Quoted_short_japanese_sentences_merge_without_inserting_a_space(string text) =>
        Assert.Equal(text, string.Concat(MadladSentenceSplitter.Split(text)));

    [Theory]
    [InlineData("The correct answer is A. Now for the next question.")]
    [InlineData("We should switch to Plan B. Then we can start again.")]
    [InlineData("The correct answer is M. Now for the next question.")]
    [InlineData("The correct answer is A. Yesterday we reviewed the result.")]
    [InlineData("We should switch to Plan B. Engineers are ready to start.")]
    [InlineData("I said hello to you. The correct answer is A.")]
    [InlineData("We worked all night. The launch was at 9 a.m.")]
    [InlineData("The correct answer is Choice A. Now for the next question.")]
    [InlineData("Please read all of section C. It explains the process.")]
    public void Sentence_final_label_ends_the_sentence(string text) =>
        Assert.Equal(2, MadladSentenceSplitter.Split(text).Count);

    [Theory]
    [InlineData("The book was written by J. K. Rowling several years ago.")]
    [InlineData("The speech by John F. Kennedy is still quoted today.")]
    public void Initials_in_a_name_do_not_split(string text) =>
        Assert.Single(MadladSentenceSplitter.Split(text));

    [Fact]
    public void Short_japanese_sentences_merge_without_inserting_a_space()
    {
        Assert.Equal(["\u306f\u3044\u3002\u3068\u3066\u3082\u826f\u3044\u3067\u3059\u3002"], MadladSentenceSplitter.Split("\u306f\u3044\u3002\u3068\u3066\u3082\u826f\u3044\u3067\u3059\u3002"));
    }

    [Theory]
    [InlineData("<2ja>", true)]
    [InlineData("<2zh>", true)]
    [InlineData("<2jav>", false)]
    [InlineData("<2ko>", false)]
    [InlineData("<2es>", false)]
    public void Only_chinese_and_japanese_targets_are_unspaced(string tag, bool expected) =>
        Assert.Equal(expected, MadladSentenceSplitter.IsUnspacedTarget(tag));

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
