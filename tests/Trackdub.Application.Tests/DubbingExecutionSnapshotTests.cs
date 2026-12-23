using Trackdub.Application.Dubbing;
using Trackdub.Application.Transcripts;
using Trackdub.Contracts.Dubbing;
using Trackdub.Contracts.Pipeline;
using Trackdub.Domain.Translation;

namespace Trackdub.Application.Tests;

public sealed class DubbingExecutionSnapshotTests
{
    [Fact]
    public void Separation_identity_tracks_text_frame_times_and_file_contents()
    {
        string frame = Path.GetTempFileName();
        try
        {
            File.WriteAllBytes(frame, [1, 2]);
            var options = new DubbingSessionOptions
            {
                SourceMediaPath = "source.mp4",
                TargetLanguageCode = "fr",
                StemSeparationPrompt = new("guitar", new([new(0, frame)])),
            };
            string Identity(DubbingSessionOptions run) =>
                DubbingExecutionSnapshot.CaptureExecutionSnapshot(run, TestContext.Current.CancellationToken)[StemSeparationResumeIdentity.Key];

            string original = Identity(options);
            Assert.Equal(original, Identity(options));
            Assert.NotEqual(original, Identity(options with { StemSeparationPrompt = new("drums", new([new(0, frame)])) }));
            Assert.NotEqual(original, Identity(options with { StemSeparationPrompt = new("guitar", new([new(1, frame)])) }));
            File.WriteAllBytes(frame, [2, 1]);
            Assert.NotEqual(original, Identity(options));
            File.Delete(frame);
            Assert.Equal(string.Empty, Identity(options));
            Assert.DoesNotContain(StemSeparationResumeIdentity.Key,
                DubbingExecutionSnapshot.CaptureExecutionSnapshot(options with { StemSeparationPrompt = null }, TestContext.Current.CancellationToken));
        }
        finally
        {
            File.Delete(frame);
        }
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void CaptureExecutionSnapshot_records_speech_audio_preparation_choice(bool enabled)
    {
        var options = new DubbingSessionOptions
        {
            SourceMediaPath = "source.mp4",
            TargetLanguageCode = "fr",
            EnableSpeechAudioPreparation = enabled,
        };

        Dictionary<string, string> snapshot = DubbingExecutionSnapshot.CaptureExecutionSnapshot(options, TestContext.Current.CancellationToken);

        Assert.Equal(enabled.ToString(), snapshot["EnableSpeechAudioPreparation"]);
    }

    [Fact]
    public void CaptureExecutionSnapshot_records_translation_scope()
    {
        var missingOnly = new DubbingSessionOptions
        {
            SourceMediaPath = "source.mp4",
            TargetLanguageCode = "fr",
            TranslationScope = TranslationRunScope.MissingOrOutdated,
        };
        var all = missingOnly with { TranslationScope = TranslationRunScope.All };

        Dictionary<string, string> missingSnapshot = DubbingExecutionSnapshot.CaptureExecutionSnapshot(missingOnly, TestContext.Current.CancellationToken);
        Dictionary<string, string> allSnapshot = DubbingExecutionSnapshot.CaptureExecutionSnapshot(all, TestContext.Current.CancellationToken);

        Assert.Equal(nameof(TranslationRunScope.MissingOrOutdated), missingSnapshot["TranslationScope"]);
        Assert.False(allSnapshot.ContainsKey("TranslationScope"));
    }

    [Fact]
    public void CaptureExecutionSnapshot_records_background_media_gain_for_export_resume()
    {
        var options = new DubbingSessionOptions
        {
            SourceMediaPath = "source.mp4",
            TargetLanguageCode = "fr",
            ExportBackgroundMediaGainDb = -8d,
        };

        Dictionary<string, string> snapshot = DubbingExecutionSnapshot.CaptureExecutionSnapshot(options, TestContext.Current.CancellationToken);

        Assert.Equal("-8", snapshot["ExportBackgroundMediaGainDb"]);
    }
}
