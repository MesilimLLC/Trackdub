namespace Trackdub.Contracts.Pipeline;

/// <summary>
/// Speech-to-speech translation for one segment: source speech in, translated speech and
/// its transcript out, from a single provider call. Used by cloud routes such as
/// Gemini Live Translate that produce translation text and audio together.
/// </summary>
public interface ISpeechTranslationEngine
{
    Task<SpeechTranslationResult> TranslateSpeechAsync(
        SpeechTranslationRequest request,
        CancellationToken cancellationToken);
}

/// <summary>How the provider should voice the translation.</summary>
public enum SpeechTranslationVoiceMode
{
    /// <summary>Imitate the source speaker (the provider's default voice replication).</summary>
    MatchSpeaker = 0,

    /// <summary>Use one named preset voice for the whole request.</summary>
    Preset = 1,
}

/// <param name="Pcm16kMono">Source speech as raw 16-bit little-endian PCM, 16 kHz, mono.</param>
/// <param name="TargetLanguageCode">BCP-47 target language, e.g. "es" or "pt-BR".</param>
/// <param name="SourceLanguageHint">Expected source language; logged and cross-checked, not sent.</param>
/// <param name="VoiceMode">Voice replication or a preset.</param>
/// <param name="PresetVoiceName">Preset voice name when <paramref name="VoiceMode"/> is <see cref="SpeechTranslationVoiceMode.Preset"/>.</param>
/// <param name="Glossary">Optional glossary or register guidance, sent as a system instruction.</param>
public sealed record SpeechTranslationRequest(
    ReadOnlyMemory<byte> Pcm16kMono,
    string TargetLanguageCode,
    string? SourceLanguageHint = null,
    SpeechTranslationVoiceMode VoiceMode = SpeechTranslationVoiceMode.MatchSpeaker,
    string? PresetVoiceName = null,
    string? Glossary = null);

/// <param name="TranslatedText">Transcript of the translated speech.</param>
/// <param name="SourceTranscript">Provider's transcript of the source speech, when returned.</param>
/// <param name="Pcm24kMono">Translated speech as raw 16-bit little-endian PCM, 24 kHz, mono.</param>
/// <param name="DetectedSourceLanguage">Source language the provider reported, when returned.</param>
/// <param name="ProviderName">Provider that produced the result.</param>
/// <param name="ModelId">Model that produced the result.</param>
public sealed record SpeechTranslationResult(
    string TranslatedText,
    string? SourceTranscript,
    ReadOnlyMemory<byte> Pcm24kMono,
    string? DetectedSourceLanguage,
    string ProviderName,
    string ModelId)
{
    public const int OutputSampleRate = 24_000;

    public double DurationSeconds => Pcm24kMono.Length / 2.0 / OutputSampleRate;
}
