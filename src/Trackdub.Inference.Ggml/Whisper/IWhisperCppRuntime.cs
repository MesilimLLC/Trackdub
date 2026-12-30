namespace Trackdub.Inference.Ggml.Whisper;

/// <summary>Options for one whisper.cpp full-transcription call.</summary>
public sealed record WhisperCppOptions(
    string? Language = null,
    bool TranslateToEnglish = false,
    int Threads = 1);

/// <summary>One whisper.cpp segment, with timestamps in centiseconds relative to the submitted audio.</summary>
public sealed record WhisperCppSegment(
    long StartCentiseconds,
    long EndCentiseconds,
    string Text);

/// <summary>The whisper.cpp result for one submitted audio buffer.</summary>
public sealed record WhisperCppTranscript(
    string? Language,
    IReadOnlyList<WhisperCppSegment> Segments);

/// <summary>An open whisper.cpp model/context. One session transcribes many audio regions.</summary>
public interface IWhisperCppSession : IDisposable
{
    WhisperCppTranscript Transcribe(
        float[] mono16K,
        WhisperCppOptions options,
        CancellationToken cancellationToken);
}

/// <summary>Opens whisper.cpp models on the planned device. The concrete binding owns native lifetime.</summary>
public interface IWhisperCppRuntime
{
    IWhisperCppSession Open(string modelPath, int? deviceIndex, int threads);
}

/// <summary>One VAD region's already-decoded 16 kHz mono audio and its timeline offset.</summary>
public sealed record WhisperCppAudioRegion(
    double StartSeconds,
    float[] Samples);
