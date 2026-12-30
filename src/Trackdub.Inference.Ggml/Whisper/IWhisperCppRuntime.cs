namespace Trackdub.Inference.Ggml.Whisper;

/// <summary>Options for one whisper.cpp full-transcription call.</summary>
public sealed record WhisperCppOptions(
    string? Language = null,
    bool TranslateToEnglish = false,
    int Threads = 1);

/// <summary>One non-special whisper.cpp token and its decoder probability.</summary>
public sealed record WhisperCppToken(
    string Text,
    double Confidence);

/// <summary>One whisper.cpp segment, with timestamps in centiseconds relative to the submitted audio.</summary>
public sealed record WhisperCppSegment(
    long StartCentiseconds,
    long EndCentiseconds,
    string Text,
    IReadOnlyList<WhisperCppToken> Tokens);

/// <summary>The whisper.cpp result for one submitted audio buffer.</summary>
public sealed record WhisperCppTranscript(
    string? Language,
    IReadOnlyList<WhisperCppSegment> Segments);

/// <summary>An open whisper.cpp model/context. One session transcribes many audio regions.</summary>
public interface IWhisperCppSession : IDisposable
{
    string LibraryVersion { get; }

    string DeviceDescription { get; }

    int DeviceIndex { get; }

    WhisperCppTranscript Transcribe(
        float[] mono16K,
        WhisperCppOptions options,
        CancellationToken cancellationToken);
}

/// <summary>Opens whisper.cpp models on the planned device. The concrete binding owns native lifetime.</summary>
public interface IWhisperCppRuntime
{
    Task<IWhisperCppSession> OpenAsync(string modelPath, int? deviceIndex, bool strictAdmission, CancellationToken cancellationToken = default);
}

/// <summary>One VAD region's already-decoded 16 kHz mono audio and its original timeline span.</summary>
public sealed record WhisperCppAudioRegion(
    int Index,
    double StartSeconds,
    double EndSeconds,
    float[] Samples);
