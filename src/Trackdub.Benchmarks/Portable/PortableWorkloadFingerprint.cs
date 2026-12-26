using System.Security.Cryptography;
using System.Text.Json;

namespace Trackdub.Benchmarks.Portable;

/// <summary>
/// Hashes what a run was asked to process, so reports are compared only when the work matches.
/// Provider, variant and thread count are left out: they are what the comparison varies.
/// </summary>
internal static class PortableWorkloadFingerprint
{
    public static string ForStage(PortableStageBenchmarkOptions options, string fixtureSha)
    {
        string stage = options.Stage.ToLowerInvariant();
        string source = Language(options.SourceLanguage);
        string target = Language(options.TargetLanguage);
        string text = options.Text ?? PortableStageBenchmarkOptions.DefaultText;
        return stage switch
        {
            "translation" => Hash(stage, fixtureSha, text, source, target, options.ReferenceText),
            "text-refinement" => Hash(stage, fixtureSha, text, source, target),
            "tts" => ForSpeech(options, stage, fixtureSha, text, source),
            "forced-alignment" => Hash(stage, fixtureSha, text, source),
            "lip-synthesis" => Hash(stage, fixtureSha, FileContent(options.DubbedAudioPath)),
            _ => Hash(stage, fixtureSha),
        };
    }

    public static string ForAsr(PortableAsrBenchmarkOptions options, string fixtureSha) =>
        Hash(
            "asr",
            fixtureSha,
            Language(options.SourceLanguage),
            options.ReferenceTranscript,
            FileContent(options.ReferenceFile),
            FileContent(options.QualityEvalSetPath));

    private static string ForSpeech(
        PortableStageBenchmarkOptions options,
        string stage,
        string fixtureSha,
        string text,
        string source)
    {
        bool clones = options.UsesVoiceCloneReference;
        return Hash(
            stage,
            fixtureSha,
            text,
            source,
            options.EffectiveVoiceId,
            clones ? FileContent(options.ReferenceAudioPath) : null,
            clones ? options.ReferenceText : null);
    }

    private static string Language(string? language) => language?.Trim().ToLowerInvariant() ?? string.Empty;

    // By content, so the same file at another path is the same workload.
    private static string? FileContent(string? path)
    {
        if (string.IsNullOrWhiteSpace(path))
        {
            return null;
        }

        try
        {
            using FileStream stream = File.OpenRead(path);
            return Convert.ToHexString(SHA256.HashData(stream));
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
        {
            return "unreadable";
        }
    }

    private static string Hash(params string?[] inputs) =>
        Convert.ToHexString(SHA256.HashData(JsonSerializer.SerializeToUtf8Bytes(inputs))).ToLowerInvariant();
}
