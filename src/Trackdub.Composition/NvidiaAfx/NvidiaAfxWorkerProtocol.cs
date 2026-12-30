using System.Text.Json;
using System.Text.Json.Serialization;
using Trackdub.Contracts;

namespace Trackdub.Composition.NvidiaAfx;

internal static class NvidiaAfxWorkerCommands
{
    public const string Probe = "probe";
    public const string Enhance = "enhance";
}

internal sealed record NvidiaAfxWorkerRequest(
    string Command,
    string RuntimeRoot,
    NvidiaAfxProfile Profile,
    string? ArchitectureBucket = null,
    int SampleRate = 0,
    string? SourceAudioPath = null,
    string? DestinationPath = null,
    float IntensityRatio = 1.0f,
    string? FarEndReferenceAudioPath = null);

internal sealed record NvidiaAfxWorkerResponse(
    bool Succeeded,
    string? FailureReason = null,
    int OutputSampleRate = 0,
    double DurationSeconds = 0,
    int ChannelCount = 0,
    long SampleFrames = 0,
    string? BackendProfile = null);

internal static class NvidiaAfxWorkerProtocol
{
    /// <summary>
    /// Prefixes the single JSON response line on stdout. Native AFX, CUDA, TensorRT and OpenSSL
    /// code can write diagnostics to stdout; the marker lets the host recover the response even
    /// when that output interleaves before or after it.
    /// </summary>
    public const string ResponseMarker = "TRACKDUB_AFX_RESPONSE_V1:";

    public static readonly JsonSerializerOptions JsonOptions = CreateJsonOptions();

    private static JsonSerializerOptions CreateJsonOptions()
    {
        var options = new JsonSerializerOptions
        {
            PropertyNamingPolicy = JsonNamingPolicy.CamelCase,
            Converters = { new JsonStringEnumConverter(JsonNamingPolicy.CamelCase) },
        };
        options.MakeReadOnly(populateMissingResolver: true);
        return options;
    }

    public static string FormatResponse(NvidiaAfxWorkerResponse response) =>
        ResponseMarker + JsonSerializer.Serialize(response, JsonOptions) + "\n";

    public static NvidiaAfxWorkerResponse? TryParseResponse(string stdout)
    {
        int markerIndex = stdout.LastIndexOf(ResponseMarker, StringComparison.Ordinal);
        if (markerIndex < 0)
        {
            return null;
        }

        int start = markerIndex + ResponseMarker.Length;
        int relativeEnd = stdout.AsSpan(start).IndexOfAny('\r', '\n');
        string json = (relativeEnd < 0 ? stdout[start..] : stdout[start..(start + relativeEnd)]).Trim();
        try
        {
            return JsonSerializer.Deserialize<NvidiaAfxWorkerResponse>(json, JsonOptions);
        }
        catch (JsonException)
        {
            return null;
        }
    }

    /// <summary>
    /// Chooses the target sample rate for an AFX profile without unnecessarily downsampling
    /// higher-bandwidth inputs (for example 44.1 kHz audio selects 48 kHz rather than 16 kHz).
    /// </summary>
    internal static int SelectTargetSampleRate(int sourceSampleRate, IReadOnlyList<int> supportedSampleRates)
    {
        ArgumentNullException.ThrowIfNull(supportedSampleRates);
        if (supportedSampleRates.Count == 0)
        {
            throw new ArgumentException("At least one supported sample rate is required.", nameof(supportedSampleRates));
        }

        if (supportedSampleRates.Contains(sourceSampleRate))
        {
            return sourceSampleRate;
        }

        int? smallestAtOrAbove = null;
        int highest = supportedSampleRates[0];
        foreach (int candidate in supportedSampleRates)
        {
            if (candidate > highest)
            {
                highest = candidate;
            }

            if (candidate >= sourceSampleRate && (smallestAtOrAbove is null || candidate < smallestAtOrAbove.Value))
            {
                smallestAtOrAbove = candidate;
            }
        }

        return smallestAtOrAbove ?? highest;
    }
}
