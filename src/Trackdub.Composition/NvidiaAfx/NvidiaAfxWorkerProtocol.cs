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
