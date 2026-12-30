namespace Trackdub.Contracts.Pipeline;

public interface ISpeakerDiarizationEngine
{
    Task<IReadOnlyList<DiarizedSpeakerTurn>> DiarizeAsync(
        string normalizedAudioPath,
        double durationSeconds,
        IReadOnlyList<SpeechRegion> speechRegions,
        CancellationToken cancellationToken);

    Task<IReadOnlyList<DiarizedSpeakerTurn>> DiarizeAsync(
        SpeakerDiarizationRequest request,
        CancellationToken cancellationToken) =>
        DiarizeAsync(
            request.NormalizedAudioPath,
            request.DurationSeconds,
            request.SpeechRegions,
            cancellationToken);

    async Task<DiarizationWithActivity> DiarizeWithActivityAsync(
        SpeakerDiarizationRequest request, CancellationToken cancellationToken) =>
        new(await DiarizeAsync(request, cancellationToken).ConfigureAwait(false), null);
}

public sealed record SpeakerDiarizationRequest(
    string NormalizedAudioPath,
    double DurationSeconds,
    IReadOnlyList<SpeechRegion> SpeechRegions,
    InferenceRequestOptions? Options = null)
{
    // Explicit opt-in carried across the worker protocol. Legacy callers still receive turns.
    public bool IncludeFrameActivity { get; init; }
}

/// <summary>Raw observed model slots, not project speaker IDs or a verified speaker count.</summary>
public sealed record DiarizationSlotSpan(double StartSeconds, double EndSeconds, IReadOnlyList<int> ActiveSlots);
public sealed record DiarizationFrameActivity(int FrameCount, int SlotCount, double SecondsPerFrame,
    float Threshold, IReadOnlyList<DiarizationSlotSpan> Spans);
/// <summary>Null activity means unavailable, rather than evidence of no overlap.</summary>
public sealed record DiarizationWithActivity(IReadOnlyList<DiarizedSpeakerTurn> Turns, DiarizationFrameActivity? Activity);

public sealed record DiarizedSpeakerTurn(
    string? SpeakerKey,
    double StartSeconds,
    double EndSeconds,
    double? Confidence = null,
    bool HasOverlap = false)
{
    public string NormalizedSpeakerKey =>
        string.IsNullOrWhiteSpace(SpeakerKey)
            ? "speaker-unknown"
            : SpeakerKey.Trim();
}
