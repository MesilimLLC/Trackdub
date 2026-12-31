namespace Trackdub.Contracts.Pipeline;

public interface IOverlapRescueEngine
{
    Task<OverlapRescueResult> RescueAsync(
        OverlapRescueRequest request,
        IProgress<OverlapRescueProgress>? progress,
        CancellationToken cancellationToken);
}

/// <summary>
/// Target identity is established upstream, not inferred from an unordered separator output.
/// All frame timestamps use the region audio's time origin. Missing/ambiguous target evidence
/// must be reported as a skipped candidate rather than substituted with another speaker.
/// </summary>
public sealed record OverlapRescueTarget(
    Guid SpeakerId,
    string? EnrollmentAudioPath = null,
    Guid? VisualTrackId = null,
    IReadOnlyList<OverlapRescueMouthFrame>? MouthFrames = null,
    StemSeparationVideoPrompt? MaskedVideo = null)
{
    /// <summary>SHA-256 of the independently selected enrollment WAV.</summary>
    public string? EnrollmentAudioSha256 { get; init; }
}

/// <summary>A validated grayscale mouth crop (96 x 96 uint8) at a region-relative timestamp.</summary>
public sealed record OverlapRescueMouthFrame(double TimestampSeconds, string PixelsPath, string Sha256);

public sealed record OverlapRescueSourceRequest(
    int CandidateIndex,
    string OutputPath,
    OverlapRescueTarget? Target = null);

public sealed record OverlapRescueRequest(
    string RegionAudioPath,
    string SourceCandidate0OutputPath,
    string SourceCandidate1OutputPath,
    double RegionStartSeconds,
    double RegionEndSeconds,
    string? PreferredModelAlias = null,
    string? PreferredExecutionProvider = null,
    bool RequirePreferredExecutionProvider = false,
    string? PreferredModelVariantAlias = null)
{
    public const int MaximumSourceCount = 16;

    /// <summary>For explicit reviewed rescue, prohibit model/provider-plan substitution and require verified bytes.</summary>
    public string? RequiredModelId { get; init; }

    /// <summary>Null preserves the legacy two-source blind request. A single explicit target
    /// requires an empty second legacy output path, not a dummy candidate.</summary>
    public IReadOnlyList<OverlapRescueSourceRequest>? Sources { get; init; }

    public IReadOnlyList<OverlapRescueSourceRequest> GetSources()
    {
        if (Sources is null && string.IsNullOrWhiteSpace(SourceCandidate1OutputPath))
        {
            throw new ArgumentException("A legacy blind request requires a second output path. A single target requires an explicit Sources list.", nameof(Sources));
        }

        OverlapRescueSourceRequest[] sources = Sources?.ToArray() ??
            [new(0, SourceCandidate0OutputPath), new(1, SourceCandidate1OutputPath)];

        if (sources.Length is < 1 or > MaximumSourceCount ||
            (sources.Length == 1 && sources[0].Target is null))
        {
            throw new ArgumentException("Overlap rescue requires two to sixteen blind slots, or one to sixteen explicit targets.", nameof(Sources));
        }

        StringComparison pathComparison = OperatingSystem.IsWindows()
            ? StringComparison.OrdinalIgnoreCase
            : StringComparison.Ordinal;
        if (!string.Equals(sources[0].OutputPath, SourceCandidate0OutputPath, pathComparison) ||
            (sources.Length == 1
                ? !string.IsNullOrEmpty(SourceCandidate1OutputPath)
                : !string.Equals(sources[1].OutputPath, SourceCandidate1OutputPath, pathComparison)))
        {
            throw new ArgumentException("Legacy output paths must match the requested slots; a single target has no second output.", nameof(Sources));
        }

        var paths = new HashSet<string>(OperatingSystem.IsWindows() ? StringComparer.OrdinalIgnoreCase : StringComparer.Ordinal);
        var speakers = new HashSet<Guid>();
        var visualTracks = new HashSet<Guid>();
        bool targeted = sources[0].Target is not null;
        for (int index = 0; index < sources.Length; index++)
        {
            OverlapRescueSourceRequest source = sources[index];
            if (source.CandidateIndex != index || string.IsNullOrWhiteSpace(source.OutputPath) ||
                !paths.Add(Path.GetFullPath(source.OutputPath)) ||
                string.Equals(Path.GetFullPath(source.OutputPath), Path.GetFullPath(RegionAudioPath),
                    OperatingSystem.IsWindows() ? StringComparison.OrdinalIgnoreCase : StringComparison.Ordinal))
            {
                throw new ArgumentException("Candidate indices must be contiguous and output paths distinct from each other and the input.", nameof(Sources));
            }

            if ((source.Target is not null) != targeted)
            {
                throw new ArgumentException("Do not mix blind and targeted slots in one request.", nameof(Sources));
            }

            if (source.Target is { } target &&
                (target.SpeakerId == Guid.Empty || !speakers.Add(target.SpeakerId) ||
                    (target.VisualTrackId is Guid trackId && (trackId == Guid.Empty || !visualTracks.Add(trackId)))))
            {
                throw new ArgumentException("Target speaker and visual track IDs must be distinct and nonempty.", nameof(Sources));
            }
        }

        return sources;
    }
}

public enum OverlapRescueCandidateStatus
{
    Completed,
    Skipped
}

public sealed record OverlapRescueCandidateOutcome(
    int CandidateIndex,
    OverlapRescueCandidateStatus Status,
    string? Reason = null);

public sealed record OverlapRescueResult(
    double DurationSeconds,
    int SampleRate,
    int ChannelCount,
    bool PermutationWarning,
    IReadOnlyDictionary<string, string>? Metadata = null)
{
    /// <summary>Null is allowed only for the legacy blind two-output contract.</summary>
    public IReadOnlyList<OverlapRescueCandidateOutcome>? CandidateOutcomes { get; init; }

    public IReadOnlyList<OverlapRescueCandidateOutcome> GetCandidateOutcomes(
        IReadOnlyList<OverlapRescueSourceRequest> sources)
    {
        ArgumentNullException.ThrowIfNull(sources);
        if (CandidateOutcomes is null &&
            (sources.Count != 2 || sources.Any(static source => source.Target is not null)))
        {
            throw new InvalidOperationException("A multi-source or targeted adapter must report every candidate outcome.");
        }

        OverlapRescueCandidateOutcome[] outcomes = CandidateOutcomes?.ToArray() ??
            [new(0, OverlapRescueCandidateStatus.Completed), new(1, OverlapRescueCandidateStatus.Completed)];
        if (outcomes.Length != sources.Count)
        {
            throw new InvalidOperationException("Overlap rescue result does not account for every requested candidate.");
        }

        var seen = new HashSet<int>();
        foreach (OverlapRescueCandidateOutcome outcome in outcomes)
        {
            if (outcome.CandidateIndex < 0 || outcome.CandidateIndex >= sources.Count ||
                !seen.Add(outcome.CandidateIndex) ||
                !Enum.IsDefined(outcome.Status) ||
                (outcome.Status == OverlapRescueCandidateStatus.Skipped && string.IsNullOrWhiteSpace(outcome.Reason)))
            {
                throw new InvalidOperationException("Invalid or duplicate overlap rescue candidate outcome.");
            }
        }

        return outcomes.OrderBy(static outcome => outcome.CandidateIndex).ToArray();
    }
}

public sealed record OverlapRescueProgress(
    int CompletedRegions,
    int TotalRegions,
    int RegionIndex,
    double RegionStartSeconds,
    double RegionEndSeconds,
    bool IsPersistingArtifacts = false)
{
    public double PercentComplete => TotalRegions <= 0
        ? 0d
        : Math.Clamp(CompletedRegions / (double)TotalRegions, 0d, 1d);
}
