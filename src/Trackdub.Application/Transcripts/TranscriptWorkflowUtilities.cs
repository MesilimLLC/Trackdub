using System.Security.Cryptography;
using System.Text;
using Trackdub.Application.LipSynthesis;
using Trackdub.Contracts;
using Trackdub.Contracts.Projects;
using Trackdub.Application.Transcripts.Pipeline;
using Trackdub.Contracts.Pipeline;
using Trackdub.Domain;
using Trackdub.Domain.Artifacts;
using Trackdub.Domain.AudioQuality;
using Trackdub.Domain.LipSynthesis;
using Trackdub.Domain.Media;
using Trackdub.Domain.Speakers;
using Trackdub.Domain.StageRuns;
using Trackdub.Domain.Transcript;
using Trackdub.Domain.Translation;
using Trackdub.Domain.Tts;

namespace Trackdub.Application.Transcripts;

public static class TranscriptWorkflowUtilities
{
    private const string AsrStageName = "asr";
    private const string VadStageName = "vad";
    private const string SelectedSourceProvenanceKey = "selectedSource";
    private const string EnglishLanguageCode = "en";
    private const string SpanishLanguageCode = "es";
    private const double DiarizedTranscriptMergeGapSeconds = 1.5d;
    private const double MaxDiarizedTranscriptRegionSeconds = 28d;
    private const double DiarizedTranscriptRegionPaddingSeconds = 0.5d;
    private const string HushDialogueStemProvenance = "generated-hush-dialogue";
    private const string SpleeterStemProvenance = "generated-spleeter";
    private const string DialogueIsolationUnavailableCode = "DIALOGUE_ISOLATION_UNAVAILABLE";
    private const string DialogueIsolationUnavailableMessage =
        "Dialogue isolation model unavailable; no clean ambiance track was generated.";
    private const string LegacyStemWarning =
        "Existing Hush stems were created by an older/non-current separator and should be regenerated with the current separation engine.";

    public static MediaAsset GetRequiredMediaAsset(TranscriptProjectState state) =>
        state.ProjectState.MediaAsset
        ?? throw new InvalidOperationException("The project does not contain a primary media asset.");

    public static TranscriptRevision GetRequiredTranscriptRevision(TranscriptProjectState state) =>
        state.CurrentTranscriptRevision
        ?? throw new InvalidOperationException("The project does not contain a transcript revision.");

    public static void EnsureRevisionMatches(TranscriptRevision revision, Guid expectedRevisionId, string message)
    {
        if (revision.Id != expectedRevisionId)
        {
            throw new InvalidOperationException(message);
        }
    }

    public static ProjectArtifact? GetLatestArtifactByKind(
        IReadOnlyList<ProjectArtifact> artifacts,
        ArtifactKind kind) =>
        artifacts
            .Where(artifact => artifact.Kind == kind)
            .OrderByDescending(artifact => artifact.CreatedAtUtc)
            .FirstOrDefault();

    /// <summary>
    /// True when at least one TTS take exists or a segment state references a generated take artifact.
    /// Placeholder segment states (translation without dubbing) do not count.
    /// </summary>
    public static bool HasGeneratedTtsTakes(TranscriptProjectState state) =>
        state.TtsTakes.Count > 0 ||
        state.TtsSegmentStates.Any(static segment => segment.TakeId is not null);

    /// <summary>
    /// Current exported audio fallback for video lip synthesis. A fresh speech-only driver is
    /// normally rendered directly from the current mix plan before delivery; this artifact is
    /// used only when that internal render path is unavailable.
    /// </summary>
    public static ProjectArtifact? ResolveLipSynthesisDriverAudioArtifact(TranscriptProjectState state)
    {
        ProjectArtifact? exportAudio = GetLatestArtifactByKind(state.ProjectState.Artifacts, ArtifactKind.ExportAudio);
        return exportAudio is not null && IsExportAudioCurrentForLipSynthesis(state, exportAudio)
            ? exportAudio
            : null;
    }

    /// <summary>
    /// True when exported dubbed audio exists and still matches the current non-stale TTS takes.
    /// </summary>
    public static bool IsExportAudioCurrentForLipSynthesis(
        TranscriptProjectState state,
        ProjectArtifact exportAudio)
    {
        ArgumentNullException.ThrowIfNull(exportAudio);
        if (exportAudio.Kind is not ArtifactKind.ExportAudio)
        {
            return false;
        }

        if (state.TtsTakes.Any(static take => take.IsStale || take.Status is TtsTakeStatus.Stale))
        {
            return false;
        }

        DateTimeOffset latestTakeSelectionUtc = state.TtsTakes
            .Where(static take => take.Status is TtsTakeStatus.Completed && !take.IsStale)
            .Select(static take => take.SelectionTimeUtc)
            .DefaultIfEmpty(DateTimeOffset.MinValue)
            .Max();

        if (latestTakeSelectionUtc == DateTimeOffset.MinValue)
        {
            return false;
        }

        return exportAudio.CreatedAtUtc >= latestTakeSelectionUtc;
    }

    /// <summary>
    /// Warn when lip-synthesis repaired clips exist but cannot be composited into export video.
    /// </summary>
    public static string? BuildLipSynthesisExportCompositingWarning(
        TranscriptProjectState state,
        IArtifactStore? artifactStore = null)
    {
        if (artifactStore is not null)
        {
            return LipSynthesisExportRecomposition.BuildExportCompositingWarning(state, artifactStore);
        }

        if (!state.ProjectState.Artifacts.Any(static artifact => artifact.Kind is ArtifactKind.LipSynthesisTake))
        {
            return null;
        }

        if (state.LipSynthesisSegmentStates?.Any(static segment =>
                segment.Status is LipSynthesisSegmentStatus.Synthesized) == true &&
            state.SpeakerTurns.Count > 0)
        {
            return null;
        }

        return "Lip-synthesis repaired clips could not be composited into export video; output uses the original source footage.";
    }

    public static ProjectArtifact? ResolveAsrAudioArtifact(
        IReadOnlyList<ProjectArtifact> artifacts,
        IReadOnlyList<StageRunRecord>? stageRuns = null)
    {
        // Studio Voice is the only enhancement that improves ASR. When the native effect ran,
        // re-transcription and overlap rescue must use its output instead of the unprocessed mix.
        // Its provenance must still point to a current normalized or pre-enhancement VAD source.
        (ProjectArtifact? preferredEnhanced, ProjectArtifact? fallbackEnhanced) =
            ResolveAsrEnhancementCandidates(artifacts, stageRuns);
        if (preferredEnhanced is not null)
        {
            return preferredEnhanced;
        }

        return ResolveLatestCompletedAudioPreparationAsrArtifact(artifacts, stageRuns)
            ?? fallbackEnhanced
            ?? GetLatestAcceptedVocalStem(artifacts, stageRuns)
            ?? GetLatestArtifactByKind(artifacts, ArtifactKind.NormalizedAudio);
    }

    private static (ProjectArtifact? Preferred, ProjectArtifact? Fallback) ResolveAsrEnhancementCandidates(
        IReadOnlyList<ProjectArtifact> artifacts,
        IReadOnlyList<StageRunRecord>? stageRuns)
    {
        ProjectArtifact? enhanced = GetAcceptedSpeechEnhancedAudio(artifacts, stageRuns);
        if (enhanced is null)
        {
            return (null, null);
        }

        if (!TranscriptAudioRoutingPlan.IsStudioVoiceEnhancementArtifact(enhanced))
        {
            return (null, enhanced);
        }

        Guid[] currentSourceArtifactIds = GetCurrentSpeechEnhancementSourceIds(artifacts, stageRuns);
        bool hasCurrentLineage = currentSourceArtifactIds.Length > 0 &&
            TranscriptAudioRoutingPlan.IsStudioVoiceEnhancementArtifact(enhanced, currentSourceArtifactIds);

        // Stale Studio Voice audio is unavailable to both the preferred and fallback routes.
        return hasCurrentLineage ? (enhanced, null) : (null, null);
    }

    private static Guid[] GetCurrentSpeechEnhancementSourceIds(
        IReadOnlyList<ProjectArtifact> artifacts,
        IReadOnlyList<StageRunRecord>? stageRuns)
    {
        List<Guid> sourceArtifactIds = [];
        ProjectArtifact? normalizedAudio = GetLatestArtifactByKind(artifacts, ArtifactKind.NormalizedAudio);
        if (normalizedAudio is not null)
        {
            sourceArtifactIds.Add(normalizedAudio.Id);
        }

        StageRunRecord? preparationRun = GetLatestAudioPreparationRun(stageRuns);
        if (preparationRun is not null && normalizedAudio is not null)
        {
            ProjectArtifact? vadAudio = ResolveStageProcessedAudioArtifact(artifacts, VadStageName, preparationRun.Id);
            var lineageValidator = new AudioSourceLineageValidator(normalizedAudio, artifacts);
            if (vadAudio is not null && lineageValidator.IsCurrent(vadAudio))
            {
                sourceArtifactIds.Add(vadAudio.Id);
            }
        }

        return sourceArtifactIds.Distinct().ToArray();
    }

    // Identification can hand a speaker ID to another voice while automatic segments still name it.
    public static bool IsSpeakerHeardIn(IReadOnlyList<SpeakerTurn> turns, TranscriptSegment segment)
    {
        if (segment.SpeakerAssignmentOrigin != SpeakerAssignmentOrigin.Automatic ||
            !turns.Any(turn => turn.SpeakerId == segment.SpeakerId))
        {
            return true;
        }

        Dictionary<Guid, double> heard = turns
            .GroupBy(turn => turn.SpeakerId)
            .ToDictionary(
                speaker => speaker.Key,
                speaker => speaker.Sum(turn => Math.Max(0d,
                    Math.Min(turn.EndSeconds, segment.EndSeconds) - Math.Max(turn.StartSeconds, segment.StartSeconds))));
        double own = heard[segment.SpeakerId!.Value];
        return own > 0d && own >= heard.Values.Max();
    }

    internal static bool HasCurrentSourceLineage(ProjectArtifact artifact, IReadOnlyList<ProjectArtifact> artifacts) =>
        GetLatestArtifactByKind(artifacts, ArtifactKind.NormalizedAudio) is { } normalizedAudio &&
        new AudioSourceLineageValidator(normalizedAudio, artifacts).IsCurrent(artifact);

    private sealed class AudioSourceLineageValidator(
        ProjectArtifact normalizedAudio,
        IReadOnlyList<ProjectArtifact> artifacts)
    {
        private readonly HashSet<Guid> visitedArtifactIds = new();

        public bool IsCurrent(ProjectArtifact artifact)
        {
            visitedArtifactIds.Clear();
            return HasCurrentSourceLineage(artifact);
        }

        private bool HasCurrentSourceLineage(ProjectArtifact artifact)
        {
            if (artifact.Id == normalizedAudio.Id)
            {
                return true;
            }

            if (!visitedArtifactIds.Add(artifact.Id))
            {
                return false;
            }

            ProjectArtifact? sourceArtifact = ResolveSourceArtifact(artifact);
            return sourceArtifact is not null && HasCurrentSourceLineage(sourceArtifact);
        }

        private ProjectArtifact? ResolveSourceArtifact(ProjectArtifact artifact)
        {
            string? sourceArtifactId = null;
            if (artifact.Kind == ArtifactKind.SpeechProcessedAudio)
            {
                TryGetProvenanceValue(artifact.Provenance, "source", out sourceArtifactId);
            }
            else if (artifact.Kind == ArtifactKind.SpeechEnhancedAudio && artifact.Provenance is { } provenance)
            {
                const string provenanceMarker = "-speech-enhancement:";
                int markerIndex = provenance.IndexOf(provenanceMarker, StringComparison.Ordinal);
                if (markerIndex >= 0)
                {
                    int sourceStart = markerIndex + provenanceMarker.Length;
                    int sourceEnd = provenance.IndexOf(':', sourceStart);
                    sourceArtifactId = sourceEnd < 0
                        ? provenance[sourceStart..]
                        : provenance[sourceStart..sourceEnd];
                }
            }

            return Guid.TryParse(sourceArtifactId, out Guid sourceId)
                ? artifacts.FirstOrDefault(candidate => candidate.Id == sourceId)
                : null;
        }
    }

    public static ProjectArtifact? GetLatestAcceptedVocalStem(
        IReadOnlyList<ProjectArtifact> artifacts,
        IReadOnlyList<StageRunRecord>? stageRuns) =>
        GetAcceptedStemArtifacts(artifacts, stageRuns).FirstOrDefault(static artifact => artifact.Kind == ArtifactKind.Vocals);

    public static ProjectArtifact? GetLatestAcceptedAmbianceStem(
        IReadOnlyList<ProjectArtifact> artifacts,
        IReadOnlyList<StageRunRecord>? stageRuns) =>
        GetAcceptedStemArtifacts(artifacts, stageRuns).FirstOrDefault(static artifact => artifact.Kind == ArtifactKind.Ambiance);

    // A processed artifact is accepted only when the preparation run that produced it
    // completed. Selecting by timestamp alone would reuse output registered by a
    // canceled or failed re-run, mixing producers the same way stem selection once did.
    public static ProjectArtifact? GetAcceptedSpeechProcessedAudio(
        IReadOnlyList<ProjectArtifact> artifacts,
        IReadOnlyList<StageRunRecord>? stageRuns) =>
        GetAcceptedStageAudio(artifacts, stageRuns, StageNames.AudioPreparation, ArtifactKind.SpeechProcessedAudio);

    public static bool IsSpeechProcessedAudioForSource(
        ProjectArtifact processedArtifact,
        ProjectArtifact sourceArtifact)
    {
        if (processedArtifact.Kind != ArtifactKind.SpeechProcessedAudio)
        {
            return false;
        }

        return TryGetProvenanceValue(processedArtifact.Provenance, "source", out string? sourceId)
            && Guid.TryParse(sourceId, out Guid parsedSourceId)
            && parsedSourceId == sourceArtifact.Id;
    }

    public static ProjectArtifact? GetAcceptedSpeechEnhancedAudio(
        IReadOnlyList<ProjectArtifact> artifacts,
        IReadOnlyList<StageRunRecord>? stageRuns) =>
        GetAcceptedStageAudio(artifacts, stageRuns, StageNames.SpeechEnhancement, ArtifactKind.SpeechEnhancedAudio);

    private static ProjectArtifact? GetAcceptedStageAudio(
        IReadOnlyList<ProjectArtifact> artifacts,
        IReadOnlyList<StageRunRecord>? stageRuns,
        string stageName,
        ArtifactKind kind)
    {
        if (stageRuns is null)
        {
            return null;
        }

        // Only the latest completed producer is accepted. An earlier producer's artifact
        // must not resurface when the newest completed run produced no matching output
        // (for example, every preparation decision failed a guardrail).
        StageRunRecord? latestCompletedRun = stageRuns
            .Where(run =>
                string.Equals(run.StageName, stageName, StringComparison.OrdinalIgnoreCase) &&
                run.Status == StageRunStatus.Completed)
            .OrderByDescending(static run => run.CompletedAtUtc ?? run.StartedAtUtc)
            .ThenByDescending(static run => run.Id)
            .FirstOrDefault();
        if (latestCompletedRun is null)
        {
            return null;
        }

        return artifacts
            .Where(artifact =>
                artifact.Kind == kind &&
                artifact.StageRunId == latestCompletedRun.Id)
            .OrderByDescending(static artifact => artifact.CreatedAtUtc)
            .FirstOrDefault();
    }

    public static ProjectArtifact? ResolveStageProcessedAudioArtifact(
        IReadOnlyList<ProjectArtifact> artifacts,
        string stageName,
        Guid? stageRunId = null) =>
        artifacts
            .Where(artifact =>
                artifact.Kind == ArtifactKind.SpeechProcessedAudio &&
                (stageRunId is null || artifact.StageRunId == stageRunId) &&
                artifact.Provenance?.Contains($"stage={stageName}", StringComparison.OrdinalIgnoreCase) == true)
            .OrderByDescending(static artifact => artifact.CreatedAtUtc)
            .FirstOrDefault();

    public static StemAudioRoute BuildStemAudioRoute(
        IReadOnlyList<ProjectArtifact> artifacts,
        IReadOnlyList<StageRunRecord>? stageRuns)
    {
        ProjectArtifact? asrArtifact = ResolveAsrAudioArtifact(artifacts, stageRuns);
        ProjectArtifact? vocalsArtifact = GetLatestAcceptedVocalStem(artifacts, stageRuns);
        ProjectArtifact? mixSourceArtifact = GetLatestAcceptedAmbianceStem(artifacts, stageRuns)
            ?? GetLatestArtifactByKind(artifacts, ArtifactKind.NormalizedAudio);
        string asrRelativePath = asrArtifact?.RelativePath ?? ProjectArtifactPaths.NormalizedAudioRelativePath;
        string mixRelativePath = mixSourceArtifact?.RelativePath ?? ProjectArtifactPaths.NormalizedAudioRelativePath;

        bool usesStems = vocalsArtifact is not null ||
                         mixSourceArtifact?.Kind is ArtifactKind.Ambiance;
        string? warning = null;
        if (HasLegacySeparatorStem(artifacts))
        {
            warning = LegacyStemWarning;
            if (!usesStems)
            {
                warning += " Preview, export, transcription, and reference extraction will use the original mix until current separation stems exist.";
            }
        }
        else if (usesStems)
        {
            warning = null;
        }
        else if (HasDialogueIsolationUnavailableDegradation(artifacts))
        {
            warning = DialogueIsolationUnavailableMessage;
        }

        return new StemAudioRoute(
            asrRelativePath,
            mixRelativePath,
            warning);
    }

    private static bool HasLegacySeparatorStem(IReadOnlyList<ProjectArtifact> artifacts) =>
        artifacts.Any(IsLegacySeparatorStem);

    private static bool IsLegacySeparatorStem(ProjectArtifact artifact) =>
        (artifact.Kind is ArtifactKind.Vocals or ArtifactKind.Ambiance) &&
        !string.IsNullOrWhiteSpace(artifact.Provenance) &&
        (artifact.Provenance.Contains(HushDialogueStemProvenance, StringComparison.OrdinalIgnoreCase) ||
            artifact.Provenance.Contains("model=hush-dialogue", StringComparison.OrdinalIgnoreCase));

    // A producer is accepted only after all required metadata was saved. Select that
    // producer as a unit, including optional stems, rather than combining timestamps.
    internal static IReadOnlyList<ProjectArtifact> GetAcceptedStemArtifacts(
        IReadOnlyList<ProjectArtifact> artifacts,
        IReadOnlyList<StageRunRecord>? stageRuns)
    {
        if (stageRuns is null)
        {
            return [];
        }

        foreach (StageRunRecord run in stageRuns
                     .Where(static run => run.StageName == StageNames.Separation && run.Status == StageRunStatus.Completed)
                     .OrderByDescending(static run => run.CompletedAtUtc ?? run.StartedAtUtc)
                     .ThenByDescending(static run => run.Id))
        {
            foreach (IGrouping<Guid, ProjectArtifact> group in artifacts
                         .Where(artifact => artifact.ProjectId == run.ProjectId && artifact.StageRunId == run.Id)
                         .GroupBy(static artifact => artifact.MediaAssetId))
            {
                ProjectArtifact[] required = group.Where(IsAcceptedCurrentStem).ToArray();
                if (!required.Any(static artifact => artifact.Kind == ArtifactKind.Vocals) ||
                    !required.Any(static artifact => artifact.Kind == ArtifactKind.Ambiance))
                {
                    continue;
                }

                return group.Where(static artifact => IsAcceptedCurrentStem(artifact) ||
                        artifact.Kind is ArtifactKind.Music or ArtifactKind.SoundEffects)
                    .OrderByDescending(static artifact => artifact.CreatedAtUtc)
                    .ThenByDescending(static artifact => artifact.Id)
                    .DistinctBy(static artifact => artifact.Kind)
                    .ToArray();
            }
        }

        return [];
    }

    private static bool IsAcceptedCurrentStem(ProjectArtifact artifact) =>
        (artifact.Kind is ArtifactKind.Vocals or ArtifactKind.Ambiance) &&
        !string.IsNullOrWhiteSpace(artifact.Provenance) &&
        (artifact.Provenance.Contains(SpleeterStemProvenance, StringComparison.OrdinalIgnoreCase) ||
            artifact.Provenance.Contains("engine_family=spleeter", StringComparison.OrdinalIgnoreCase) ||
            artifact.Provenance.Contains("model=spleeter", StringComparison.OrdinalIgnoreCase) ||
            artifact.Provenance.Contains("model=spleeter-2stems", StringComparison.OrdinalIgnoreCase) ||
            artifact.Provenance.Contains("engine_family=sepformer", StringComparison.OrdinalIgnoreCase) ||
            artifact.Provenance.Contains("model=sepformer", StringComparison.OrdinalIgnoreCase) ||
            artifact.Provenance.Contains("engine_family=sam-audio", StringComparison.OrdinalIgnoreCase) ||
            artifact.Provenance.Contains("model=sam-audio", StringComparison.OrdinalIgnoreCase));

    private static bool HasDialogueIsolationUnavailableDegradation(IReadOnlyList<ProjectArtifact> artifacts) =>
        artifacts
            .Where(static artifact => artifact.Kind == ArtifactKind.PipelineDegradation)
            .OrderByDescending(static artifact => artifact.CreatedAtUtc)
            .Any(static artifact =>
                string.Equals(artifact.DegradationCode, DialogueIsolationUnavailableCode, StringComparison.OrdinalIgnoreCase));

    private static ProjectArtifact? ResolveLatestCompletedAudioPreparationAsrArtifact(
        IReadOnlyList<ProjectArtifact> artifacts,
        IReadOnlyList<StageRunRecord>? stageRuns)
    {
        StageRunRecord? stageRun = GetLatestAudioPreparationRun(stageRuns);
        if (stageRun is null)
        {
            return null;
        }

        if (stageRun.Status != StageRunStatus.Completed)
        {
            return null;
        }

        SpeechAudioSourceKind? selectedSourceKind = ResolveSelectedSourceKind(artifacts, stageRun.Id);
        if (selectedSourceKind is SpeechAudioSourceKind.VocalStem &&
            GetLatestAcceptedVocalStem(artifacts, stageRuns) is null)
        {
            return GetLatestArtifactByKind(artifacts, ArtifactKind.NormalizedAudio);
        }

        ProjectArtifact? processedArtifact = ResolveStageProcessedAudioArtifact(artifacts, AsrStageName, stageRun.Id);
        if (processedArtifact is not null)
        {
            return processedArtifact;
        }

        return selectedSourceKind switch
        {
            SpeechAudioSourceKind.FullMix => GetLatestArtifactByKind(artifacts, ArtifactKind.NormalizedAudio),
            SpeechAudioSourceKind.VocalStem => GetLatestAcceptedVocalStem(artifacts, stageRuns)
                ?? GetLatestArtifactByKind(artifacts, ArtifactKind.NormalizedAudio),
            _ => null
        };
    }

    private static StageRunRecord? GetLatestAudioPreparationRun(IReadOnlyList<StageRunRecord>? stageRuns) =>
        stageRuns?
            .Where(static stageRun =>
                string.Equals(stageRun.StageName, StageNames.AudioPreparation, StringComparison.OrdinalIgnoreCase) &&
                stageRun.Status == StageRunStatus.Completed)
            .OrderByDescending(static stageRun => stageRun.CompletedAtUtc ?? stageRun.StartedAtUtc)
            .FirstOrDefault();

    private static SpeechAudioSourceKind? ResolveSelectedSourceKind(
        IReadOnlyList<ProjectArtifact> artifacts,
        Guid stageRunId)
    {
        ProjectArtifact? analysisArtifact = artifacts
            .Where(artifact =>
                artifact.Kind == ArtifactKind.AudioQualityAnalysis &&
                artifact.StageRunId == stageRunId)
            .OrderByDescending(static artifact => artifact.CreatedAtUtc)
            .FirstOrDefault();

        if (TryGetProvenanceValue(analysisArtifact?.Provenance, SelectedSourceProvenanceKey, out string? selectedSource) &&
            Enum.TryParse(selectedSource, ignoreCase: true, out SpeechAudioSourceKind sourceKind))
        {
            return sourceKind;
        }

        return null;
    }

    internal static bool TryGetProvenanceValue(string? provenance, string key, out string? value)
    {
        value = null;
        if (string.IsNullOrWhiteSpace(provenance))
        {
            return false;
        }

        foreach (string rawPart in provenance.Split(';', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries))
        {
            string part = rawPart;
            int namespaceSeparator = part.LastIndexOf(':');
            if (namespaceSeparator >= 0)
            {
                part = part[(namespaceSeparator + 1)..];
            }

            int valueSeparator = part.IndexOf('=');
            if (valueSeparator <= 0)
            {
                continue;
            }

            string candidateKey = part[..valueSeparator];
            if (!string.Equals(candidateKey, key, StringComparison.OrdinalIgnoreCase))
            {
                continue;
            }

            value = part[(valueSeparator + 1)..];
            return true;
        }

        return false;
    }

    public static IReadOnlyList<TranscriptSegment> ApplySingleSpeakerDefaultAssignments(
        IReadOnlyList<TranscriptSegment> segments,
        IReadOnlyList<ProjectSpeaker> speakers)
    {
        if (segments.Count == 0 || speakers.Count != 1)
        {
            return segments;
        }

        Guid defaultSpeakerId = speakers[0].Id;
        return segments
            .OrderBy(segment => segment.SegmentIndex)
            .Select(segment => segment.SpeakerId is Guid || segment.SpeakerAssignmentOrigin == SpeakerAssignmentOrigin.Manual
                ? segment
                : segment with
                {
                    SpeakerId = defaultSpeakerId,
                    SpeakerAssignmentOrigin = SpeakerAssignmentOrigin.Automatic
                })
            .ToArray();
    }

    public static (string Left, string Right) SplitSegmentText(string text)
    {
        string trimmed = text.Trim();
        if (trimmed.Length == 0)
        {
            return (string.Empty, string.Empty);
        }

        int midpoint = trimmed.Length / 2;
        int splitIndex = trimmed.IndexOf(' ', midpoint);
        if (splitIndex < 0)
        {
            splitIndex = trimmed.LastIndexOf(' ', midpoint);
        }

        if (splitIndex <= 0 || splitIndex >= trimmed.Length - 1)
        {
            return (trimmed, string.Empty);
        }

        return (trimmed[..splitIndex].Trim(), trimmed[(splitIndex + 1)..].Trim());
    }

    public static bool ShouldPreserveWords(TranscriptSegment segment, string newText) =>
        string.Equals(segment.Text, newText, StringComparison.Ordinal);

    public static IReadOnlyList<TranscriptWord> CreateTranscriptWords(
        IReadOnlyList<RecognizedTranscriptWord> words) =>
        words
            .OrderBy(word => word.WordIndex)
            .Select((word, index) => TranscriptWord.Create(
                index,
                word.StartSeconds,
                word.EndSeconds,
                word.Text,
                word.Confidence))
            .ToArray();

    public static IReadOnlyList<TranscriptWord> CloneWords(
        IReadOnlyList<TranscriptWord> words) =>
        ReindexWords(words);

    public static IReadOnlyList<TranscriptWord> CloneWordsInRange(
        IReadOnlyList<TranscriptWord> words,
        double startSeconds,
        double endSeconds) =>
        ReindexWords(words.Where(word => word.StartSeconds >= startSeconds && word.EndSeconds <= endSeconds));

    public static IReadOnlyList<TranscriptWord> CloneMergedWords(
        IReadOnlyList<TranscriptSegment> segments) =>
        ReindexWords(segments.SelectMany(segment => segment.Words).OrderBy(word => word.StartSeconds));

    private static IReadOnlyList<TranscriptWord> ReindexWords(IEnumerable<TranscriptWord> words) =>
        words
            .OrderBy(word => word.StartSeconds)
            .Select((word, index) => TranscriptWord.Create(
                index,
                word.StartSeconds,
                word.EndSeconds,
                word.Text,
                word.Confidence))
            .ToArray();

    public static (double StartSeconds, double EndSeconds) ResolveRecognizedTiming(
        TranscriptSegment original,
        RecognizedTranscriptSegment recognized)
    {
        double startSeconds = double.IsFinite(recognized.StartSeconds)
            ? recognized.StartSeconds
            : original.StartSeconds;
        double endSeconds = double.IsFinite(recognized.EndSeconds)
            ? recognized.EndSeconds
            : original.EndSeconds;

        if (endSeconds <= startSeconds)
        {
            return (original.StartSeconds, original.EndSeconds);
        }

        return (startSeconds, endSeconds);
    }

    public static string MergeSegmentText(string first, string second)
    {
        if (string.IsNullOrWhiteSpace(first))
        {
            return second.Trim();
        }

        if (string.IsNullOrWhiteSpace(second))
        {
            return first.Trim();
        }

        return $"{first.Trim()} {second.Trim()}";
    }

    public static string? MergeDetectedLanguage(string? first, string? second)
    {
        string? normalizedFirst = NormalizeTranscriptLanguageCode(first);
        string? normalizedSecond = NormalizeTranscriptLanguageCode(second);
        if (normalizedFirst is null)
        {
            return normalizedSecond;
        }

        if (normalizedSecond is null)
        {
            return normalizedFirst;
        }

        return string.Equals(normalizedFirst, normalizedSecond, StringComparison.Ordinal)
            ? normalizedFirst
            : null;
    }

    public static string NormalizeRequiredTranscriptLanguageCode(string languageCode)
    {
        string? normalized = NormalizeTranscriptLanguageCode(languageCode);
        if (normalized is null)
        {
            throw new InvalidOperationException("Set the transcript language before starting translation.");
        }

        return normalized;
    }

    public static string NormalizeTranslationTargetLanguageCode(string targetLanguage)
    {
        string? normalized = NormalizeTranslationTargetLanguageCodeOrNull(targetLanguage);
        if (normalized is null)
        {
            throw new InvalidOperationException("Select a translation target language before starting translation.");
        }

        return normalized;
    }

    public static string? NormalizeTranscriptLanguageCode(string? languageCode)
    {
        string? normalized = TryNormalizeTranscriptLanguageCode(languageCode);
        return normalized is null
            ? null
            : normalized;
    }

    public static string? ResolveDetectedTranscriptLanguage(IReadOnlyList<RecognizedTranscriptSegment> recognizedSegments)
    {
        return recognizedSegments
            .Select(segment => new
            {
                Language = NormalizeTranscriptLanguageCode(segment.DetectedLanguage),
                segment.Text
            })
            .Where(segment => segment.Language is not null &&
                              HasLanguageDetectionEvidence(segment.Language, segment.Text))
            .Select(segment => segment.Language)
            .GroupBy(language => language!, StringComparer.Ordinal)
            .OrderByDescending(static group => group.Count())
            .ThenBy(static group => group.Key, StringComparer.Ordinal)
            .Select(static group => group.Key)
            .FirstOrDefault();
    }

    public static string? ResolveDetectedTranscriptLanguage(IReadOnlyList<TranscriptSegment> transcriptSegments)
    {
        return transcriptSegments
            .Select(segment => new
            {
                Language = NormalizeTranscriptLanguageCode(segment.DetectedLanguage),
                segment.Text
            })
            .Where(segment => segment.Language is not null &&
                              HasLanguageDetectionEvidence(segment.Language, segment.Text))
            .Select(segment => segment.Language)
            .GroupBy(language => language!, StringComparer.Ordinal)
            .OrderByDescending(static group => group.Count())
            .ThenBy(static group => group.Key, StringComparer.Ordinal)
            .Select(static group => group.Key)
            .FirstOrDefault();
    }

    public static string? TryNormalizeTranscriptLanguageCode(string? languageCode) =>
        NormalizeLanguageCodeOrNull(languageCode);

    public static string? NormalizeLanguageCodeOrNull(string? languageCode)
    {
        if (string.IsNullOrWhiteSpace(languageCode))
        {
            return null;
        }

        string normalized = languageCode.Trim().Replace('_', '-').ToLowerInvariant();
        int separatorIndex = normalized.IndexOf('-');
        if (separatorIndex > 0)
        {
            normalized = normalized[..separatorIndex];
        }

        return normalized.Length == 0 ? null : normalized;
    }

    public static bool HasTranscribedSpeechText(string? text) =>
        !string.IsNullOrWhiteSpace(text);

    private static bool HasLanguageDetectionEvidence(string language, string? text)
    {
        if (!HasTranscribedSpeechText(text))
        {
            return false;
        }

        ScriptCounts counts = CountScripts(text!);
        if (counts.Letters == 0)
        {
            return false;
        }

        return language switch
        {
            "zh" => HasExpectedScriptEvidence(counts.Cjk, counts.Latin),
            "ja" => HasExpectedScriptEvidence(counts.Cjk + counts.Kana, counts.Latin),
            "ko" => HasExpectedScriptEvidence(counts.Hangul, counts.Latin),
            _ => true
        };
    }

    private static bool HasExpectedScriptEvidence(int expectedScriptLetters, int latinLetters) =>
        expectedScriptLetters > 0 && latinLetters <= expectedScriptLetters * 3;

    private static ScriptCounts CountScripts(string text)
    {
        int letters = 0;
        int latin = 0;
        int cjk = 0;
        int kana = 0;
        int hangul = 0;

        foreach (char character in text)
        {
            if (!char.IsLetter(character))
            {
                continue;
            }

            letters++;
            if (IsLatin(character))
            {
                latin++;
            }
            else if (IsCjk(character))
            {
                cjk++;
            }
            else if (IsKana(character))
            {
                kana++;
            }
            else if (IsHangul(character))
            {
                hangul++;
            }
        }

        return new ScriptCounts(letters, latin, cjk, kana, hangul);
    }

    private static bool IsLatin(char character) =>
        character is (>= 'A' and <= 'Z') or
            (>= 'a' and <= 'z') or
            (>= '\u00C0' and <= '\u024F') or
            (>= '\u1E00' and <= '\u1EFF');

    private static bool IsCjk(char character) =>
        character is (>= '\u3400' and <= '\u4DBF') or
            (>= '\u4E00' and <= '\u9FFF') or
            (>= '\uF900' and <= '\uFAFF');

    private static bool IsKana(char character) =>
        character is (>= '\u3040' and <= '\u30FF') or
            (>= '\u31F0' and <= '\u31FF');

    private static bool IsHangul(char character) =>
        character is (>= '\uAC00' and <= '\uD7AF') or
            (>= '\u1100' and <= '\u11FF') or
            (>= '\u3130' and <= '\u318F');

    private sealed record ScriptCounts(int Letters, int Latin, int Cjk, int Kana, int Hangul);

    public static string? ResolveSelectedTranslationTargetLanguage(
        string? sourceLanguage,
        string? requestedTargetLanguage,
        IReadOnlyList<TranslationTargetLanguageOption> supportedTargetLanguages)
    {
        if (supportedTargetLanguages.Count == 0)
        {
            return NormalizeTranslationTargetLanguageCodeOrNull(requestedTargetLanguage);
        }

        string? normalizedRequested = NormalizeTranslationTargetLanguageCodeOrNull(requestedTargetLanguage);
        if (normalizedRequested is not null &&
            supportedTargetLanguages.Any(option => string.Equals(option.LanguageCode, normalizedRequested, StringComparison.Ordinal)))
        {
            return normalizedRequested;
        }

        TranslationTargetLanguageOption? preferred = supportedTargetLanguages
            .FirstOrDefault(option => IsPreferredDefaultTarget(sourceLanguage, option.LanguageCode));
        return preferred?.LanguageCode ?? supportedTargetLanguages[0].LanguageCode;
    }

    private static bool IsPreferredDefaultTarget(string? sourceLanguage, string targetLanguage)
    {
        string? normalizedSource = NormalizeTranscriptLanguageCode(sourceLanguage);
        string? normalizedTarget = NormalizeTranslationTargetLanguageCodeOrNull(targetLanguage);
        return normalizedSource switch
        {
            EnglishLanguageCode => normalizedTarget == SpanishLanguageCode,
            SpanishLanguageCode => normalizedTarget == EnglishLanguageCode,
            _ => false
        };
    }

    public static string? NormalizeTranslationTargetLanguageCodeOrNull(string? targetLanguage) =>
        NormalizeLanguageCodeOrNull(targetLanguage);

    public static IReadOnlySet<int> BuildStaleTranslatedSegmentIndices(
        TranscriptRevision? currentRevision,
        IReadOnlyList<TranscriptSegment> transcriptSegments,
        TranslationRevision? currentTranslationRevision,
        IReadOnlyList<TranslatedSegment> translatedSegments)
    {
        if (currentRevision is null || currentTranslationRevision is null)
        {
            return new HashSet<int>();
        }

        if (translatedSegments.Count == 0)
        {
            return transcriptSegments.Select(segment => segment.SegmentIndex).ToHashSet();
        }

        Dictionary<int, TranscriptSegment> sourceSegmentsByIndex = transcriptSegments
            .ToDictionary(segment => segment.SegmentIndex);
        var stale = new HashSet<int>();
        var translatedSegmentIndices = new HashSet<int>();
        foreach (TranslatedSegment translatedSegment in translatedSegments)
        {
            translatedSegmentIndices.Add(translatedSegment.SegmentIndex);
            if (!sourceSegmentsByIndex.TryGetValue(translatedSegment.SegmentIndex, out TranscriptSegment? sourceSegment))
            {
                stale.Add(translatedSegment.SegmentIndex);
                continue;
            }

            string sourceHash = ComputeSourceSegmentHash(sourceSegment);
            if (!string.Equals(sourceHash, translatedSegment.SourceSegmentHash, StringComparison.Ordinal))
            {
                stale.Add(translatedSegment.SegmentIndex);
            }
        }

        foreach (TranscriptSegment sourceSegment in sourceSegmentsByIndex.Values)
        {
            if (!translatedSegmentIndices.Contains(sourceSegment.SegmentIndex))
            {
                stale.Add(sourceSegment.SegmentIndex);
            }
        }

        return stale;
    }

    public static string ComputeSourceSegmentHash(TranscriptSegment segment)
    {
        string payload = string.Join(
            '\u001f',
            segment.SegmentIndex.ToString(System.Globalization.CultureInfo.InvariantCulture),
            segment.StartSeconds.ToString("R", System.Globalization.CultureInfo.InvariantCulture),
            segment.EndSeconds.ToString("R", System.Globalization.CultureInfo.InvariantCulture),
            segment.Text);
        byte[] hash = SHA256.HashData(Encoding.UTF8.GetBytes(payload));
        return Convert.ToHexString(hash).ToLowerInvariant();
    }

    public static TranscriptRegionPlan BuildTranscriptRegionPlan(
        IReadOnlyList<SpeechRegion> vadRegions,
        DiarizationResult? diarizationResult,
        double durationSeconds)
    {
        if (diarizationResult is null || diarizationResult.Turns.Count == 0)
        {
            return new TranscriptRegionPlan(
                vadRegions.OrderBy(static region => region.Index).ToArray(),
                new Dictionary<int, Guid>());
        }

        var drafts = new List<TranscriptRegionDraft>();
        foreach (SpeakerTurn turn in diarizationResult.Turns.OrderBy(static turn => turn.StartSeconds))
        {
            double start = Math.Max(0d, turn.StartSeconds);
            double end = Math.Min(durationSeconds, turn.EndSeconds);
            if (end <= start)
            {
                continue;
            }

            if (drafts.Count > 0)
            {
                TranscriptRegionDraft previous = drafts[^1];
                double gapSeconds = start - previous.EndSeconds;
                double mergedDurationSeconds = end - previous.StartSeconds;
                if (previous.SpeakerId == turn.SpeakerId &&
                    gapSeconds <= DiarizedTranscriptMergeGapSeconds &&
                    mergedDurationSeconds <= MaxDiarizedTranscriptRegionSeconds)
                {
                    drafts[^1] = previous with
                    {
                        EndSeconds = Math.Max(previous.EndSeconds, end),
                        OriginalEndSeconds = Math.Max(previous.OriginalEndSeconds, end)
                    };
                    continue;
                }
            }

            drafts.Add(new TranscriptRegionDraft(start, end, turn.SpeakerId, start, end));
        }

        IReadOnlyList<TranscriptRegionDraft> expandedDrafts = ExpandTranscriptRegionDrafts(drafts, durationSeconds);
        SpeechRegion[] regions = expandedDrafts
            .Select((draft, index) => new SpeechRegion(index, draft.StartSeconds, draft.EndSeconds))
            .ToArray();
        Dictionary<int, Guid> speakerIdsByIndex = expandedDrafts
            .Select((draft, index) => new { Index = index, draft.SpeakerId })
            .ToDictionary(entry => entry.Index, entry => entry.SpeakerId);

        return regions.Length == 0
            ? new TranscriptRegionPlan(
                vadRegions.OrderBy(static region => region.Index).ToArray(),
                new Dictionary<int, Guid>())
            : new TranscriptRegionPlan(regions, speakerIdsByIndex);
    }

    private static IReadOnlyList<TranscriptRegionDraft> ExpandTranscriptRegionDrafts(
        IReadOnlyList<TranscriptRegionDraft> drafts,
        double durationSeconds)
    {
        if (drafts.Count == 0)
        {
            return [];
        }

        List<TranscriptRegionDraft> expandedDrafts = drafts
            .Select(draft => draft with
            {
                StartSeconds = Math.Max(0d, draft.StartSeconds - DiarizedTranscriptRegionPaddingSeconds),
                EndSeconds = Math.Min(durationSeconds, draft.EndSeconds + DiarizedTranscriptRegionPaddingSeconds)
            })
            .ToList();

        while (expandedDrafts.Count > 1)
        {
            bool overlapResolved = false;
            for (int index = 1; index < expandedDrafts.Count; index++)
            {
                TranscriptRegionDraft previous = expandedDrafts[index - 1];
                TranscriptRegionDraft current = expandedDrafts[index];
                if (current.StartSeconds >= previous.EndSeconds)
                {
                    continue;
                }

                if (current.StartSeconds >= previous.StartSeconds &&
                    current.EndSeconds <= previous.EndSeconds)
                {
                    // A nested turn must not truncate the outer turn or collapse itself to
                    // zero length. Carve the outer turn around the nested span so both
                    // speakers stay represented without losing speech coverage.
                    List<TranscriptRegionDraft> pieces = [];
                    if (current.StartSeconds > previous.StartSeconds)
                    {
                        pieces.Add(previous with { EndSeconds = current.StartSeconds });
                    }

                    pieces.Add(current);
                    if (previous.EndSeconds > current.EndSeconds)
                    {
                        pieces.Add(previous with { StartSeconds = current.EndSeconds });
                    }

                    expandedDrafts.RemoveRange(index - 1, 2);
                    expandedDrafts.InsertRange(index - 1, pieces);
                    expandedDrafts.RemoveAll(static draft => draft.EndSeconds <= draft.StartSeconds);
                    expandedDrafts.Sort(static (left, right) => left.StartSeconds.CompareTo(right.StartSeconds));
                    overlapResolved = true;
                    break;
                }

                double boundary = Math.Clamp(
                    (previous.OriginalEndSeconds + current.OriginalStartSeconds) / 2d,
                    Math.Max(previous.StartSeconds, current.StartSeconds),
                    Math.Min(previous.EndSeconds, current.EndSeconds));
                expandedDrafts[index - 1] = previous with
                {
                    EndSeconds = Math.Min(previous.EndSeconds, boundary)
                };
                expandedDrafts[index] = current with
                {
                    StartSeconds = Math.Max(current.StartSeconds, boundary)
                };
                // A collapsed draft can nest inside the next span and be reinserted unchanged.
                // Drop it before the next scan so planning cannot loop on a zero-width region.
                expandedDrafts.RemoveAll(static draft => draft.EndSeconds <= draft.StartSeconds);
                // A split can move this draft past the next one. Restore start order so the
                // following scan does not clamp an inverted range.
                expandedDrafts.Sort(static (left, right) => left.StartSeconds.CompareTo(right.StartSeconds));
                overlapResolved = true;
                break;
            }

            if (!overlapResolved)
            {
                break;
            }
        }

        return expandedDrafts
            .Where(static draft => draft.EndSeconds > draft.StartSeconds)
            .OrderBy(static draft => draft.StartSeconds)
            .ToArray();
    }

    private sealed record TranscriptRegionDraft(
        double StartSeconds,
        double EndSeconds,
        Guid SpeakerId,
        double OriginalStartSeconds,
        double OriginalEndSeconds);
}

public sealed record StemAudioRoute(
    string AsrAudioRelativePath,
    string MixSourceAudioRelativePath,
    string? WarningMessage);
