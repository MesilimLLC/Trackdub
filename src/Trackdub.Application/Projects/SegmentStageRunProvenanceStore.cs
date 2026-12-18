using Trackdub.Contracts;
using Trackdub.Contracts.Projects;
using Trackdub.Domain.Projects;
using Trackdub.Domain.Transcript;

namespace Trackdub.Application.Projects;

/// <summary>
/// Persists per-segment stage-run ids in project UI settings so mixed model/provider runs stay attributable.
/// </summary>
public static class SegmentStageRunProvenanceStore
{
    public static ProjectUiSettings RecordTranslationRuns(
        ProjectUiSettings? settings,
        IEnumerable<int> allSegmentIndices,
        IReadOnlySet<int> updatedSegmentIndices,
        Guid stageRunId,
        Guid? revisionStageRunIdForInheritance = null)
    {
        ArgumentNullException.ThrowIfNull(allSegmentIndices);
        ArgumentNullException.ThrowIfNull(updatedSegmentIndices);
        if (stageRunId == Guid.Empty)
        {
            throw new ArgumentException("Stage run id is required.", nameof(stageRunId));
        }

        ProjectUiSettings normalized = settings?.Normalize() ?? new ProjectUiSettings();
        SegmentStageRunMap map = normalized.SegmentStageRuns ?? new SegmentStageRunMap();
        Dictionary<int, Guid> translation = map.Translation is { } existingTranslation
            ? new Dictionary<int, Guid>(existingTranslation)
            : new Dictionary<int, Guid>();

        foreach (int index in allSegmentIndices)
        {
            if (updatedSegmentIndices.Contains(index))
            {
                translation[index] = stageRunId;
            }
            else if (!translation.ContainsKey(index) && revisionStageRunIdForInheritance is Guid inherit && inherit != Guid.Empty)
            {
                translation[index] = inherit;
            }
        }

        return normalized with
        {
            SegmentStageRuns = map with { Translation = translation }
        };
    }

    public static ProjectUiSettings RecordAsrRuns(
        ProjectUiSettings? settings,
        IEnumerable<int> allSegmentIndices,
        IReadOnlySet<int> updatedSegmentIndices,
        Guid stageRunId,
        Guid? revisionStageRunIdForInheritance = null,
        Guid? transcriptRevisionId = null,
        Guid? sourceTranscriptRevisionId = null)
    {
        ArgumentNullException.ThrowIfNull(allSegmentIndices);
        ArgumentNullException.ThrowIfNull(updatedSegmentIndices);
        if (stageRunId == Guid.Empty)
        {
            throw new ArgumentException("Stage run id is required.", nameof(stageRunId));
        }

        ProjectUiSettings normalized = settings?.Normalize() ?? new ProjectUiSettings();
        SegmentStageRunMap map = normalized.SegmentStageRuns ?? new SegmentStageRunMap();
        HashSet<int> validIndices = allSegmentIndices.ToHashSet();
        Dictionary<Guid, IReadOnlyDictionary<int, Guid>> revisionMaps = GetRevisionMapsWithCurrentSnapshot(map);
        IReadOnlyDictionary<int, Guid>? sourceAsr = sourceTranscriptRevisionId is Guid sourceRevisionId
            ? map.GetAsrForRevision(sourceRevisionId)
            : null;
        Dictionary<int, Guid> asr = sourceAsr is not null
            ? sourceAsr.Where(pair => validIndices.Contains(pair.Key)).ToDictionary(pair => pair.Key, pair => pair.Value)
            : new Dictionary<int, Guid>();

        foreach (int index in validIndices)
        {
            if (updatedSegmentIndices.Contains(index))
            {
                asr[index] = stageRunId;
            }
            else if (!asr.ContainsKey(index) && revisionStageRunIdForInheritance is Guid inherit && inherit != Guid.Empty)
            {
                asr[index] = inherit;
            }
        }

        return normalized with
        {
            SegmentStageRuns = map with
            {
                Asr = asr,
                AsrTranscriptRevisionId = transcriptRevisionId is Guid revisionId && revisionId != Guid.Empty
                    ? revisionId
                    : null,
                AsrByTranscriptRevision = revisionMaps,
            }
        };
    }

    public static ProjectUiSettings RecordEditedRevision(
        ProjectUiSettings? settings,
        Guid sourceTranscriptRevisionId,
        Guid transcriptRevisionId,
        IReadOnlyList<TranscriptSegment> sourceSegments,
        IReadOnlyList<TranscriptSegment> revisedSegments)
    {
        ArgumentNullException.ThrowIfNull(sourceSegments);
        ArgumentNullException.ThrowIfNull(revisedSegments);
        if (sourceTranscriptRevisionId == Guid.Empty)
        {
            throw new ArgumentException("Source transcript revision id is required.", nameof(sourceTranscriptRevisionId));
        }

        if (transcriptRevisionId == Guid.Empty)
        {
            throw new ArgumentException("Transcript revision id is required.", nameof(transcriptRevisionId));
        }

        ProjectUiSettings normalized = settings?.Normalize() ?? new ProjectUiSettings();
        SegmentStageRunMap map = normalized.SegmentStageRuns ?? new SegmentStageRunMap();
        IReadOnlyDictionary<int, Guid>? sourceAsr = map.GetAsrForRevision(sourceTranscriptRevisionId);
        if (sourceAsr is null)
        {
            return normalized;
        }

        Dictionary<Guid, IReadOnlyDictionary<int, Guid>> revisionMaps = GetRevisionMapsWithCurrentSnapshot(map);
        revisionMaps[sourceTranscriptRevisionId] = new Dictionary<int, Guid>(sourceAsr);
        var revisedAsr = new Dictionary<int, Guid>();
        foreach (TranscriptSegment revisedSegment in revisedSegments)
        {
            TranscriptSegment[] overlappingSourceSegments = sourceSegments
                .Where(source => Math.Min(source.EndSeconds, revisedSegment.EndSeconds) >
                    Math.Max(source.StartSeconds, revisedSegment.StartSeconds))
                .ToArray();
            if (overlappingSourceSegments.Length == 0)
            {
                continue;
            }

            Guid[] sourceRuns = overlappingSourceSegments
                .Select(source => sourceAsr.TryGetValue(source.SegmentIndex, out Guid runId) ? runId : Guid.Empty)
                .Distinct()
                .ToArray();
            if (sourceRuns.Length == 1 && sourceRuns[0] != Guid.Empty)
            {
                revisedAsr[revisedSegment.SegmentIndex] = sourceRuns[0];
            }
        }

        return normalized with
        {
            SegmentStageRuns = map with
            {
                Asr = revisedAsr,
                AsrTranscriptRevisionId = transcriptRevisionId,
                AsrByTranscriptRevision = revisionMaps,
            }
        };
    }

    private static Dictionary<Guid, IReadOnlyDictionary<int, Guid>> GetRevisionMapsWithCurrentSnapshot(SegmentStageRunMap map)
    {
        var revisionMaps = map.AsrByTranscriptRevision is { } existingMaps
            ? new Dictionary<Guid, IReadOnlyDictionary<int, Guid>>(existingMaps)
            : new Dictionary<Guid, IReadOnlyDictionary<int, Guid>>();
        if (map.AsrTranscriptRevisionId is Guid revisionId && revisionId != Guid.Empty && map.Asr is { Count: > 0 } currentAsr)
        {
            revisionMaps[revisionId] = new Dictionary<int, Guid>(currentAsr);
        }

        return revisionMaps;
    }

    public static Guid? ResolveStageRunId(
        int segmentIndex,
        SegmentStageRunMap? map,
        bool translation,
        Guid? revisionStageRunId)
    {
        IReadOnlyDictionary<int, Guid>? segmentMap = translation ? map?.Translation : map?.Asr;
        if (segmentMap is not null && segmentMap.TryGetValue(segmentIndex, out Guid mapped) && mapped != Guid.Empty)
        {
            return mapped;
        }

        return revisionStageRunId is Guid revisionId && revisionId != Guid.Empty
            ? revisionId
            : null;
    }

    public static async Task PersistUiSettingsAsync(
        IArtifactStore artifactStore,
        TrackdubProject project,
        string? transcriptLanguage,
        ProjectUiSettings settings,
        CancellationToken cancellationToken)
    {
        ArgumentNullException.ThrowIfNull(artifactStore);
        ArgumentNullException.ThrowIfNull(project);
        ArgumentNullException.ThrowIfNull(settings);

        ProjectManifest? manifest = await artifactStore
            .ReadJsonAsync<ProjectManifest>(ProjectArtifactPaths.ManifestRelativePath, cancellationToken)
            .ConfigureAwait(false);
        manifest ??= ProjectManifest.FromProject(project, transcriptLanguage);
        await artifactStore
            .WriteJsonAsync(
                ProjectArtifactPaths.ManifestRelativePath,
                manifest.WithUiSettings(settings.Normalize()),
                cancellationToken)
            .ConfigureAwait(false);
    }
}
