using System.Collections.Concurrent;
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
            ? GetAsrForKnownRevision(map, sourceRevisionId)
            : null;
        if (sourceTranscriptRevisionId is Guid knownSourceRevisionId &&
            map.AsrTranscriptRevisionId is null && map.Asr is { Count: > 0 } legacyAsr)
        {
            revisionMaps[knownSourceRevisionId] = new Dictionary<int, Guid>(legacyAsr);
        }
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
        IReadOnlyDictionary<int, Guid>? sourceAsr = GetAsrForKnownRevision(map, sourceTranscriptRevisionId);
        if (sourceAsr is null)
        {
            return normalized;
        }

        Dictionary<Guid, IReadOnlyDictionary<int, Guid>> revisionMaps = GetRevisionMapsWithCurrentSnapshot(map);
        revisionMaps[sourceTranscriptRevisionId] = new Dictionary<int, Guid>(sourceAsr);
        if (map.AsrTranscriptRevisionId is null && map.Asr is { Count: > 0 } legacyAsr)
        {
            revisionMaps[sourceTranscriptRevisionId] = new Dictionary<int, Guid>(legacyAsr);
        }
        var revisedAsr = new Dictionary<int, Guid>();
        foreach (TranscriptSegment revisedSegment in revisedSegments)
        {
            TranscriptSegment[] overlappingSourceSegments = GetCorrespondingSourceSegments(sourceSegments, revisedSegment);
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

    private static IReadOnlyDictionary<int, Guid>? GetAsrForKnownRevision(SegmentStageRunMap map, Guid transcriptRevisionId) =>
        map.GetAsrForRevision(transcriptRevisionId) ??
        (map.AsrTranscriptRevisionId is null ? map.Asr : null);

    private static TranscriptSegment[] GetCorrespondingSourceSegments(
        IReadOnlyList<TranscriptSegment> sourceSegments,
        TranscriptSegment revisedSegment)
    {
        TranscriptSegment[] overlapping = sourceSegments
            .Where(source => Math.Min(source.EndSeconds, revisedSegment.EndSeconds) >
                Math.Max(source.StartSeconds, revisedSegment.StartSeconds))
            .ToArray();
        if (overlapping.Length > 0 || revisedSegment.StartSeconds != revisedSegment.EndSeconds)
        {
            return overlapping;
        }

        TranscriptSegment[] exactPoints = sourceSegments
            .Where(source => source.StartSeconds == revisedSegment.StartSeconds &&
                source.EndSeconds == revisedSegment.EndSeconds)
            .ToArray();
        if (exactPoints.Length > 0)
        {
            return exactPoints;
        }

        return sourceSegments
            .Where(source => source.StartSeconds <= revisedSegment.StartSeconds &&
                revisedSegment.StartSeconds <= source.EndSeconds)
            .ToArray();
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

        await UpdateUiSettingsAsync(
            artifactStore,
            project,
            transcriptLanguage,
            _ => settings.Normalize(),
            cancellationToken).ConfigureAwait(false);
    }

    public static Task UpdateUiSettingsAsync(
        IArtifactStore artifactStore,
        TrackdubProject project,
        string? transcriptLanguage,
        Func<ProjectUiSettings?, ProjectUiSettings> update,
        CancellationToken cancellationToken)
    {
        ArgumentNullException.ThrowIfNull(artifactStore);
        ArgumentNullException.ThrowIfNull(project);
        ArgumentNullException.ThrowIfNull(update);
        return ProjectManifestUpdateLock.UpdateAsync(
            artifactStore,
            project,
            transcriptLanguage,
            manifest => manifest.WithUiSettings(update(manifest.UiSettings).Normalize()),
            cancellationToken);
    }
}

/// <summary>Serializes manifest read-modify-write operations for the same project artifact path.</summary>
public static class ProjectManifestUpdateLock
{
    private static readonly StringComparer PathComparer = OperatingSystem.IsWindows() || OperatingSystem.IsMacOS()
        ? StringComparer.OrdinalIgnoreCase
        : StringComparer.Ordinal;
    private static readonly ConcurrentDictionary<string, SemaphoreSlim> Gates = new(PathComparer);

    public static async Task<ProjectManifest> UpdateAsync(
        IArtifactStore artifactStore,
        TrackdubProject project,
        string? transcriptLanguage,
        Func<ProjectManifest, ProjectManifest> update,
        CancellationToken cancellationToken)
    {
        ArgumentNullException.ThrowIfNull(artifactStore);
        ArgumentNullException.ThrowIfNull(project);
        ArgumentNullException.ThrowIfNull(update);

        string manifestPath = Path.GetFullPath(artifactStore.GetPath(ProjectArtifactPaths.ManifestRelativePath));
        SemaphoreSlim gate = Gates.GetOrAdd(manifestPath, static _ => new SemaphoreSlim(1, 1));
        await gate.WaitAsync(cancellationToken).ConfigureAwait(false);
        try
        {
            ProjectManifest? manifest = await artifactStore
                .ReadJsonAsync<ProjectManifest>(ProjectArtifactPaths.ManifestRelativePath, cancellationToken)
                .ConfigureAwait(false);
            ProjectManifest updated = update(manifest ?? ProjectManifest.FromProject(project, transcriptLanguage));
            await artifactStore.WriteJsonAsync(
                ProjectArtifactPaths.ManifestRelativePath,
                updated,
                cancellationToken).ConfigureAwait(false);
            return updated;
        }
        finally
        {
            gate.Release();
        }
    }
}
