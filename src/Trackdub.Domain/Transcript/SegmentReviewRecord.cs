namespace Trackdub.Domain.Transcript;

/// <summary>Human review decision on a pipeline segment.</summary>
public enum SegmentReviewDecision
{
    Accepted = 1,
    Edited = 2,
    Rejected = 3,
}

/// <summary>
/// A human review decision on one segment of a transcript revision.
/// Keyed by (ProjectId, SourceRevisionId, SegmentId): Accepted produces no new revision,
/// and TranscriptRevision has no parent link, so the source revision is the stable key.
/// Provenance prefers the per-segment stage-run map and falls back to the revision's stage run.
/// </summary>
public sealed record SegmentReviewRecord(
    Guid Id,
    Guid ProjectId,
    Guid SourceRevisionId,
    Guid SegmentId,
    SegmentReviewDecision Decision,
    string OriginalText,
    string? EditedText,
    Guid? SpeakerId,
    Guid? StageRunId,
    DateTimeOffset CreatedAtUtc,
    DateTimeOffset UpdatedAtUtc,
    int SchemaVersion)
{
    public const int CurrentVersion = 1;

    public static SegmentReviewRecord Create(
        Guid projectId,
        Guid sourceRevisionId,
        Guid segmentId,
        SegmentReviewDecision decision,
        string originalText,
        string? editedText,
        Guid? speakerId,
        Guid? stageRunId)
    {
        if (projectId == Guid.Empty)
        {
            throw new ArgumentException("Project id is required.", nameof(projectId));
        }

        if (sourceRevisionId == Guid.Empty)
        {
            throw new ArgumentException("Source revision id is required.", nameof(sourceRevisionId));
        }

        if (segmentId == Guid.Empty)
        {
            throw new ArgumentException("Segment id is required.", nameof(segmentId));
        }

        ArgumentException.ThrowIfNullOrWhiteSpace(originalText);
        ValidateDecision(decision, editedText, nameof(editedText));

        DateTimeOffset now = DateTimeOffset.UtcNow;
        return new SegmentReviewRecord(
            Guid.NewGuid(),
            projectId,
            sourceRevisionId,
            segmentId,
            decision,
            originalText,
            editedText,
            speakerId,
            stageRunId,
            now,
            now,
            CurrentVersion);
    }

    /// <summary>Records a repeated decision on the same key, preserving Id and CreatedAtUtc.</summary>
    public SegmentReviewRecord WithDecision(
        SegmentReviewDecision decision,
        string originalText,
        string? editedText,
        Guid? speakerId,
        Guid? stageRunId)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(originalText);
        ValidateDecision(decision, editedText, nameof(editedText));
        return this with
        {
            Decision = decision,
            OriginalText = originalText,
            EditedText = editedText,
            SpeakerId = speakerId,
            StageRunId = stageRunId,
            UpdatedAtUtc = DateTimeOffset.UtcNow,
        };
    }

    private static void ValidateDecision(SegmentReviewDecision decision, string? editedText, string parameterName)
    {
        if (!Enum.IsDefined(decision))
        {
            throw new ArgumentOutOfRangeException(nameof(decision), decision, "Review decision is invalid.");
        }

        if (decision == SegmentReviewDecision.Edited && string.IsNullOrWhiteSpace(editedText))
        {
            throw new ArgumentException("An edited review decision requires non-empty edited text.", parameterName);
        }

        if (decision != SegmentReviewDecision.Edited && !string.IsNullOrWhiteSpace(editedText))
        {
            throw new ArgumentException("Only edited review decisions can include edited text.", parameterName);
        }
    }
}
