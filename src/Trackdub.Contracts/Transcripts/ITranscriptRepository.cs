using Trackdub.Domain.Transcript;
using DomainTranscriptSegment = Trackdub.Domain.Transcript.TranscriptSegment;

namespace Trackdub.Contracts.Transcripts;

/// <summary>The persisted state used to produce an edit. A null revision requires an empty history.</summary>
public sealed record TranscriptWriteExpectation(Guid? RevisionId,
    IReadOnlyList<(Guid Id, Guid? SpeakerId, SpeakerAssignmentOrigin Origin)> Assignments);

public interface ITranscriptRepository
{
    Task<TranscriptRevision?> GetCurrentRevisionAsync(Guid projectId, CancellationToken cancellationToken);

    Task<TranscriptRevision?> GetRevisionAsync(Guid revisionId, CancellationToken cancellationToken);

    Task<IReadOnlyList<DomainTranscriptSegment>> GetSegmentsAsync(Guid transcriptRevisionId, CancellationToken cancellationToken);

    Task<int> GetNextRevisionNumberAsync(Guid projectId, CancellationToken cancellationToken);

    Task SaveRevisionAsync(
        TranscriptRevision revision,
        IReadOnlyList<DomainTranscriptSegment> segments,
        CancellationToken cancellationToken);

    /// <summary>Validate the expected revision and assignments under the same write lock as publication.</summary>
    Task SaveRevisionIfCurrentAsync(
        TranscriptRevision revision,
        IReadOnlyList<DomainTranscriptSegment> segments,
        TranscriptWriteExpectation expected,
        CancellationToken cancellationToken) =>
        throw new NotSupportedException("The repository must support conditional transcript writes.");

    Task ReassignSpeakerAsync(
        Guid projectId,
        Guid sourceSpeakerId,
        Guid targetSpeakerId,
        CancellationToken cancellationToken);

    Task ReassignAndMergeSpeakersAsync(
        Guid projectId,
        Guid sourceSpeakerId,
        Guid targetSpeakerId,
        CancellationToken cancellationToken);
}
