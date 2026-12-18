using Trackdub.Domain.Transcript;

namespace Trackdub.Contracts.Transcripts;

public interface ISegmentReviewRepository
{
    Task<SegmentReviewRecord> UpsertAsync(SegmentReviewRecord record, CancellationToken cancellationToken);

    Task<IReadOnlyList<SegmentReviewRecord>> ListByRevisionAsync(
        Guid projectId,
        Guid sourceRevisionId,
        CancellationToken cancellationToken);

    Task<IReadOnlyList<SegmentReviewRecord>> ListByProjectAsync(
        Guid projectId,
        CancellationToken cancellationToken);
}
