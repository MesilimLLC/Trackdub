using Trackdub.Contracts.Transcripts;
using Trackdub.Domain.Transcript;

namespace Trackdub.TestDoubles;

public sealed class FakeSegmentReviewRepository : ISegmentReviewRepository
{
    private readonly List<SegmentReviewRecord> records = new();

    public Task<SegmentReviewRecord> UpsertAsync(SegmentReviewRecord record, CancellationToken cancellationToken)
    {
        int existingIndex = records.FindIndex(
            existing => existing.ProjectId == record.ProjectId &&
                        existing.SourceRevisionId == record.SourceRevisionId &&
                        existing.SegmentId == record.SegmentId);
        if (existingIndex >= 0)
        {
            records[existingIndex] = record;
        }
        else
        {
            records.Add(record);
        }

        return Task.FromResult(record);
    }

    public Task<IReadOnlyList<SegmentReviewRecord>> ListByRevisionAsync(
        Guid projectId,
        Guid sourceRevisionId,
        CancellationToken cancellationToken) =>
        Task.FromResult<IReadOnlyList<SegmentReviewRecord>>(
            records
                .Where(record => record.ProjectId == projectId && record.SourceRevisionId == sourceRevisionId)
                .ToArray());

    public Task<IReadOnlyList<SegmentReviewRecord>> ListByProjectAsync(
        Guid projectId,
        CancellationToken cancellationToken) =>
        Task.FromResult<IReadOnlyList<SegmentReviewRecord>>(
            records
                .Where(record => record.ProjectId == projectId)
                .ToArray());
}
