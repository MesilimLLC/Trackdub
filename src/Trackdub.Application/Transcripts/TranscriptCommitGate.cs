using Trackdub.Domain.Transcript;

namespace Trackdub.Application.Transcripts;

/// <summary>Serialize the short publication step across workspaces in this process.
/// A rerun waits only after inference and holds its lease through artifact publication.</summary>
internal sealed class TranscriptCommitGate(Guid projectId) : IDisposable
{
    // Bounded stripes avoid retaining projects after their sessions close.
    private static readonly SemaphoreSlim[] Gates = Enumerable.Range(0, 256)
        .Select(_ => new SemaphoreSlim(1, 1)).ToArray();
    private SemaphoreSlim? held;

    public async Task EnterAsync(CancellationToken cancellationToken)
    {
        var gate = Gates[projectId.GetHashCode() & (Gates.Length - 1)];
        await gate.WaitAsync(cancellationToken).ConfigureAwait(false);
        held = gate;
    }

    internal static (Guid Id, Guid? SpeakerId, SpeakerAssignmentOrigin Origin)[] AssignmentSnapshot(
        IReadOnlyList<TranscriptSegment> segments) => segments.OrderBy(s => s.Id)
            .Select(s => (s.Id, s.SpeakerId, s.SpeakerAssignmentOrigin)).ToArray();

    internal static TranscriptWriteExpectation Expectation(TranscriptProjectState state) =>
        new(state.CurrentTranscriptRevision?.Id,
            state.PersistedSpeakerAssignments ?? AssignmentSnapshot(state.TranscriptSegments));

    internal static async Task<TranscriptWriteExpectation> ReadExpectationAsync(
        ITranscriptRepository repository, Guid projectId, CancellationToken cancellationToken)
    {
        var revision = await repository.GetCurrentRevisionAsync(projectId, cancellationToken).ConfigureAwait(false);
        if (revision is null)
        {
            return new(null, []);
        }

        var segments = await repository.GetSegmentsAsync(revision.Id, cancellationToken).ConfigureAwait(false);
        return new(revision.Id, AssignmentSnapshot(segments));
    }

    internal static async Task EnsureCurrentAsync(
        ITranscriptRepository repository, TranscriptProjectState state, CancellationToken cancellationToken)
    {
        var latest = await repository.GetCurrentRevisionAsync(state.ProjectState.Project.Id, cancellationToken).ConfigureAwait(false);
        if (latest?.Id != state.CurrentTranscriptRevision?.Id)
        {
            throw new InvalidOperationException("The transcript changed. Reload before saving.");
        }

        if (latest is not null)
        {
            // Merges can rewrite speaker assignments in the same revision. Comparing only the
            // revision ID would let a stale edit restore an archived speaker and its old origin.
            var persisted = await repository.GetSegmentsAsync(latest.Id, cancellationToken).ConfigureAwait(false);
            var expected = Expectation(state).Assignments;
            if (!AssignmentSnapshot(persisted).SequenceEqual(expected))
            {
                throw new InvalidOperationException("Transcript speaker assignments changed. Reload before saving.");
            }
        }
    }

    public void Dispose() => Interlocked.Exchange(ref held, null)?.Release();
}
