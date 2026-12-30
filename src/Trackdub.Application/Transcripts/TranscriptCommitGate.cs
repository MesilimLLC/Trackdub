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

    /// <summary>For writes keyed by speaker ID. Diarization can hand an ID to another voice while the write
    /// waits, so the speaker's turns must still be the ones the caller was looking at.</summary>
    internal static async Task<TranscriptCommitGate> EnterForSpeakerAsync(
        TranscriptProjectState shown,
        Guid speakerId,
        Func<CancellationToken, Task<TranscriptProjectState>> reopen,
        CancellationToken cancellationToken)
    {
        var commit = new TranscriptCommitGate(shown.ProjectState.Project.Id);
        try
        {
            await commit.EnterAsync(cancellationToken).ConfigureAwait(false);
            TranscriptProjectState latest = await reopen(cancellationToken).ConfigureAwait(false);
            if (!TurnIds(shown, speakerId).SequenceEqual(TurnIds(latest, speakerId)))
            {
                throw new InvalidOperationException("The speaker changed. Reload before saving.");
            }

            return commit;
        }
        catch
        {
            commit.Dispose();
            throw;
        }

        static IEnumerable<Guid> TurnIds(TranscriptProjectState state, Guid id) =>
            state.SpeakerTurns.Where(turn => turn.SpeakerId == id).Select(turn => turn.Id).Order();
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
