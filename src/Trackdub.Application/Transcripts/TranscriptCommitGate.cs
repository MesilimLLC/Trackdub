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

    public void Dispose() => Interlocked.Exchange(ref held, null)?.Release();
}
