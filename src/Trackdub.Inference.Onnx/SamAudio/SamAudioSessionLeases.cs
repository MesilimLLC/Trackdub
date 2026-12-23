using Microsoft.ML.OnnxRuntime;

namespace Trackdub.Inference.Onnx.SamAudio;

/// <summary>
/// Holds at most one pooled session lease at a time. Opening a different graph releases the current lease first, so the
/// session pool's memory admission is never asked to fit two of this engine's graphs while a lease is pinned (an idle
/// session can be evicted; a held one cannot). The provider must stay the same across graphs.
/// </summary>
/// <param name="requiredProvider">When set, a session on any other provider fails before it runs.</param>
/// <param name="released">Called each time a held lease has been given back.</param>
internal sealed class SamAudioSessionLeases(
    Func<SamAudioGraph, OnnxExecutionSessionFactory.SingleSessionLease> lease,
    string? requiredProvider = null,
    Action? released = null) : IDisposable
{
    private SamAudioGraph? current;
    private OnnxExecutionSessionFactory.SingleSessionLease? held;

    public string? SelectedProvider { get; private set; }

    public string? BootstrapDetail { get; private set; }

    public InferenceSession Open(SamAudioGraph graph)
    {
        if (held is not null && current == graph)
        {
            return held.Session;
        }

        Release();
        OnnxExecutionSessionFactory.SingleSessionLease next = lease(graph);
        try
        {
            EnsureRequiredProvider(next);
            EnsureSameProvider(SelectedProvider, next.SelectedProvider);
        }
        catch (InvalidOperationException)
        {
            next.Dispose();
            throw;
        }

        SelectedProvider ??= next.SelectedProvider;
        BootstrapDetail ??= next.BootstrapDetail;
        held = next;
        current = graph;
        return next.Session;
    }

    public void Dispose() => Release();

    private void Release()
    {
        if (held is null)
        {
            return;
        }

        held.Dispose();
        held = null;
        released?.Invoke();
    }

    private void EnsureRequiredProvider(OnnxExecutionSessionFactory.SingleSessionLease next)
    {
        if (requiredProvider is not null && !string.Equals(requiredProvider, next.SelectedProvider, StringComparison.Ordinal))
        {
            throw new InvalidOperationException(
                $"The session was created on {next.SelectedProvider} instead of {requiredProvider}. {next.BootstrapDetail}");
        }
    }

    /// <summary>Honest provider check: the graphs must agree rather than report one provider for mixed execution.</summary>
    internal static void EnsureSameProvider(string? established, string observed)
    {
        if (established is not null && !string.Equals(established, observed, StringComparison.Ordinal))
        {
            throw new InvalidOperationException(
                $"SAM-Audio session provider changed mid-separation ({established} -> {observed}); "
                + "refusing to report one provider for mixed execution.");
        }
    }
}
