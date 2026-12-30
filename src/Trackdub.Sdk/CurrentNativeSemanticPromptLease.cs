using System.Collections.Immutable;
using Trackdub.Application.SemanticPrompts;
using Trackdub.Contracts.Pipeline;
using Trackdub.Domain.SemanticPrompts;
using Trackdub.Domain.VisualTracking;

namespace Trackdub.Sdk;

public sealed record SemanticPromptInputReceipt(string SourceSha256, long FramePts, string FrameSha256,
    VisualInterval AudioRange, string AudioSha256, int AudioSamples, double AudioGain);

/// <summary>Owns the project lock and verified region prompt files until disposed.
/// This is a prompt preview, not a separation run or an authorization for later video edits.</summary>
public sealed class CurrentNativeSemanticPromptLease : IAsyncDisposable
{
    private NativeSemanticSamPromptLease? inner;
    private readonly ProjectLock projectLock;
    internal CurrentNativeSemanticPromptLease(NativeSemanticSamPromptLease inner, ProjectLock projectLock, SemanticPromptInputReceipt inputs)
    {
        this.inner = inner;
        this.projectLock = projectLock;
        Inputs = inputs;
    }
    private NativeSemanticSamPromptLease Inner => inner ?? throw new ObjectDisposedException(nameof(CurrentNativeSemanticPromptLease));
    public SemanticPromptInputReceipt Inputs { get; }
    public StemSeparationPrompt Prompt => Inner.Prompt;
    public ImmutableArray<string> FallbackReasons => Inner.FallbackReasons;
    public SemanticScenePromptPlan? ScenePlan => Inner.ScenePlan;
    public SemanticTargetDescription? Target => Inner.Target;

    public async ValueTask DisposeAsync()
    {
        if (Interlocked.Exchange(ref inner, null) is { } owned)
        {
            try { await owned.DisposeAsync().ConfigureAwait(false); }
            finally { projectLock.Dispose(); }
        }
    }
}
