using Microsoft.Extensions.DependencyInjection;
using Trackdub.Contracts.VisualTracking;
using Trackdub.Domain.VisualTracking;
using Trackdub.Application.Projects;
using Trackdub.Application.SemanticPrompts;
using Trackdub.Application.Dubbing;
using Trackdub.Application.Transcripts;
using Trackdub.Contracts;

namespace Trackdub.Sdk;

/// <summary>
/// Per-project entry point exposing the workspace workflows.
/// Owns a DI scope and disposes it on close.
/// </summary>
public sealed class TrackdubSession : IDubbingSession
{
    private readonly IDubbingSession _inner;

    internal TrackdubSession(IDubbingSession inner)
    {
        _inner = inner ?? throw new ArgumentNullException(nameof(inner));
    }

    /// <summary>
    /// The root path of the .trackdub project directory (normalized to full path).
    /// </summary>
    public string ProjectRootPath => _inner.ProjectRootPath;

    /// <summary>
    /// The workspace providing access to Project, Transcript, Translation, Tts, Export,
    /// and other pipeline workflows scoped to this session.
    /// </summary>
    public TranscriptWorkspace Workspace => _inner.Workspace;

    /// <summary>Project-scoped visual evidence, independent of model installation and synthesis authorization.</summary>
    public IVisualMapRepository VisualMaps => Services.GetRequiredService<IVisualMapRepository>();

    /// <summary>Project-scoped semantic prompt handoff; does not install models or confirm identities.</summary>
    public SemanticSamPromptService SemanticPrompts => Services.GetRequiredService<SemanticSamPromptService>();

    /// <summary>Explicit optional audio event tagging; returns candidate evidence, not automatic separation.</summary>
    public Trackdub.Contracts.SemanticPrompts.IAudioEventTagger AudioEvents => Services.GetRequiredService<Trackdub.Contracts.SemanticPrompts.IAudioEventTagger>();

    /// <summary>Review one proposal by its zero-based index in the exact revision displayed to the user.</summary>
    public async Task<VisualMapRevision> ReviewVisualBindingAsync(
        Guid revisionId, int index, BindingStatus decision, CancellationToken cancellationToken)
    {
        cancellationToken.ThrowIfCancellationRequested();
        using var projectLock = ProjectLock.Acquire(ProjectRootPath);
        var state = await Workspace.Project.OpenAsync(cancellationToken).ConfigureAwait(false);
        var project = state.ProjectState;
        if (project.SourceStatus != SourceMediaStatus.Available || project.MediaAsset is not { } media ||
            state.VisualMapRevisionId != revisionId)
        {
            throw new InvalidOperationException("The source or map changed. Reload before reviewing.");
        }

        var revision = await VisualMaps.ReadAsync(project.Project.Id, media.Id, revisionId, cancellationToken)
            .ConfigureAwait(false) ?? throw new InvalidOperationException("Missing visual map revision.");
        var edited = revision.Map.ReviewBinding(index, decision);
        return await VisualMaps.PublishAsync(edited, revision.Id, cancellationToken).ConfigureAwait(false);
    }

    /// <inheritdoc />
    public IServiceProvider Services => _inner.Services;

    /// <summary>
    /// Gets the scoped service provider for this session.
    /// </summary>
    internal IServiceProvider? GetServiceProvider() => _inner.Services;

    /// <inheritdoc />
    public void Dispose() => _inner.Dispose();

    /// <inheritdoc />
    public ValueTask DisposeAsync() => _inner.DisposeAsync();

    internal static StudioSettings? ToStudioSettings(SdkSessionOptions? options) =>
        options is null
            ? null
            : StudioSettings.Default with
            {
                DefaultSourceLanguage = options.DefaultSourceLanguage,
                DefaultTargetLanguage = options.DefaultTargetLanguage,
                ModelTierPreference = options.ModelTierPreference,
                TtsTiming = options.TtsTiming,
                TtsMaxConcurrency = options.TtsMaxConcurrency,
                AsrModelOverride = options.AsrModelOverride,
            };
}
