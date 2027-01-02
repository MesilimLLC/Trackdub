using Microsoft.Extensions.DependencyInjection;
using Trackdub.Contracts.VisualTracking;
using Trackdub.Contracts.SemanticPrompts;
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
public sealed partial class TrackdubSession : IDubbingSession
{
    private readonly IDubbingSession _inner;

    /// <summary>Wraps an existing host session and delegates disposal to it.</summary>
    public TrackdubSession(IDubbingSession inner)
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

    /// <summary>Explicit optional visual object and selected-crop evidence; not speaker identity.</summary>
    public Trackdub.Contracts.SemanticPrompts.IVisualSemanticAnalyzer VisualSemantics => Services.GetRequiredService<Trackdub.Contracts.SemanticPrompts.IVisualSemanticAnalyzer>();

    /// <summary>Explicit native semantic models to reviewed SAM prompt handoff. Keep the returned mask lease alive.</summary>
    public NativeSemanticSamPromptService NativeSemanticPrompts => Services.GetRequiredService<NativeSemanticSamPromptService>();

    /// <summary>
    /// Explicit preview of a region-native SAM prompt for the current reviewed project map.
    /// Callers supply independently verified source-clock RGBA and 16 kHz derivative bytes.
    /// This does not decode media or run separation and must not attach a region prompt to a whole-file stage.
    /// The returned lease owns the project lock and temporary verified mask files.
    /// </summary>
    public Task<CurrentNativeSemanticPromptLease> StageCurrentNativeSemanticPromptAsync(
        Guid revisionId, Guid speakerId, Guid reviewedTrackId, VisualInterval region,
        SourceRgbaFrame frame, string frameSha256, VisualInterval derivativeRange,
        ReadOnlyMemory<float> normalizedMono16Khz, string derivativeSha256, CancellationToken cancellationToken) =>
        StageNativePromptCoreAsync(revisionId, speakerId, reviewedTrackId, region,
            (_, _, _) => Task.FromResult(new SemanticSourceInputs(frame, frameSha256, derivativeRange,
                normalizedMono16Khz.ToArray(), derivativeSha256, 1)), cancellationToken);

    /// <summary>Decodes an exact original PTS and source-clock derivative from the current project file.
    /// This is an explicit preview, not separation. Unsupported clocks/geometry fail closed.</summary>
    public Task<CurrentNativeSemanticPromptLease> StageCurrentNativeSemanticPromptAsync(
        Guid revisionId, Guid speakerId, Guid reviewedTrackId, VisualInterval region,
        long framePts, VisualInterval derivativeRange, CancellationToken cancellationToken) =>
        StageNativePromptCoreAsync(revisionId, speakerId, reviewedTrackId, region,
            (path, source, ct) => Services.GetRequiredService<ISemanticSourceDecoder>()
                .DecodeAsync(path, source, framePts, derivativeRange, ct), cancellationToken);

    private async Task<CurrentNativeSemanticPromptLease> StageNativePromptCoreAsync(
        Guid revisionId, Guid speakerId, Guid reviewedTrackId, VisualInterval region,
        Func<string, VisualSourceKey, CancellationToken, Task<SemanticSourceInputs>> decode,
        CancellationToken cancellationToken)
    {
        cancellationToken.ThrowIfCancellationRequested();
        var projectLock = ProjectLock.Acquire(ProjectRootPath);
        try
        {
            return await StageNativePromptLockedAsync(projectLock, ownsProjectLock: true, revisionId, speakerId,
                reviewedTrackId, region, VisualFrameGridAnchor.SourceOrigin, inferenceRange: null,
                sourceFramePts: default, decode, cancellationToken).ConfigureAwait(false);
        }
        catch
        {
            projectLock.Dispose();
            throw;
        }
    }

    internal async Task<CurrentNativeSemanticPromptLease> StageNativePromptLockedAsync(
        ProjectLock heldLock, bool ownsProjectLock, Guid revisionId, Guid speakerId, Guid reviewedTrackId,
        VisualInterval region, VisualFrameGridAnchor gridAnchor, VisualInterval? inferenceRange,
        System.Collections.Immutable.ImmutableArray<long> sourceFramePts,
        Func<string, VisualSourceKey, CancellationToken, Task<SemanticSourceInputs>> decode,
        CancellationToken cancellationToken)
    {
        ArgumentNullException.ThrowIfNull(heldLock);
        cancellationToken.ThrowIfCancellationRequested();
        var state = await Workspace.Project.OpenAsync(cancellationToken).ConfigureAwait(false);
        var project = state.ProjectState;
        if (project.SourceStatus != SourceMediaStatus.Available || project.MediaAsset is not { } media ||
            !media.HasVideo || !media.HasAudio || state.VisualMapRevisionId != revisionId ||
            !state.Speakers.Any(s => s.Id == speakerId))
            throw new InvalidOperationException("The source, speaker or reviewed map changed. Reload before semantic preview.");

        // Do not let an unchanged timestamp/length substitute for the actual project source fingerprint.
        var fingerprints = Services.GetRequiredService<IFileFingerprintService>();
        fingerprints.Invalidate(media.SourceFilePath);
        var fingerprint = await fingerprints.ComputeAsync(media.SourceFilePath, cancellationToken).ConfigureAwait(false);
        if (!string.Equals(fingerprint.Sha256, media.FingerprintSha256, StringComparison.OrdinalIgnoreCase) ||
            fingerprint.SizeBytes != media.SourceSizeBytes)
            throw new InvalidDataException("The source bytes changed after the project was ingested.");

        var revision = await VisualMaps.ReadAsync(media.ProjectId, media.Id, revisionId, cancellationToken)
            .ConfigureAwait(false) ?? throw new InvalidOperationException("Missing visual map revision.");
        var source = revision.Map.Source;
        if (source.ProjectId != media.ProjectId || source.MediaAssetId != media.Id ||
            !string.Equals(source.Sha256, media.FingerprintSha256, StringComparison.OrdinalIgnoreCase))
            throw new InvalidDataException("The reviewed visual map does not match the current project media.");
        var selected = VisualConditioningResolver.SelectVisual(revision, source, speakerId, region,
            VisualConditioningKind.SegmentationMasks);
        if (selected.Status != VisualConditioningSelectionStatus.EvidenceSelected || selected.TrackId != reviewedTrackId)
            throw new InvalidOperationException("The selected reviewed track does not have complete mask evidence for this region.");
        var request = new VisualConditioningStagingRequest(source, revisionId, speakerId, region, region.Start,
            VisualConditioningKind.SegmentationMasks, gridAnchor, inferenceRange, sourceFramePts);
        var inputs = await decode(media.SourceFilePath, source, cancellationToken).ConfigureAwait(false);
        var lease = await NativeSemanticPrompts.StageAsync(revision, reviewedTrackId, request, inputs.Frame,
            inputs.FrameSha256, inputs.AudioRange, inputs.Mono16Khz, inputs.AudioSha256,
            cancellationToken).ConfigureAwait(false);
        return new(lease, heldLock, new(source.Sha256, inputs.Frame.Pts, inputs.FrameSha256,
            inputs.AudioRange, inputs.AudioSha256, inputs.Mono16Khz.Length, inputs.AudioGain),
            revision, media.SourceFilePath, selected.Artifacts, ownsProjectLock);
    }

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
        using var commit = await TranscriptCommitGate.EnterForSpeakerAsync(
            state, revision.Map.Bindings[index].SpeakerId, Workspace.Project.OpenAsync, cancellationToken).ConfigureAwait(false);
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
