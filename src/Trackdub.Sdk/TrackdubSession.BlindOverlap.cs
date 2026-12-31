using Microsoft.Extensions.DependencyInjection;
using Trackdub.Contracts;
using Trackdub.Domain;
using Trackdub.Application.Projects;
using Trackdub.Application.Transcripts;
using Trackdub.Inference.Runtime.ModelManifest;

namespace Trackdub.Sdk;

public sealed record BlindOverlapRequest(int SourceCount, double StartSeconds, double EndSeconds, string ModelAlias, bool TranscribeCandidates = true,
    Guid? ExpectedMediaAssetId = null, string? ExpectedSourceSha256 = null);

public sealed partial class TrackdubSession
{
    /// <summary>Explicit blind two- or three-source rescue. The candidate order is not a speaker identity.</summary>
    public async Task<OverlapRescueStageResult> RescueBlindOverlapAsync(BlindOverlapRequest request, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(request);
        ArgumentException.ThrowIfNullOrWhiteSpace(request.ModelAlias);
        if (request.SourceCount is not (2 or 3) || !double.IsFinite(request.StartSeconds) || !double.IsFinite(request.EndSeconds) ||
            request.StartSeconds < 0 || request.EndSeconds <= request.StartSeconds || request.EndSeconds - request.StartSeconds > 30)
            throw new ArgumentException("Select two or three blind output slots and a finite source region of at most 30 seconds.");
        string capability = request.SourceCount == 2 ? "two-speaker-separation" : "three-speaker-separation";
        var registry = Services.GetRequiredService<BundledModelManifestRegistry>();
        if (!registry.TryResolve(request.ModelAlias, out var resolved) || resolved is null ||
            resolved.Entry.Task != "overlap-rescue" || !resolved.Entry.Capabilities.Contains(capability, StringComparer.OrdinalIgnoreCase) ||
            !resolved.Entry.CommercialAllowed || !resolved.Entry.CommercialSafeMode || resolved.Entry.Deprecated || resolved.Entry.RequiresUserConsent)
            throw new ArgumentException("Select a commercial-safe overlap model supporting the exact requested blind source count.");
        using var projectLock = ProjectLock.Acquire(ProjectRootPath);
        var state = await Workspace.Project.OpenAsync(cancellationToken).ConfigureAwait(false);
        if (state.ProjectState.SourceStatus != SourceMediaStatus.Available)
            throw new InvalidOperationException("The original source is unavailable.");
        var media = TranscriptWorkflowUtilities.GetRequiredMediaAsset(state);
        ValidateExpectedOverlapMedia(request.ExpectedMediaAssetId, request.ExpectedSourceSha256, media);
        var audio = ExplicitOverlapEvidence.ResolveOriginalMix(state, media, request.StartSeconds, request.EndSeconds);
        string? variant = string.IsNullOrWhiteSpace(resolved.VariantAlias)
            ? resolved.Entry.Variants.FirstOrDefault(v => v.IsDefault)?.Alias : resolved.VariantAlias;
        var region = new OverlapRegion(request.StartSeconds, request.EndSeconds, "explicit-blind-region") { RequestedSourceCount = request.SourceCount };
        var (preferred, required) = await ResolveExplicitOverlapProviderAsync(cancellationToken).ConfigureAwait(false);
        var result = await Services.GetRequiredService<OverlapRescueStageHandler>().HandleAsync(new(media.ProjectId, media, audio,
            [region], state.ProjectState.Artifacts, resolved.Alias, preferred, required, PreferredModelVariantAlias: variant, RequiredModelId: resolved.Entry.ModelId),
            null, cancellationToken).ConfigureAwait(false);
        if (request.TranscribeCandidates)
            await Services.GetRequiredService<OverlapRescueCandidateTranscriptionService>().TranscribeCandidatesAsync(state, result, null,
                cancellationToken).ConfigureAwait(false);
        return result;
    }

    internal static void ValidateExpectedOverlapMedia(Guid? expectedMedia, string? expectedHash, Trackdub.Domain.Media.MediaAsset media)
    {
        if (expectedMedia.HasValue != (expectedHash is not null) ||
            (expectedMedia.HasValue && (expectedMedia != media.Id || !string.Equals(expectedHash, media.FingerprintSha256, StringComparison.OrdinalIgnoreCase))))
            throw new InvalidOperationException("The selected project media changed. Reload before overlap rescue.");
    }

    private async Task<(ExecutionProviderKind? Preferred, bool Required)> ResolveExplicitOverlapProviderAsync(CancellationToken cancellationToken)
    {
        var settings = await Services.GetRequiredService<IStudioSettingsService>().LoadAsync(cancellationToken).ConfigureAwait(false);
        var options = RuntimeModelRequestFactory.CreateOptions(RuntimeModelRequestFactory.CreateSelectionsFromSettings(settings));
        return (RuntimeModelRequestFactory.ResolvePreferredExecutionProvider(options, RuntimeStage.OverlapRescue),
            RuntimeModelRequestFactory.IsPreferredExecutionProviderRequired(options, RuntimeStage.OverlapRescue));
    }
}
