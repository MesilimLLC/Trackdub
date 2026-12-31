using Microsoft.Extensions.DependencyInjection;
using Trackdub.Application.Projects;
using Trackdub.Application.Transcripts;
using Trackdub.Inference.Runtime.ModelManifest;

namespace Trackdub.Sdk;

public sealed record EnrolledOverlapRequest(Guid SpeakerId, double StartSeconds, double EndSeconds, string ModelAlias, bool TranscribeCandidates = true,
    Guid? ExpectedMediaAssetId = null, string? ExpectedSourceSha256 = null, Guid? ExpectedVisualMapRevisionId = null);

public sealed partial class TrackdubSession
{
    /// <summary>Explicitly rescue one speaker with independent clean enrollment. Outputs are review candidates only.</summary>
    public async Task<OverlapRescueStageResult> RescueEnrolledOverlapAsync(
        EnrolledOverlapRequest request, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(request);
        ArgumentException.ThrowIfNullOrWhiteSpace(request.ModelAlias);
        if (request.SpeakerId == Guid.Empty || !double.IsFinite(request.StartSeconds) || !double.IsFinite(request.EndSeconds) ||
            request.StartSeconds < 0 || request.EndSeconds <= request.StartSeconds || request.EndSeconds - request.StartSeconds > 30)
            throw new ArgumentException("Select a project speaker and a finite source region of at most 30 seconds.");
        var registry = Services.GetRequiredService<BundledModelManifestRegistry>();
        if (!registry.TryResolve(request.ModelAlias, out var resolved) || resolved is null ||
            resolved.Entry.Task != "overlap-rescue" || !resolved.Entry.Capabilities.Contains("speaker-enrollment", StringComparer.OrdinalIgnoreCase) ||
            !resolved.Entry.CommercialAllowed || !resolved.Entry.CommercialSafeMode || resolved.Entry.Deprecated || resolved.Entry.RequiresUserConsent)
            throw new ArgumentException("Select a commercial-safe enrollment-conditioned overlap model.");
        using var projectLock = ProjectLock.Acquire(ProjectRootPath);
        var state = await Workspace.Project.OpenAsync(cancellationToken).ConfigureAwait(false);
        if (state.ProjectState.SourceStatus != SourceMediaStatus.Available)
            throw new InvalidOperationException("The original source is unavailable.");
        ValidateExpectedOverlapMedia(request.ExpectedMediaAssetId, request.ExpectedSourceSha256, TranscriptWorkflowUtilities.GetRequiredMediaAsset(state));
        if (request.ExpectedVisualMapRevisionId.HasValue && request.ExpectedVisualMapRevisionId != state.VisualMapRevisionId)
            throw new InvalidOperationException("The reviewed map changed. Reload before overlap rescue.");
        string? variant = string.IsNullOrWhiteSpace(resolved.VariantAlias)
            ? resolved.Entry.Variants.FirstOrDefault(v => v.IsDefault)?.Alias
            : resolved.VariantAlias;
        var (preferred, required) = await ResolveExplicitOverlapProviderAsync(cancellationToken).ConfigureAwait(false);
        return await Services.GetRequiredService<EnrolledOverlapRescue>().RunAsync(state,
            new(request.StartSeconds, request.EndSeconds, "explicit-reviewed-enrollment"), request.SpeakerId,
            resolved.Alias, cancellationToken, resolved.Entry.ModelId, variant, request.TranscribeCandidates, preferred, required).ConfigureAwait(false);
    }
}
