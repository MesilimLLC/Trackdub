using Trackdub.Contracts;
using Trackdub.Contracts.Transcripts;

namespace Trackdub.Application.Transcripts;

internal static class OverlapArtifactPromotion
{
    internal static async Task CreateAsync(IArtifactStore store, ArtifactWriteHandle handle,
        IFileFingerprintService fingerprints, CancellationToken cancellationToken)
    {
        var fingerprint = await fingerprints.ComputeAsync(handle.TemporaryPath, cancellationToken).ConfigureAwait(false);
        var receipt = new ArtifactPromotionReceipt(Guid.NewGuid(), handle, fingerprint.Sha256);
        await store.CommitNewAsync(handle, receipt, cancellationToken).ConfigureAwait(false);
    }
}
