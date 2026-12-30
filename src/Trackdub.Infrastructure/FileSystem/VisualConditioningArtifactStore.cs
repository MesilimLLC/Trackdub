using System.Security.Cryptography;
using Trackdub.Contracts;
using Trackdub.Contracts.Transcripts;
using Trackdub.Contracts.VisualTracking;
using Trackdub.Domain.VisualTracking;

namespace Trackdub.Infrastructure.FileSystem;

/// <summary>Content-addressed create-only writes; conflicting bytes never replace a prior artifact.</summary>
public sealed class VisualConditioningArtifactStore(IArtifactStore store) : IVisualConditioningArtifactStore
{
    public async Task PublishAsync(VisualConditioningArtifact artifact, Stream source, CancellationToken cancellationToken)
    {
        ValidateIdentity(artifact);
        ArgumentNullException.ThrowIfNull(source);
        cancellationToken.ThrowIfCancellationRequested();
        await store.EnsureLayoutAsync(cancellationToken).ConfigureAwait(false);
        await using var handle = store.CreateWriteHandle(artifact.RelativePath);
        await using (var staged = new FileStream(handle.TemporaryPath, FileMode.CreateNew, FileAccess.Write, FileShare.None,
            81920, FileOptions.Asynchronous))
        {
            using var hash = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
            byte[] buffer = new byte[81920];
            long remaining = artifact.ByteCount;
            while (remaining > 0)
            {
                int read = await source.ReadAsync(buffer.AsMemory(0, (int)Math.Min(buffer.Length, remaining)),
                    cancellationToken).ConfigureAwait(false);
                if (read == 0)
                {
                    throw new InvalidDataException("Conditioning source is shorter than declared.");
                }
                hash.AppendData(buffer.AsSpan(0, read));
                await staged.WriteAsync(buffer.AsMemory(0, read), cancellationToken).ConfigureAwait(false);
                remaining -= read;
            }
            if (await source.ReadAsync(buffer.AsMemory(0, 1), cancellationToken).ConfigureAwait(false) != 0 ||
                !string.Equals(Convert.ToHexString(hash.GetHashAndReset()), artifact.Sha256, StringComparison.OrdinalIgnoreCase))
            {
                throw new InvalidDataException("Conditioning source length or SHA-256 does not match.");
            }
            await staged.FlushAsync(cancellationToken).ConfigureAwait(false);
        }

        if (!store.Exists(artifact.RelativePath))
        {
            try
            {
                await store.CommitNewAsync(handle, new ArtifactPromotionReceipt(Guid.NewGuid(), handle, artifact.Sha256),
                    cancellationToken).ConfigureAwait(false);
            }
            catch (IOException) when (ExistingArtifactPresent(artifact.RelativePath))
            {
                // Another writer may have won the content-addressed commit. Verify, never replace.
            }
        }
        await using var verified = await OpenVerifiedAsync(artifact, cancellationToken).ConfigureAwait(false);
    }

    public async Task<Stream> OpenVerifiedAsync(VisualConditioningArtifact artifact, CancellationToken cancellationToken)
    {
        ValidateIdentity(artifact);
        cancellationToken.ThrowIfCancellationRequested();
        var stream = new FileStream(store.GetPath(artifact.RelativePath), FileMode.Open, FileAccess.Read, FileShare.Read,
            81920, FileOptions.Asynchronous);
        try
        {
            if (stream.Length != artifact.ByteCount ||
                !string.Equals(Convert.ToHexString(await SHA256.HashDataAsync(stream, cancellationToken).ConfigureAwait(false)),
                    artifact.Sha256, StringComparison.OrdinalIgnoreCase))
            {
                throw new InvalidDataException("Conditioning artifact integrity check failed.");
            }
            stream.Position = 0;
            return stream;
        }
        catch
        {
            await stream.DisposeAsync().ConfigureAwait(false);
            throw;
        }
    }

    private bool ExistingArtifactPresent(string relativePath)
    {
        // A failed collision probe is not evidence of a successful commit.
        // Preserve the original commit exception instead of replacing its context.
        try { return store.Exists(relativePath); }
        catch (IOException) { return false; }
        catch (UnauthorizedAccessException) { return false; }
    }

    private static void ValidateIdentity(VisualConditioningArtifact artifact)
    {
        ArgumentNullException.ThrowIfNull(artifact);
        if (artifact.ByteCount <= 0 || artifact.Sha256 is not { Length: 64 } || !artifact.Sha256.All(char.IsAsciiHexDigit))
        {
            throw new ArgumentException("Conditioning artifact requires a positive byte count and SHA-256.", nameof(artifact));
        }
    }
}
