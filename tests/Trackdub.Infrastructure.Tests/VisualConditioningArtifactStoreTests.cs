using Trackdub.Contracts;
using Trackdub.Contracts.Transcripts;
using System.Security.Cryptography;
using Trackdub.Domain.VisualTracking;
using Trackdub.Infrastructure.FileSystem;

namespace Trackdub.Infrastructure.Tests;

public sealed class VisualConditioningArtifactStoreTests : IDisposable
{
    private readonly string root = Path.Join(Path.GetTempPath(), "Trackdub.VisualConditioningTests", Guid.NewGuid().ToString("N"));
    private static CancellationToken Token => TestContext.Current.CancellationToken;
    private static VisualConditioningArtifact Reference(byte[] bytes) => new(VisualConditioningKind.MouthFrames,
        Guid.NewGuid(), null, new(0, 100), Convert.ToHexString(SHA256.HashData(bytes)), bytes.Length, "test", "gray-96", null);

    [Fact]
    public async Task PublishIsCreateOnlyAndOpenVerifiesBytes()
    {
        var files = new FileSystemArtifactStore(root);
        var store = new VisualConditioningArtifactStore(files);
        byte[] original = [1, 2, 3];
        var artifact = Reference(original);
        await store.PublishAsync(artifact, new MemoryStream(original), Token);
        await store.PublishAsync(artifact, new MemoryStream(original), Token);
        await using (var read = await store.OpenVerifiedAsync(artifact, Token))
        {
            Assert.Equal(0, read.Position);
            Assert.Equal(1, read.ReadByte());
        }

        await Assert.ThrowsAsync<InvalidDataException>(() => store.PublishAsync(artifact, new MemoryStream([1,2,4]), Token));
        await Assert.ThrowsAsync<InvalidDataException>(() => store.PublishAsync(artifact, new MemoryStream([1,2,3,4]), Token));
        await Assert.ThrowsAsync<InvalidDataException>(() => store.PublishAsync(artifact, new MemoryStream([1,2]), Token));
        Assert.Equal(original, await File.ReadAllBytesAsync(files.GetPath(artifact.RelativePath), Token));

        await File.WriteAllBytesAsync(files.GetPath(artifact.RelativePath), new byte[] { 4, 5, 6 }, Token);
        await Assert.ThrowsAsync<InvalidDataException>(() => store.OpenVerifiedAsync(artifact, Token));
        await Assert.ThrowsAsync<InvalidDataException>(() => store.PublishAsync(artifact, new MemoryStream(original), Token));
        Assert.Equal(new byte[] { 4, 5, 6 }, await File.ReadAllBytesAsync(files.GetPath(artifact.RelativePath), Token));
    }

    [Fact]
    public async Task InvalidIdentityAndCancellationDoNotPublish()
    {
        var files = new FileSystemArtifactStore(root);
        var store = new VisualConditioningArtifactStore(files);
        var artifact = Reference([1,2,3]);
        await Assert.ThrowsAsync<ArgumentException>(() => store.PublishAsync(artifact with { Sha256 = "../invalid" },
            new MemoryStream([1,2,3]), Token));
        using var cancelled = new CancellationTokenSource();
        cancelled.Cancel();
        await Assert.ThrowsAnyAsync<OperationCanceledException>(() => store.PublishAsync(artifact,
            new MemoryStream([1,2,3]), cancelled.Token));
        Assert.False(files.Exists(artifact.RelativePath));
    }

    [Fact]
    public async Task FailedCollisionProbePreservesOriginalCommitError()
    {
        var failure = new IOException("Commit failed");
        var files = new FailingCommitStore(new FileSystemArtifactStore(root), failure);
        var store = new VisualConditioningArtifactStore(files);
        byte[] bytes = [1, 2, 3];
        await using var input = new MemoryStream(bytes);
        var error = await Assert.ThrowsAsync<IOException>(() => store.PublishAsync(Reference(bytes), input, Token));
        Assert.Same(failure, error);
    }

    private sealed class FailingCommitStore(IArtifactStore inner, IOException failure) : IArtifactStore
    {
        private int checks;
        public Task EnsureLayoutAsync(CancellationToken cancellationToken) => inner.EnsureLayoutAsync(cancellationToken);
        public ArtifactWriteHandle CreateWriteHandle(string relativePath) => inner.CreateWriteHandle(relativePath);
        public Task CommitAsync(ArtifactWriteHandle handle, CancellationToken cancellationToken) =>
            throw new NotSupportedException();
        public Task CommitNewAsync(ArtifactWriteHandle handle, ArtifactPromotionReceipt receipt, CancellationToken cancellationToken) =>
            Task.FromException(failure);
        public Task WriteJsonAsync<T>(string relativePath, T value, CancellationToken cancellationToken) =>
            inner.WriteJsonAsync(relativePath, value, cancellationToken);
        public Task<T?> ReadJsonAsync<T>(string relativePath, CancellationToken cancellationToken) =>
            inner.ReadJsonAsync<T>(relativePath, cancellationToken);
        public string GetPath(string relativePath) => inner.GetPath(relativePath);
        public bool Exists(string relativePath) => Interlocked.Increment(ref checks) == 1
            ? false : throw new UnauthorizedAccessException("Collision probe failed");
    }

    public void Dispose()
    {
        if (Directory.Exists(root))
        {
            Directory.Delete(root, recursive: true);
        }
    }
}
