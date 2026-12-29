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

    public void Dispose()
    {
        if (Directory.Exists(root))
        {
            Directory.Delete(root, recursive: true);
        }
    }
}
