using Trackdub.Contracts.Pipeline;
using System.Buffers.Binary;
using System.Collections.Immutable;
using System.Security.Cryptography;
using Trackdub.Contracts.VisualTracking;
using Trackdub.Domain.VisualTracking;

namespace Trackdub.Infrastructure.FileSystem;

public sealed class VisualConditioningFrameStager(
    IVisualMapRepository maps, IVisualConditioningArtifactStore artifacts) : IVisualConditioningFrameStager
{
    public const string MouthRecipe = "mouth-gray-u8-96-25fps-v1";
    public const string SamTvRecipe = "sam-tv-black-target-rgb-chw-f32-336-4fps-v1";
    private const long MaxStagedBytes = 256L * 1024 * 1024;

    public async Task<IVisualConditioningFrameLease> StageAsync(
        VisualConditioningStagingRequest request, CancellationToken cancellationToken)
    {
        ArgumentNullException.ThrowIfNull(request);
        cancellationToken.ThrowIfCancellationRequested();
        var source = request.Source;
        var revision = await maps.ReadAsync(source.ProjectId, source.MediaAssetId, request.RevisionId, cancellationToken)
            .ConfigureAwait(false) ?? throw new InvalidOperationException("Visual map revision is unavailable.");
        await EnsureCurrentAsync(request, cancellationToken).ConfigureAwait(false);
        var selection = VisualConditioningResolver.SelectVisual(revision, source, request.SpeakerId,
            request.Range, request.Kind);
        if (selection.Status != VisualConditioningSelectionStatus.EvidenceSelected)
        {
            throw new InvalidOperationException($"Visual conditioning unavailable: {selection.Status}.");
        }

        var profile = request.Kind switch
        {
            VisualConditioningKind.MouthFrames => (Recipe: MouthRecipe, Rate: 25, Bytes: 96 * 96, Extension: ".u8"),
            VisualConditioningKind.SegmentationMasks => (Recipe: SamTvRecipe, Rate: 4, Bytes: 3 * 336 * 336 * 4, Extension: ".f32"),
            _ => throw new NotSupportedException("Not a visual frame-conditioning kind.")
        };
        long divisor = (long)source.TimeBaseNumerator * profile.Rate;
        if (divisor <= 0 || source.TimeBaseDenominator % divisor != 0)
        {
            throw new InvalidOperationException("Conditioning requires an exact source-aligned frame grid and region origin.");
        }
        long step = source.TimeBaseDenominator / divisor;
        long duration = request.Range.End - request.Range.Start;
        if (request.RegionAudioOriginPts != request.Range.Start ||
            step <= 0 ||
            ((Int128)request.Range.Start - source.OriginPts) % step != 0 || duration % step != 0)
        {
            throw new InvalidOperationException("Conditioning requires an exact source-aligned frame grid and region origin.");
        }

        long expectedFrames = duration / step;
        if (expectedFrames != selection.Artifacts.Length ||
            (Int128)expectedFrames * profile.Bytes > MaxStagedBytes)
        {
            throw new InvalidOperationException("Conditioning frame coverage or staging size is unsupported.");
        }
        for (int index = 0; index < selection.Artifacts.Length; index++)
        {
            var artifact = selection.Artifacts[index];
            long pts = checked(request.Range.Start + (index * step));
            if (artifact.Range != new VisualInterval(pts, checked(pts + step)) ||
                artifact.ByteCount != profile.Bytes || artifact.Recipe != profile.Recipe)
            {
                throw new InvalidDataException("Conditioning frame time, recipe or byte count is incompatible.");
            }
        }

        string directory = Directory.CreateTempSubdirectory("trackdub-conditioning-").FullName;
        try
        {
            var staged = ImmutableArray.CreateBuilder<StagedVisualConditioningFrame>(selection.Artifacts.Length);
            byte[] buffer = new byte[profile.Bytes];
            for (int index = 0; index < selection.Artifacts.Length; index++)
            {
                cancellationToken.ThrowIfCancellationRequested();
                var artifact = selection.Artifacts[index];
                await using var read = await artifacts.OpenVerifiedAsync(artifact, cancellationToken).ConfigureAwait(false);
                await read.ReadExactlyAsync(buffer, cancellationToken).ConfigureAwait(false);
                if (read.ReadByte() != -1 || !string.Equals(Convert.ToHexString(SHA256.HashData(buffer)),
                    artifact.Sha256, StringComparison.OrdinalIgnoreCase))
                {
                    throw new InvalidDataException("Conditioning source changed while staging.");
                }
                if (request.Kind == VisualConditioningKind.SegmentationMasks)
                {
                    ValidateMask(buffer);
                }
                string path = Path.Join(directory, $"{index:D7}{profile.Extension}");
                await File.WriteAllBytesAsync(path, buffer, cancellationToken).ConfigureAwait(false);
                staged.Add(new(artifact.Range.Start, index / (double)profile.Rate, path, artifact.Sha256));
            }

            await EnsureCurrentAsync(request, cancellationToken).ConfigureAwait(false);
            return new Lease(directory, revision.Id, selection.SpeakerId, selection.TrackId!.Value, request.Kind,
                staged.MoveToImmutable(), token => EnsureCurrentAsync(request, token));
        }
        catch
        {
            Cleanup(directory);
            throw;
        }
    }

    private async Task EnsureCurrentAsync(VisualConditioningStagingRequest request, CancellationToken cancellationToken)
    {
        if (await maps.GetCurrentIdAsync(request.Source.ProjectId, request.Source.MediaAssetId, cancellationToken)
            .ConfigureAwait(false) != request.RevisionId)
        {
            throw new InvalidOperationException("Visual map changed. Reload target evidence before staging.");
        }
    }

    private static void ValidateMask(ReadOnlySpan<byte> bytes)
    {
        for (int offset = 0; offset < bytes.Length; offset += sizeof(float))
        {
            float value = BinaryPrimitives.ReadSingleLittleEndian(bytes.Slice(offset, sizeof(float)));
            if (!float.IsFinite(value) || value is < -1f or > 1f)
            {
                throw new InvalidDataException("SAM-Audio TV pixels must be finite normalized CHW float32.");
            }
        }
    }

    private static void Cleanup(string directory)
    {
        // Only a randomly named directory created by this stage is passed here.
        try
        {
            Directory.Delete(directory, recursive: true);
        }
        catch (IOException ex)
        {
            System.Diagnostics.Trace.TraceWarning($"Failed to delete staged visual conditioning directory '{directory}': {ex.Message}");
        }
        catch (UnauthorizedAccessException ex)
        {
            System.Diagnostics.Trace.TraceWarning($"Access denied deleting staged visual conditioning directory '{directory}': {ex.Message}");
        }
    }

    private sealed class Lease(string directory, Guid revisionId, Guid speakerId, Guid trackId, VisualConditioningKind kind,
        ImmutableArray<StagedVisualConditioningFrame> frames, Func<CancellationToken, Task> ensureCurrent) : IVisualConditioningFrameLease
    {
        private string? ownedDirectory = directory;
        public Guid RevisionId { get; } = revisionId;
        public Guid TrackId { get; } = trackId;
        public VisualConditioningKind Kind { get; } = kind;
        public IReadOnlyList<StagedVisualConditioningFrame> Frames { get; } = frames;

        public StemSeparationVideoPrompt CreateSamTvPrompt()
        {
            ObjectDisposedException.ThrowIf(ownedDirectory is null, this);
            if (Kind != VisualConditioningKind.SegmentationMasks)
            {
                throw new InvalidOperationException("SAM-Audio TV requires staged mask-conditioned RGB frames.");
            }
            return new(frames.Select(f => new StemSeparationVideoFrame(f.RegionTimestampSeconds, f.Path)).ToArray());
        }

        public async Task<OverlapRescueTarget> CreateMouthOverlapTargetAsync(CancellationToken cancellationToken)
        {
            ObjectDisposedException.ThrowIf(ownedDirectory is null, this);
            if (Kind != VisualConditioningKind.MouthFrames)
            {
                throw new InvalidOperationException("Visual overlap rescue requires staged mouth crops.");
            }

            cancellationToken.ThrowIfCancellationRequested();
            await ensureCurrent(cancellationToken).ConfigureAwait(false);
            ObjectDisposedException.ThrowIf(ownedDirectory is null, this);
            return new OverlapRescueTarget(speakerId, VisualTrackId: TrackId,
                MouthFrames: Frames.Select(f => new OverlapRescueMouthFrame(f.RegionTimestampSeconds, f.Path, f.Sha256)).ToArray());
        }

        public ValueTask DisposeAsync()
        {
            if (Interlocked.Exchange(ref ownedDirectory, null) is string owned)
            {
                Cleanup(owned);
            }
            return ValueTask.CompletedTask;
        }
    }
}
