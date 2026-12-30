using System.Collections.Immutable;
using System.Runtime.CompilerServices;
using Trackdub.Contracts.VisualTracking;
using Trackdub.Domain.VisualTracking;

namespace Trackdub.Inference.Onnx.FaceAnalysis;

/// <summary>One strict mapped source-frame stream shared by conditioning crop providers.</summary>
internal static class MappedSourceFrameReader
{
    internal static async IAsyncEnumerable<(VisualMappedFrame Mapping, SourceRgbaFrame? Frame)> ReadAsync(
        ImmutableArray<VisualMappedFrame> cells, IAsyncEnumerable<SourceRgbaFrame> frames,
        [EnumeratorCancellation] CancellationToken cancellationToken = default)
    {
        await using var decoded = frames.GetAsyncEnumerator(cancellationToken);
        foreach (var cell in cells)
        {
            cancellationToken.ThrowIfCancellationRequested();
            if (cell.SourcePts is null)
            {
                yield return (cell, null);
                continue;
            }
            if (!await decoded.MoveNextAsync().ConfigureAwait(false) ||
                decoded.Current is not { } frame || frame.Pts != cell.SourcePts.Value)
            {
                throw new InvalidDataException("Mapped source frames are missing, shifted or not the planned original PTS.");
            }
            yield return (cell, frame);
        }
        if (await decoded.MoveNextAsync().ConfigureAwait(false))
        {
            throw new InvalidDataException("Unexpected extra mapped source frame.");
        }
    }
}
