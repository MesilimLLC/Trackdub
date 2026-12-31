using System.Collections.Concurrent;
using System.Text;

namespace Trackdub.Inference.Onnx.TensorRtRtx;

/// <summary>
/// Detects ONNX graphs that TensorRT-RTX cannot import.
/// </summary>
/// <remarks>
/// <para>
/// TensorRT-RTX's ONNX parser is all-or-nothing: every op must be in its standard ONNX
/// catalog. ORT contrib ops under the <c>com.microsoft</c> domain (fused
/// <c>SkipLayerNormalization</c>, <c>BiasGelu</c>, <c>MultiHeadAttention</c>, …) are either
/// baked into stock Olive/HF exports or re-fused at session load when
/// <see cref="Microsoft.ML.OnnxRuntime.GraphOptimizationLevel"/> is <c>ORT_ENABLE_ALL</c>.
/// Attempting TRT-RTX on those graphs produces a long ModelImporter error storm and then
/// falls back to DirectML/CPU — paying a full failed session init every launch.
/// </para>
/// <para>
/// Standard ONNX opset-23+ also defines <c>Attention</c> under the default domain
/// (<c>""</c> / <c>"ai.onnx"</c>), which TensorRT-RTX imports natively. This scanner parses
/// <c>ModelProto</c> node headers (skipping initializer tensors via <c>Seek</c>) so it can
/// inspect <c>NodeProto.domain</c> alongside <c>NodeProto.op_type</c>, and falls back to a
/// marker scan only for non-ModelProto inputs. Results are cached per (path, size, mtime)
/// for the process.
/// </para>
/// </remarks>
public static class TrtRtxUnsupportedOpScanner
{
    private const int MaxSubgraphDepth = 16;
    private const int MaxVarintBytes = 10;

    private static readonly HashSet<string> AlwaysUnsupportedOpTypes = new(StringComparer.Ordinal)
    {
        "SkipLayerNormalization",
        "BiasGelu",
        "EmbedLayerNormalization",
        "MultiHeadAttention",
        "GroupQueryAttention",
        "SkipGroupNorm",
        "FastGelu",
        "QuickGelu",
        "NhwcMaxPool",
        "QAttention",
    };

    private static readonly HashSet<string> ContribOnlyOpTypes = new(StringComparer.Ordinal)
    {
        "Attention",
    };

    /// <summary>
    /// Raw protobuf field-4 markers (<c>0x22, len, name</c>) for the non-ModelProto fallback scan.
    /// </summary>
    private static readonly byte[][] AlwaysUnsupportedOpMarkers = BuildFieldMarkers(
        0x22,
        AlwaysUnsupportedOpTypes.Order(StringComparer.Ordinal).ToArray());

    private static readonly byte[] AttentionOpMarker = BuildFieldMarker(0x22, "Attention");
    private static readonly byte[] MicrosoftDomainMarker = BuildFieldMarker(0x3A, "com.microsoft");

    private static readonly ConcurrentDictionary<string, (long Size, long MTime, string[] Ops)> Cache =
        new(StringComparer.OrdinalIgnoreCase);

    /// <summary>
    /// Returns the unsupported op names found in <paramref name="modelPath"/>, or an empty
    /// array when the graph looks importable by TensorRT-RTX.
    /// </summary>
    public static IReadOnlyList<string> FindUnsupportedOps(string modelPath)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(modelPath);
        string fullPath = Path.GetFullPath(modelPath);

        try
        {
            var info = new FileInfo(fullPath);
            if (!info.Exists)
            {
                // Let the session factory surface the real FileNotFoundException.
                return [];
            }

            string key = $"{fullPath}|{info.Length}|{info.LastWriteTimeUtc.Ticks}";
            if (Cache.TryGetValue(key, out (long Size, long MTime, string[] Ops) cached))
            {
                return cached.Ops;
            }

            // Drop stale entries for this path when the file changed.
            foreach (string stale in Cache.Keys
                         .Where(k => k.StartsWith(fullPath + "|", StringComparison.OrdinalIgnoreCase))
                         .Where(k => !string.Equals(k, key, StringComparison.Ordinal))
                         .ToArray())
            {
                Cache.TryRemove(stale, out _);
            }

            string[] ops = Scan(fullPath);
            Cache[key] = (info.Length, info.LastWriteTimeUtc.Ticks, ops);
            return ops;
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
        {
            // Unreadable model: do not block a fallback attempt.
            return [];
        }
    }

    public static bool ContainsUnsupportedOps(string modelPath) =>
        FindUnsupportedOps(modelPath).Count > 0;

    /// <summary>Process-local cache clear (tests / model hot-swap).</summary>
    public static void ResetCache() => Cache.Clear();

    private static byte[][] BuildFieldMarkers(byte tag, params string[] names) =>
        names
            .Select(name => BuildFieldMarker(tag, name))
            .ToArray();

    private static byte[] BuildFieldMarker(byte tag, string value)
    {
        byte[] nameBytes = Encoding.ASCII.GetBytes(value);
        byte[] marker = new byte[nameBytes.Length + 2];
        marker[0] = tag;
        marker[1] = (byte)nameBytes.Length;
        nameBytes.CopyTo(marker, 2);
        return marker;
    }

    private static bool IsStandardOnnxDomain(string? domain) =>
        string.IsNullOrEmpty(domain) || string.Equals(domain, "ai.onnx", StringComparison.Ordinal);

    private static void ClassifyOp(string? opType, string? domain, HashSet<string> hits)
    {
        if (string.IsNullOrEmpty(opType))
        {
            return;
        }

        if (AlwaysUnsupportedOpTypes.Contains(opType))
        {
            hits.Add(opType);
        }
        else if (ContribOnlyOpTypes.Contains(opType) && !IsStandardOnnxDomain(domain))
        {
            hits.Add(opType);
        }
    }

    private static string[] Scan(string fullPath)
    {
        using FileStream stream = File.OpenRead(fullPath);
        if (stream.Length == 0)
        {
            return [];
        }

        if (TryScanModelProto(stream, out string[] protoOps))
        {
            return protoOps;
        }

        stream.Position = 0;
        return ScanRawMarkers(stream);
    }

    private static bool TryScanModelProto(FileStream stream, out string[] ops)
    {
        var hits = new HashSet<string>(StringComparer.Ordinal);
        bool sawGraph = false;
        long endPos = stream.Length;

        while (stream.Position < endPos)
        {
            if (!TryReadTag(stream, endPos, out int fieldNumber, out int wireType))
            {
                ops = [];
                return false;
            }

            // ModelProto.graph = 7, ModelProto.functions = 25
            if (fieldNumber == 7 && wireType == 2)
            {
                if (!TryReadLength(stream, endPos, out long length))
                {
                    ops = [];
                    return false;
                }

                sawGraph = true;
                long subEnd = stream.Position + length;
                if (!TryScanGraphProto(stream, subEnd, depth: 0, hits))
                {
                    ops = [];
                    return false;
                }
            }
            else if (fieldNumber == 25 && wireType == 2)
            {
                if (!TryReadLength(stream, endPos, out long length))
                {
                    ops = [];
                    return false;
                }

                long subEnd = stream.Position + length;
                if (!TryScanFunctionProto(stream, subEnd, depth: 0, hits))
                {
                    ops = [];
                    return false;
                }
            }
            else if (!TrySkipField(stream, endPos, wireType))
            {
                ops = [];
                return false;
            }
        }

        if (!sawGraph)
        {
            ops = [];
            return false;
        }

        ops = hits.Order(StringComparer.Ordinal).ToArray();
        return true;
    }

    private static bool TryScanGraphProto(FileStream stream, long endPos, int depth, HashSet<string> hits)
    {
        if (depth > MaxSubgraphDepth)
        {
            stream.Seek(endPos, SeekOrigin.Begin);
            return true;
        }

        while (stream.Position < endPos)
        {
            if (!TryReadTag(stream, endPos, out int fieldNumber, out int wireType))
            {
                return false;
            }

            // GraphProto.node = 1 (all other fields including initializer=5 are skipped via Seek)
            if (fieldNumber == 1 && wireType == 2)
            {
                if (!TryReadLength(stream, endPos, out long length))
                {
                    return false;
                }

                long subEnd = stream.Position + length;
                if (!TryScanNodeProto(stream, subEnd, depth, hits))
                {
                    return false;
                }
            }
            else if (!TrySkipField(stream, endPos, wireType))
            {
                return false;
            }
        }

        return stream.Position == endPos;
    }

    private static bool TryScanFunctionProto(FileStream stream, long endPos, int depth, HashSet<string> hits)
    {
        if (depth > MaxSubgraphDepth)
        {
            stream.Seek(endPos, SeekOrigin.Begin);
            return true;
        }

        while (stream.Position < endPos)
        {
            if (!TryReadTag(stream, endPos, out int fieldNumber, out int wireType))
            {
                return false;
            }

            // FunctionProto.node = 7
            if (fieldNumber == 7 && wireType == 2)
            {
                if (!TryReadLength(stream, endPos, out long length))
                {
                    return false;
                }

                long subEnd = stream.Position + length;
                if (!TryScanNodeProto(stream, subEnd, depth, hits))
                {
                    return false;
                }
            }
            else if (!TrySkipField(stream, endPos, wireType))
            {
                return false;
            }
        }

        return stream.Position == endPos;
    }

    private static bool TryScanNodeProto(FileStream stream, long endPos, int depth, HashSet<string> hits)
    {
        string? opType = null;
        string? domain = null;

        while (stream.Position < endPos)
        {
            if (!TryReadTag(stream, endPos, out int fieldNumber, out int wireType))
            {
                return false;
            }

            if (fieldNumber == 4 && wireType == 2) // NodeProto.op_type
            {
                if (!TryReadString(stream, endPos, out opType))
                {
                    return false;
                }
            }
            else if (fieldNumber == 7 && wireType == 2) // NodeProto.domain
            {
                if (!TryReadString(stream, endPos, out domain))
                {
                    return false;
                }
            }
            else if (fieldNumber == 5 && wireType == 2) // NodeProto.attribute
            {
                if (!TryReadLength(stream, endPos, out long length))
                {
                    return false;
                }

                long subEnd = stream.Position + length;
                if (!TryScanAttributeProto(stream, subEnd, depth, hits))
                {
                    return false;
                }
            }
            else if (!TrySkipField(stream, endPos, wireType))
            {
                return false;
            }
        }

        if (stream.Position != endPos)
        {
            return false;
        }

        ClassifyOp(opType, domain, hits);
        return true;
    }

    private static bool TryScanAttributeProto(FileStream stream, long endPos, int depth, HashSet<string> hits)
    {
        while (stream.Position < endPos)
        {
            if (!TryReadTag(stream, endPos, out int fieldNumber, out int wireType))
            {
                return false;
            }

            // AttributeProto.g = 6, AttributeProto.graphs = 11
            if ((fieldNumber == 6 || fieldNumber == 11) && wireType == 2)
            {
                if (!TryReadLength(stream, endPos, out long length))
                {
                    return false;
                }

                long subEnd = stream.Position + length;
                if (!TryScanGraphProto(stream, subEnd, depth + 1, hits))
                {
                    return false;
                }
            }
            else if (!TrySkipField(stream, endPos, wireType))
            {
                return false;
            }
        }

        return stream.Position == endPos;
    }

    private static bool TryReadTag(FileStream stream, long endPos, out int fieldNumber, out int wireType)
    {
        if (!TryReadVarint(stream, endPos, out ulong tag) || tag == 0)
        {
            fieldNumber = 0;
            wireType = 0;
            return false;
        }

        ulong fn = tag >> 3;
        if (fn == 0 || fn > int.MaxValue)
        {
            fieldNumber = 0;
            wireType = 0;
            return false;
        }

        fieldNumber = (int)fn;
        wireType = (int)(tag & 0x07);
        return true;
    }

    private static bool TryReadLength(FileStream stream, long endPos, out long length)
    {
        if (!TryReadVarint(stream, endPos, out ulong rawLength) || rawLength > long.MaxValue)
        {
            length = 0;
            return false;
        }

        length = (long)rawLength;
        return length >= 0 && length <= endPos - stream.Position;
    }

    private static bool TryReadString(FileStream stream, long endPos, out string value)
    {
        if (!TryReadLength(stream, endPos, out long length))
        {
            value = string.Empty;
            return false;
        }

        if (length == 0)
        {
            value = string.Empty;
            return true;
        }

        if (length > 64 * 1024)
        {
            stream.Seek(length, SeekOrigin.Current);
            value = string.Empty;
            return true;
        }

        int count = (int)length;
        byte[] bytes = count <= 256 ? [] : new byte[count];
        Span<byte> span = count <= 256 ? stackalloc byte[count] : bytes;
        stream.ReadExactly(span);
        value = Encoding.UTF8.GetString(span);
        return true;
    }

    private static bool TrySkipField(FileStream stream, long endPos, int wireType)
    {
        switch (wireType)
        {
            case 0: // Varint
                return TryReadVarint(stream, endPos, out _);
            case 1: // 64-bit
                if (endPos - stream.Position < 8)
                {
                    return false;
                }

                stream.Seek(8, SeekOrigin.Current);
                return true;
            case 2: // Length-delimited
                if (!TryReadLength(stream, endPos, out long length))
                {
                    return false;
                }

                stream.Seek(length, SeekOrigin.Current);
                return true;
            case 5: // 32-bit
                if (endPos - stream.Position < 4)
                {
                    return false;
                }

                stream.Seek(4, SeekOrigin.Current);
                return true;
            default:
                return false;
        }
    }

    private static bool TryReadVarint(FileStream stream, long endPos, out ulong result)
    {
        result = 0;
        int shift = 0;
        for (int i = 0; i < MaxVarintBytes; i++)
        {
            if (stream.Position >= endPos)
            {
                return false;
            }

            int b = stream.ReadByte();
            if (b < 0)
            {
                return false;
            }

            result |= (ulong)(b & 0x7F) << shift;
            if ((b & 0x80) == 0)
            {
                return true;
            }

            shift += 7;
        }

        return false;
    }

    private static string[] ScanRawMarkers(FileStream stream)
    {
        // Stream the file in windows so multi-GB non-ModelProto inputs do not load into memory.
        var hits = new HashSet<string>(StringComparer.Ordinal);
        bool sawAttentionOp = false;
        bool sawMicrosoftDomain = false;
        byte[] buffer = new byte[4 * 1024 * 1024];
        int carry = 0;

        int read;
        while ((read = stream.Read(buffer, carry, buffer.Length - carry)) > 0)
        {
            ReadOnlySpan<byte> window = buffer.AsSpan(0, carry + read);
            foreach (byte[] marker in AlwaysUnsupportedOpMarkers)
            {
                if (window.IndexOf(marker) >= 0)
                {
                    hits.Add(Encoding.ASCII.GetString(marker, 2, marker.Length - 2));
                }
            }

            if (!sawAttentionOp && window.IndexOf(AttentionOpMarker) >= 0)
            {
                sawAttentionOp = true;
            }

            if (!sawMicrosoftDomain && window.IndexOf(MicrosoftDomainMarker) >= 0)
            {
                sawMicrosoftDomain = true;
            }

            carry = Math.Min(64, window.Length);
            Buffer.BlockCopy(buffer, window.Length - carry, buffer, 0, carry);
        }

        if (sawAttentionOp && sawMicrosoftDomain)
        {
            hits.Add("Attention");
        }

        return hits.Order(StringComparer.Ordinal).ToArray();
    }
}
