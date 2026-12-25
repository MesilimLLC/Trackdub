using System.Buffers;
using System.Collections.Concurrent;
using System.Text;
using System.Text.Json;
using Microsoft.ML.OnnxRuntime;
using Trackdub.Domain;

namespace Trackdub.Inference.Onnx.Diagnostics;

/// <summary>
/// Opt-in, <see cref="AsyncLocal{T}"/>-scoped ORT per-operator execution profiler used by
/// portable benchmark runners to verify real EP partition coverage and flag pathological
/// <c>MemcpyFromHost</c>/<c>MemcpyToHost</c> fallbacks. Zero overhead when no scope is active.
/// </summary>
public sealed class OrtPartitionProfileCollector : IDisposable
{
    public const int PathologicalMemcpyNodeThreshold = 200;
    public const double PathologicalMemcpyToTargetRatio = 0.25;

    private static readonly AsyncLocal<OrtPartitionProfileCollector?> ActiveScope = new();

    private readonly string profileDirectory;
    private readonly ConcurrentBag<WeakReference<InferenceSession>> trackedSessions = [];
    private int disposed;

    private OrtPartitionProfileCollector()
    {
        profileDirectory = Path.Join(Path.GetTempPath(), $"trackdub-ort-profile-{Guid.NewGuid():N}");
        Directory.CreateDirectory(profileDirectory);
    }

    public static OrtPartitionProfileCollector? Current => ActiveScope.Value;

    public static OrtPartitionProfileCollector BeginScope()
    {
        var collector = new OrtPartitionProfileCollector();
        ActiveScope.Value = collector;
        return collector;
    }

    public void ConfigureSessionOptions(SessionOptions options)
    {
        ArgumentNullException.ThrowIfNull(options);
        if (Volatile.Read(ref disposed) != 0)
        {
            return;
        }

        string prefix = Path.Join(profileDirectory, $"sess-{Guid.NewGuid():N}");
        options.EnableProfiling = true;
        options.ProfileOutputPathPrefix = prefix;
    }

    public void TrackSession(InferenceSession session)
    {
        ArgumentNullException.ThrowIfNull(session);
        if (Volatile.Read(ref disposed) != 0)
        {
            return;
        }

        trackedSessions.Add(new WeakReference<InferenceSession>(session));
    }

    public OrtPartitionProfileSummary CompleteAndAnalyze(ExecutionProviderKind requestedProvider)
    {
        string targetEpName = ResolveOrtProviderName(requestedProvider);
        List<string> profileFiles = [];

        while (trackedSessions.TryTake(out WeakReference<InferenceSession>? weakRef))
        {
            if (!weakRef.TryGetTarget(out InferenceSession? session))
            {
                continue;
            }

            try
            {
                string? path = session.EndProfiling();
                if (!string.IsNullOrWhiteSpace(path) && File.Exists(path))
                {
                    profileFiles.Add(path);
                }
            }
            catch (Exception ex) when (ex is ObjectDisposedException or OnnxRuntimeException or InvalidOperationException or IOException)
            {
            }
        }

        // Also sweep any profile JSON files already flushed to profileDirectory by disposed sessions.
        if (Directory.Exists(profileDirectory))
        {
            foreach (string file in Directory.EnumerateFiles(profileDirectory, "*.json"))
            {
                if (!profileFiles.Contains(file, StringComparer.OrdinalIgnoreCase))
                {
                    profileFiles.Add(file);
                }
            }
        }

        int targetNodes = 0;
        int cpuNodes = 0;
        int memcpyNodes = 0;
        int totalNodes = 0;
        long targetDurationUs = 0;
        long cpuDurationUs = 0;
        long totalDurationUs = 0;

        foreach (string file in profileFiles)
        {
            try
            {
                using FileStream stream = File.OpenRead(file);
                OrtPartitionProfileSummary chunk = ParseProfileStream(stream, targetEpName);
                targetNodes += chunk.TargetProviderNodeCount;
                cpuNodes += chunk.CpuNodeCount;
                memcpyNodes += chunk.MemcpyNodeCount;
                totalNodes += chunk.TotalNodeCount;
                targetDurationUs += chunk.TargetProviderDurationUs;
                cpuDurationUs += chunk.CpuDurationUs;
                totalDurationUs += chunk.TotalDurationUs;
            }
            catch (Exception ex) when (ex is IOException or UnauthorizedAccessException or JsonException)
            {
            }
        }

        return new OrtPartitionProfileSummary(
            targetEpName,
            targetNodes,
            cpuNodes,
            memcpyNodes,
            totalNodes,
            targetDurationUs,
            cpuDurationUs,
            totalDurationUs,
            profileFiles.Count);
    }

    public static OrtPartitionProfileSummary ParseProfileJson(string profileJson, string targetEpName)
    {
        if (string.IsNullOrWhiteSpace(profileJson))
        {
            return new OrtPartitionProfileSummary(targetEpName, 0, 0, 0, 0, 0, 0, 0, 0);
        }

        byte[] utf8 = Encoding.UTF8.GetBytes(profileJson);
        using var stream = new MemoryStream(utf8, writable: false);
        return ParseProfileStream(stream, targetEpName);
    }

    public static OrtPartitionProfileSummary ParseProfileStream(Stream profileStream, string targetEpName)
    {
        ArgumentNullException.ThrowIfNull(profileStream);

        const int BufferSize = 65536;
        byte[] buffer = ArrayPool<byte>.Shared.Rent(BufferSize);
        try
        {
            int bytesRead = profileStream.Read(buffer, 0, buffer.Length);
            if (bytesRead == 0)
            {
                return new OrtPartitionProfileSummary(targetEpName, 0, 0, 0, 0, 0, 0, 0, 0);
            }

            bool isFinalBlock = bytesRead < buffer.Length;
            var readerState = new JsonReaderState(new JsonReaderOptions { AllowTrailingCommas = true });
            var reader = new Utf8JsonReader(buffer.AsSpan(0, bytesRead), isFinalBlock, readerState);

            int targetNodes = 0;
            int cpuNodes = 0;
            int memcpyNodes = 0;
            int totalNodes = 0;
            long targetDurationUs = 0;
            long cpuDurationUs = 0;
            long totalDurationUs = 0;

            static bool ReadNext(Stream stream, ref byte[] buf, ref int len, ref Utf8JsonReader r)
            {
                while (!r.Read())
                {
                    if (r.IsFinalBlock)
                    {
                        return false;
                    }

                    int consumed = (int)r.BytesConsumed;
                    int remaining = len - consumed;
                    if (remaining > 0)
                    {
                        Buffer.BlockCopy(buf, consumed, buf, 0, remaining);
                    }

                    if (remaining == buf.Length)
                    {
                        byte[] larger = ArrayPool<byte>.Shared.Rent(buf.Length * 2);
                        Buffer.BlockCopy(buf, 0, larger, 0, remaining);
                        ArrayPool<byte>.Shared.Return(buf);
                        buf = larger;
                    }

                    int n = stream.Read(buf, remaining, buf.Length - remaining);
                    len = remaining + n;
                    bool eof = n == 0;
                    r = new Utf8JsonReader(buf.AsSpan(0, len), eof, r.CurrentState);
                }

                return true;
            }

            if (!ReadNext(profileStream, ref buffer, ref bytesRead, ref reader) || reader.TokenType != JsonTokenType.StartArray)
            {
                return new OrtPartitionProfileSummary(targetEpName, 0, 0, 0, 0, 0, 0, 0, 0);
            }

            while (ReadNext(profileStream, ref buffer, ref bytesRead, ref reader))
            {
                if (reader.TokenType == JsonTokenType.EndArray)
                {
                    break;
                }

                if (reader.TokenType != JsonTokenType.StartObject)
                {
                    continue;
                }

                string? cat = null;
                long dur = 0;
                string? opName = null;
                string? provider = null;
                int objDepth = reader.CurrentDepth;

                while (ReadNext(profileStream, ref buffer, ref bytesRead, ref reader))
                {
                    if (reader.TokenType == JsonTokenType.EndObject && reader.CurrentDepth == objDepth)
                    {
                        break;
                    }

                    if (reader.TokenType != JsonTokenType.PropertyName)
                    {
                        continue;
                    }

                    int propDepth = reader.CurrentDepth;
                    if (propDepth == objDepth + 1)
                    {
                        if (reader.ValueTextEquals("cat"u8))
                        {
                            if (ReadNext(profileStream, ref buffer, ref bytesRead, ref reader) && reader.TokenType == JsonTokenType.String)
                            {
                                cat = reader.GetString();
                            }
                        }
                        else if (reader.ValueTextEquals("dur"u8))
                        {
                            if (ReadNext(profileStream, ref buffer, ref bytesRead, ref reader) && reader.TokenType == JsonTokenType.Number && reader.TryGetInt64(out long parsedDur))
                            {
                                dur = Math.Max(0L, parsedDur);
                            }
                        }
                        else if (reader.ValueTextEquals("args"u8))
                        {
                            if (ReadNext(profileStream, ref buffer, ref bytesRead, ref reader) && reader.TokenType == JsonTokenType.StartObject)
                            {
                                int argsDepth = reader.CurrentDepth;
                                while (ReadNext(profileStream, ref buffer, ref bytesRead, ref reader))
                                {
                                    if (reader.TokenType == JsonTokenType.EndObject && reader.CurrentDepth == argsDepth)
                                    {
                                        break;
                                    }

                                    if (reader.TokenType != JsonTokenType.PropertyName || reader.CurrentDepth != argsDepth + 1)
                                    {
                                        continue;
                                    }

                                    if (reader.ValueTextEquals("op_name"u8))
                                    {
                                        if (ReadNext(profileStream, ref buffer, ref bytesRead, ref reader) && reader.TokenType == JsonTokenType.String)
                                        {
                                            opName = reader.GetString();
                                        }
                                    }
                                    else if (reader.ValueTextEquals("provider"u8))
                                    {
                                        if (ReadNext(profileStream, ref buffer, ref bytesRead, ref reader) && reader.TokenType == JsonTokenType.String)
                                        {
                                            provider = reader.GetString();
                                        }
                                    }
                                }
                            }
                        }
                    }
                }

                if (!string.Equals(cat, "Node", StringComparison.OrdinalIgnoreCase))
                {
                    continue;
                }

                totalNodes++;
                totalDurationUs += dur;

                if (string.Equals(opName, "MemcpyFromHost", StringComparison.OrdinalIgnoreCase) ||
                    string.Equals(opName, "MemcpyToHost", StringComparison.OrdinalIgnoreCase))
                {
                    memcpyNodes++;
                }

                if (string.Equals(provider, targetEpName, StringComparison.OrdinalIgnoreCase))
                {
                    targetNodes++;
                    targetDurationUs += dur;
                }
                else if (string.Equals(provider, "CPUExecutionProvider", StringComparison.OrdinalIgnoreCase))
                {
                    cpuNodes++;
                    cpuDurationUs += dur;
                }
            }

            return new OrtPartitionProfileSummary(
                targetEpName,
                targetNodes,
                cpuNodes,
                memcpyNodes,
                totalNodes,
                targetDurationUs,
                cpuDurationUs,
                totalDurationUs,
                1);
        }
        finally
        {
            ArrayPool<byte>.Shared.Return(buffer);
        }
    }

    public static string ResolveOrtProviderName(ExecutionProviderKind provider) => provider switch
    {
        ExecutionProviderKind.Cuda => "CUDAExecutionProvider",
        ExecutionProviderKind.DirectMl => "DmlExecutionProvider",
        ExecutionProviderKind.TensorRTRtx => "NvTensorRTRTXExecutionProvider",
        ExecutionProviderKind.TensorRt => "TensorrtExecutionProvider",
        ExecutionProviderKind.OpenVino or ExecutionProviderKind.OpenVinoCatalog => "OpenVINOExecutionProvider",
        ExecutionProviderKind.Qnn => "QNNExecutionProvider",
        ExecutionProviderKind.VitisAi => "VitisAIExecutionProvider",
        ExecutionProviderKind.Migraphx => "MIGraphXExecutionProvider",
        ExecutionProviderKind.AmdGpu => "ROCMExecutionProvider",
        ExecutionProviderKind.CoreMl => "CoreMLExecutionProvider",
        ExecutionProviderKind.Dnnl => "DnnlExecutionProvider",
        _ => "CPUExecutionProvider",
    };

    public void Dispose()
    {
        if (Interlocked.Exchange(ref disposed, 1) != 0)
        {
            return;
        }

        if (ReferenceEquals(ActiveScope.Value, this))
        {
            ActiveScope.Value = null;
        }

        try
        {
            if (Directory.Exists(profileDirectory))
            {
                Directory.Delete(profileDirectory, recursive: true);
            }
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
        {
        }
    }
}

public sealed record OrtPartitionProfileSummary(
    string TargetExecutionProviderName,
    int TargetProviderNodeCount,
    int CpuNodeCount,
    int MemcpyNodeCount,
    int TotalNodeCount,
    long TargetProviderDurationUs,
    long CpuDurationUs,
    long TotalDurationUs,
    int ProfileFileCount)
{
    public double TargetProviderDurationPercent =>
        TotalDurationUs > 0 ? TargetProviderDurationUs * 100.0 / TotalDurationUs : 0.0;

    public bool IsPathologicalFallback =>
        TotalNodeCount > 0 &&
        (TargetProviderNodeCount == 0 ||
         (MemcpyNodeCount >= OrtPartitionProfileCollector.PathologicalMemcpyNodeThreshold &&
          MemcpyNodeCount > TargetProviderNodeCount * OrtPartitionProfileCollector.PathologicalMemcpyToTargetRatio));

    public Dictionary<string, double> ToPartitionCoverageMap() => new(StringComparer.Ordinal)
    {
        ["targetProviderNodes"] = TargetProviderNodeCount,
        ["cpuNodes"] = CpuNodeCount,
        ["memcpyNodes"] = MemcpyNodeCount,
        ["totalNodes"] = TotalNodeCount,
        ["targetProviderDurationPct"] = Math.Round(TargetProviderDurationPercent, 2),
        ["profileFiles"] = ProfileFileCount,
    };
}
