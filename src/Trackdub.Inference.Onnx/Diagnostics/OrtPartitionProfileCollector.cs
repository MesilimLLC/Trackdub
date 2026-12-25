using System.Collections.Concurrent;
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
                string json = File.ReadAllText(file);
                OrtPartitionProfileSummary chunk = ParseProfileJson(json, targetEpName);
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

        using JsonDocument document = JsonDocument.Parse(profileJson);
        if (document.RootElement.ValueKind != JsonValueKind.Array)
        {
            return new OrtPartitionProfileSummary(targetEpName, 0, 0, 0, 0, 0, 0, 0, 0);
        }

        int targetNodes = 0;
        int cpuNodes = 0;
        int memcpyNodes = 0;
        int totalNodes = 0;
        long targetDurationUs = 0;
        long cpuDurationUs = 0;
        long totalDurationUs = 0;

        foreach (JsonElement item in document.RootElement.EnumerateArray())
        {
            if (item.ValueKind != JsonValueKind.Object ||
                !item.TryGetProperty("cat", out JsonElement category) ||
                !string.Equals(category.GetString(), "Node", StringComparison.OrdinalIgnoreCase))
            {
                continue;
            }

            totalNodes++;
            long durationUs = item.TryGetProperty("dur", out JsonElement durEl) && durEl.TryGetInt64(out long parsedDur)
                ? Math.Max(0L, parsedDur)
                : 0L;
            totalDurationUs += durationUs;

            if (!item.TryGetProperty("args", out JsonElement args) || args.ValueKind != JsonValueKind.Object)
            {
                continue;
            }

            if (args.TryGetProperty("op_name", out JsonElement opEl))
            {
                string? opName = opEl.GetString();
                if (string.Equals(opName, "MemcpyFromHost", StringComparison.OrdinalIgnoreCase) ||
                    string.Equals(opName, "MemcpyToHost", StringComparison.OrdinalIgnoreCase))
                {
                    memcpyNodes++;
                }
            }

            if (!args.TryGetProperty("provider", out JsonElement providerEl))
            {
                continue;
            }

            string? provider = providerEl.GetString();
            if (string.Equals(provider, targetEpName, StringComparison.OrdinalIgnoreCase))
            {
                targetNodes++;
                targetDurationUs += durationUs;
            }
            else if (string.Equals(provider, "CPUExecutionProvider", StringComparison.OrdinalIgnoreCase))
            {
                cpuNodes++;
                cpuDurationUs += durationUs;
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
