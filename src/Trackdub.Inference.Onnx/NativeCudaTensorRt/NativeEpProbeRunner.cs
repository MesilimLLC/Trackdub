using System.Diagnostics;
using Microsoft.ML.OnnxRuntime;
using System.Text;
using System.Text.Json;
using Trackdub.Inference.Onnx.Runtime;
using Trackdub.Inference.Onnx.Runtime.Planning;

namespace Trackdub.Inference.Onnx.NativeCudaTensorRt;

/// <summary>Which native NVIDIA execution provider a probe run proves viable.</summary>
internal enum NativeGpuProbeKind
{
    Cuda,
    TensorRt,
}

/// <summary>
/// Result of a sacrificial probe: success means a subprocess created a session on the probed
/// provider and executed a real kernel; failure carries operator-readable detail.
/// </summary>
internal sealed record NativeEpProbeResult(bool Success, string Detail);

/// <summary>
/// Validates native NVIDIA execution provider viability in sacrificial copies of the worker
/// process. CUDA and classic TensorRT EP failures (missing or mismatched cuDNN/cudart/nvinfer,
/// unsupported GPU, broken driver) are native crashes that terminate the host process without a
/// managed exception. Running the first real session in a throwaway subprocess converts that
/// uncontrolled death into a managed fail-closed result: if the probe crashes, the host survives
/// and reports the provider as unavailable.
/// </summary>
/// <remarks>
/// Probing is aggressive rather than conservative because the probe itself is the arbiter:
/// when the as-is environment fails, every correctly-paired cuDNN/CUDA installation discoverable
/// on the machine is tried empirically with a corrected probe environment, and a winning
/// correction is applied to this process's PATH. Guessing wrong costs nothing the conservative
/// path would not have paid anyway, since a wrong guess still dies in the subprocess. TensorRT
/// depends on the same cuDNN/cudart pairing, so the same repair candidates apply; a broken
/// nvinfer installation itself has no repair and is cached negative.
///
/// Probe outcomes are cached on disk per provider, keyed by a fingerprint of the machine inputs
/// that determine them (the resolved cuDNN/cudart identities, the nvcuda driver dll, the ORT
/// binary, plus nvinfer for TensorRT). The cache is what keeps the probe's subprocess cost out
/// of the warm path on every worker restart after the first. Positive entries live for days
/// because their inputs are fingerprinted; negative entries expire within an hour because
/// breakage is often transient (driver update in progress, GPU busy) or repaired by installing
/// software, which changes no fingerprint input.
/// </remarks>
internal static class NativeEpProbeRunner
{
    private const int ManagedFailureExitCode = 3;
    private const int InvalidOutputExitCode = 4;

    private const int ProbeTimeoutMilliseconds = 120_000;

    private static readonly Lazy<NativeEpProbeResult> CachedCudaResult =
        new(static () => RunProbeSafely(NativeGpuProbeKind.Cuda), LazyThreadSafetyMode.ExecutionAndPublication);

    private static readonly Lazy<NativeEpProbeResult> CachedTensorRtResult =
        new(static () => RunProbeSafely(NativeGpuProbeKind.TensorRt), LazyThreadSafetyMode.ExecutionAndPublication);

    public static NativeEpProbeResult Probe(NativeGpuProbeKind kind) =>
        kind == NativeGpuProbeKind.Cuda ? CachedCudaResult.Value : CachedTensorRtResult.Value;

    /// <summary>
    /// Starts the CUDA probe in the background so bootstrap does not pay its latency later.
    /// TensorRT is kicked only when its libraries are present at all: probing a machine without
    /// TensorRT would just burn a subprocess on a statically knowable negative.
    /// </summary>
    public static void KickOffInBackground() => _ = Task.Run(static () =>
    {
        _ = Probe(NativeGpuProbeKind.Cuda);
        if (NativeTensorRtLibraryProbe.IsNativeTensorRtAvailable())
        {
            _ = Probe(NativeGpuProbeKind.TensorRt);
        }
    });

    /// <summary>True when a command-line argument requests sacrificial probe mode.</summary>
    public static bool IsProbeArgument(string? argument) =>
        string.Equals(argument, ProbeArgument(NativeGpuProbeKind.Cuda), StringComparison.Ordinal)
        || string.Equals(argument, ProbeArgument(NativeGpuProbeKind.TensorRt), StringComparison.Ordinal);

    /// <summary>
    /// Child side of the probe contract, executed inside the sacrificial subprocess: create a
    /// session on the probed provider over the embedded probe model and run one inference. Conv
    /// of the negative input plane with the all-ones kernel is negative everywhere, so Relu must
    /// yield exactly 0; an identity/pass-through bug would return the input unchanged. Any
    /// managed failure exits nonzero; a native crash is observed by the parent as a nonzero exit
    /// with whatever stderr was captured.
    /// </summary>
    public static int RunProbeInProcess()
    {
        NativeGpuProbeKind kind = Environment.GetCommandLineArgs()
            .Any(static arg => string.Equals(arg, ProbeArgument(NativeGpuProbeKind.TensorRt), StringComparison.Ordinal))
            ? NativeGpuProbeKind.TensorRt
            : NativeGpuProbeKind.Cuda;

        try
        {
            using var sessionOptions = new SessionOptions();
            AppendProbeProvider(sessionOptions, kind);
            return ExecuteProbeInference(sessionOptions, kind);
        }
        catch (Exception ex)
        {
            Console.Error.WriteLine($"[probe] {Label(kind)} probe failed: {ex}");
            return ManagedFailureExitCode;
        }
    }

    private static void AppendProbeProvider(SessionOptions sessionOptions, NativeGpuProbeKind kind)
    {
        if (kind == NativeGpuProbeKind.Cuda)
        {
            sessionOptions.AppendExecutionProvider_CUDA(deviceId: 0);
            return;
        }

        // The classic TensorRT EP with default options: no engine cache, so the probe exercises
        // a real engine build plus kernel execution against the machine's actual nvinfer/cuDNN/
        // cudart chain every time it runs uncached. The probe model's Conv weight is a baked
        // initializer (TensorRT only assigns convolutions with constant weights), so the engine
        // really contains the conv node instead of leaving it on CPU as an unverified fallback.
        using var providerOptions = new OrtTensorRTProviderOptions();
        sessionOptions.AppendExecutionProvider_Tensorrt(providerOptions);
    }

    private static int ExecuteProbeInference(SessionOptions sessionOptions, NativeGpuProbeKind kind)
    {
        using var session = new InferenceSession(CudaProbeModel.BuildProbeModel(), sessionOptions);
        using IDisposableReadOnlyCollection<DisposableNamedOnnxValue> results = session.Run(CudaProbeModel.CreateInputs());
        float output = results[0].AsTensor<float>().GetValue(0);
        if (output != 0f)
        {
            Console.Error.WriteLine($"[probe] probe output was {output}, not 0; the {Label(kind)} kernel did not execute correctly.");
            return InvalidOutputExitCode;
        }

        Console.WriteLine(SuccessMarker(kind));
        Console.Out.Flush();
        return 0;
    }

    private static NativeEpProbeResult RunProbeSafely(NativeGpuProbeKind kind)
    {
        try
        {
            return RunProbe(kind);
        }
        catch (Exception ex)
        {
            return new NativeEpProbeResult(false, $"{Label(kind)} probe could not run: {ex.Message}");
        }
    }

    private static NativeEpProbeResult RunProbe(NativeGpuProbeKind kind)
    {
        string? processPath = Environment.ProcessPath;
        if (string.IsNullOrEmpty(processPath) || !File.Exists(processPath))
        {
            return new NativeEpProbeResult(false, $"{Label(kind)} probe needs the worker executable path, which is unavailable.");
        }

        string fingerprint = ProbeCache.ComputeFingerprint(kind);
        NativeEpProbeResult? cached = TryUseCachedResult(kind);
        if (cached is not null)
        {
            return cached;
        }

        NativeEpProbeResult asIs = SpawnProbe(kind, prependOverride: null);
        if (asIs.Success)
        {
            ProbeCache.Write(kind, new ProbeCacheEntry(fingerprint, true, [], asIs.Detail));
            return asIs;
        }

        return ProbeWithRepair(kind, asIs);
    }

    private static NativeEpProbeResult? TryUseCachedResult(NativeGpuProbeKind kind)
    {
        ProbeCacheEntry? cached = ProbeCache.Read(kind);
        if (cached is null) return null;
        if (cached.Fingerprint != ProbeCache.ComputeFingerprint(kind)) return null;
        if (!cached.IsFresh()) return null;

        if (!cached.Success)
        {
            return new NativeEpProbeResult(false, $"{Label(kind)} probe recently failed for this machine configuration (cached): {cached.Detail}");
        }

        if (!cached.PrependDirectoriesExist())
        {
            return null;
        }

        WindowsCudaRuntimeDiscovery.PrependToPath(cached.Prepend);
        return new NativeEpProbeResult(true, $"{Label(kind)} execution provider viability proven by a recent probe (cached). {cached.Detail}");
    }

    // The as-is environment failed. Instead of degrading, try every correctly-paired
    // installation on the machine empirically: a winning correction is applied to this
    // process so the real session creation inherits it.
    private static NativeEpProbeResult ProbeWithRepair(NativeGpuProbeKind kind, NativeEpProbeResult asIs)
    {
        string fingerprint = ProbeCache.ComputeFingerprint(kind);
        IReadOnlyList<string> candidates = WindowsCudaRuntimeDiscovery.FindPreferredPrepend();
        if (candidates.Count == 0)
        {
            ProbeCache.Write(kind, new ProbeCacheEntry(fingerprint, false, [], asIs.Detail));
            return asIs;
        }

        NativeEpProbeResult repaired = SpawnProbe(kind, candidates);
        if (repaired.Success)
        {
            WindowsCudaRuntimeDiscovery.PrependToPath(candidates);
            ProbeCache.Write(kind, new ProbeCacheEntry(fingerprint, true, candidates.ToArray(), repaired.Detail));
            return new NativeEpProbeResult(
                true,
                $"{Label(kind)} probe failed as-is but passed with the discovered cuDNN/CUDA pairing, which was applied to this process. {repaired.Detail}");
        }

        string detail = $"{asIs.Detail} Repaired-pairing probe also failed: {repaired.Detail}";
        ProbeCache.Write(kind, new ProbeCacheEntry(fingerprint, false, [], detail));
        return new NativeEpProbeResult(false, detail);
    }

    private static NativeEpProbeResult SpawnProbe(NativeGpuProbeKind kind, IReadOnlyList<string>? prependOverride)
    {
        using var process = new Process();
        process.StartInfo = CreateStartInfo(Environment.ProcessPath!, kind);

        if (prependOverride is not null)
        {
            string current = process.StartInfo.Environment["PATH"] ?? string.Empty;
            process.StartInfo.Environment["PATH"] =
                string.Join(Path.PathSeparator, prependOverride) + Path.PathSeparator + current;
        }

        var stdout = new StringBuilder();
        var stderr = new StringBuilder();
        process.OutputDataReceived += (_, e) => { AppendIfData(stdout, e.Data); };
        process.ErrorDataReceived += (_, e) => { AppendIfData(stderr, e.Data); };

        process.Start();
        process.BeginOutputReadLine();
        process.BeginErrorReadLine();

        if (!process.WaitForExit(ProbeTimeoutMilliseconds))
        {
            try { process.Kill(entireProcessTree: true); } catch (InvalidOperationException) { }
            return new NativeEpProbeResult(false, $"{Label(kind)} probe did not finish within {ProbeTimeoutMilliseconds / 1000} s.");
        }

        process.WaitForExit();
        if (process.ExitCode == 0 && stdout.ToString().Contains(SuccessMarker(kind), StringComparison.Ordinal))
        {
            return new NativeEpProbeResult(true, $"{Label(kind)} execution provider probe created a session and ran a kernel.");
        }

        return new NativeEpProbeResult(false, DescribeFailure(process, stderr, kind));
    }

    private static string DescribeFailure(Process process, StringBuilder stderr, NativeGpuProbeKind kind)
    {
        string tail = Tail(stderr.ToString());
        string diagnostics = tail.Length > 0 ? $"stderr tail: {tail}" : "No diagnostics were captured.";
        return $"{Label(kind)} probe process exited with code {process.ExitCode}. {diagnostics}";
    }

    private static void AppendIfData(StringBuilder builder, string? data)
    {
        if (data is not null) builder.AppendLine(data);
    }

    internal static ProcessStartInfo CreateStartInfo(string processPath, NativeGpuProbeKind kind)
    {
        return new ProcessStartInfo
        {
            FileName = processPath,
            Arguments = ProbeArgument(kind),
            UseShellExecute = false,
            RedirectStandardInput = true,
            RedirectStandardOutput = true,
            RedirectStandardError = true,
            CreateNoWindow = true,
            KillOnParentExit = true,
        };
    }

    internal static string ProbeArgument(NativeGpuProbeKind kind) =>
        kind == NativeGpuProbeKind.Cuda ? "--probe-cuda-ep" : "--probe-trt-ep";

    private static string SuccessMarker(NativeGpuProbeKind kind) =>
        kind == NativeGpuProbeKind.Cuda ? "cuda-ep-probe-ok" : "trt-ep-probe-ok";

    private static string Label(NativeGpuProbeKind kind) =>
        kind == NativeGpuProbeKind.Cuda ? "CUDA" : "TensorRT";

    private static string Tail(string text) =>
        text.Length <= 400 ? text : text[^400..];
}

/// <summary>
/// Persistent probe-outcome cache. Machine-wide correctness is never required: a corrupt or
/// unreadable cache is simply a miss, and writes are best-effort atomic (temp file plus move),
/// so concurrent workers at worst duplicate one probe.
/// </summary>
internal sealed record ProbeCacheEntry
{
    public string Fingerprint { get; init; } = string.Empty;
    public bool Success { get; init; }
    public string[] Prepend { get; init; } = [];
    public string Detail { get; init; } = string.Empty;
    public DateTimeOffset TimestampUtc { get; init; }

    public ProbeCacheEntry() { }

    public ProbeCacheEntry(string fingerprint, bool success, string[] prepend, string detail)
    {
        Fingerprint = fingerprint;
        Success = success;
        Prepend = prepend;
        Detail = detail;
        TimestampUtc = DateTimeOffset.UtcNow;
    }

    public bool IsFresh()
    {
        TimeSpan age = DateTimeOffset.UtcNow - TimestampUtc;
        TimeSpan lifetime = Success ? TimeSpan.FromDays(7) : TimeSpan.FromHours(1);
        return age >= TimeSpan.Zero && age < lifetime;
    }

    public bool PrependDirectoriesExist() => Prepend?.All(Directory.Exists) ?? false;
}

internal static class ProbeCache
{
    public static ProbeCacheEntry? Read(NativeGpuProbeKind kind)
    {
        try
        {
            string path = CachePath(kind);
            return File.Exists(path)
                ? JsonSerializer.Deserialize<ProbeCacheEntry>(File.ReadAllText(path))
                : null;
        }
        catch
        {
            return null;
        }
    }

    public static void Write(NativeGpuProbeKind kind, ProbeCacheEntry entry)
    {
        try
        {
            string path = CachePath(kind);
            Directory.CreateDirectory(Path.GetDirectoryName(path)!);
            string temp = path + ".tmp";
            File.WriteAllText(temp, JsonSerializer.Serialize(entry));
            File.Move(temp, path, overwrite: true);
        }
        catch
        {
            // A cache that cannot be written only costs a repeated probe.
        }
    }

    private static string CachePath(NativeGpuProbeKind kind) => Path.Join(
        Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),
        "Trackdub",
        kind == NativeGpuProbeKind.Cuda ? "cuda-ep-probe-cache.json" : "trt-ep-probe-cache.json");

    /// <summary>
    /// Fingerprints the machine inputs that determine the probe outcome: the identities of the
    /// cuDNN the loader resolves, the CUDA runtime, the nvcuda driver dll (driver updates are
    /// a probe-relevant change), and the ORT binary. TensorRT adds the resolved nvinfer.dll,
    /// since a TensorRT reinstallation changes the outcome without touching the CUDA inputs.
    /// Any change to an input invalidates the cache, which is what makes multi-day positive
    /// caching sound.
    /// </summary>
    public static string ComputeFingerprint(NativeGpuProbeKind kind)
    {
        string nvcuda = Path.Join(
            Environment.GetFolderPath(Environment.SpecialFolder.System),
            "nvcuda.dll");
        string ort = Path.Join(AppContext.BaseDirectory, "onnxruntime.dll");
        var inputs = new List<string>
        {
            FileFingerprint(WindowsCudaRuntimeDiscovery.ResolveCudnnOnSearchPath()),
            FileFingerprint(WindowsCudaRuntimeDiscovery.ResolveCudaRuntimeOnSearchPath()),
            FileFingerprint(File.Exists(nvcuda) ? nvcuda : null),
            FileFingerprint(File.Exists(ort) ? ort : null),
            // A toolkit or cuDNN installed off PATH after a failed probe changes only the repair
            // pairing; without it here a cached failure would hide the new install.
            string.Join(';', WindowsCudaRuntimeDiscovery.FindPreferredPrepend()),
        };
        if (kind == NativeGpuProbeKind.TensorRt)
        {
            inputs.Add(FileFingerprint(WindowsCudaRuntimeDiscovery.ResolveOnSearchPath("nvinfer_10.dll")));
        }

        return string.Join('|', inputs);
    }

    private static string FileFingerprint(string? path)
    {
        if (path is null || !File.Exists(path))
        {
            return "none";
        }

        var info = new FileInfo(path);
        return $"{info.FullName}:{info.Length}:{info.LastWriteTimeUtc.Ticks}";
    }
}
