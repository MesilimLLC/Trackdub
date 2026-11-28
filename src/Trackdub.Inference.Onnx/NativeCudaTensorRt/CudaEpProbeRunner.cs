using System.Diagnostics;
using Microsoft.ML.OnnxRuntime;
using System.Text;
using System.Text.Json;
using Trackdub.Inference.Onnx.Runtime;

namespace Trackdub.Inference.Onnx.NativeCudaTensorRt;

/// <summary>
/// Result of the sacrificial CUDA probe: success means a subprocess created a CUDA
/// InferenceSession and executed a real kernel; failure carries operator-readable detail.
/// </summary>
internal sealed record CudaEpProbeResult(bool Success, string Detail);

/// <summary>
/// Validates CUDA execution provider viability in sacrificial copies of the worker process.
/// CUDA EP failures (missing or mismatched cuDNN/cudart, unsupported GPU, broken driver) are
/// native crashes that terminate the host process without a managed exception. Running the
/// first real CUDA session in a throwaway subprocess converts that uncontrolled death into a
/// managed fail-closed result: if the probe crashes, the host survives and reports CUDA as
/// unavailable.
/// </summary>
/// <remarks>
/// Probing is aggressive rather than conservative because the probe itself is the arbiter:
/// when the as-is environment fails, every correctly-paired cuDNN/CUDA installation discoverable
/// on the machine is tried empirically with a corrected probe environment, and a winning
/// correction is applied to this process's PATH. Guessing wrong costs nothing the conservative
/// path would not have paid anyway, since a wrong guess still dies in the subprocess.
///
/// Probe outcomes are cached on disk keyed by a fingerprint of the machine inputs that
/// determine them (the resolved cuDNN/cudart identities, the nvcuda driver dll, the ORT
/// binary). The cache is what keeps the probe's subprocess cost out of the warm path on every
/// worker restart after the first. Positive entries live for days because their inputs are
/// fingerprinted; negative entries expire within an hour because breakage is often transient
/// (driver update in progress, GPU busy) or repaired by installing software, which changes no
/// fingerprint input.
/// </remarks>
internal static class CudaEpProbeRunner
{
    private const string ProbeArgument = "--probe-cuda-ep";
    private const string SuccessMarker = "cuda-ep-probe-ok";
    private const int ManagedFailureExitCode = 3;
    private const int InvalidOutputExitCode = 4;

    private const int ProbeTimeoutMilliseconds = 120_000;

    private static readonly Lazy<CudaEpProbeResult> CachedResult =
        new(RunProbeSafely, LazyThreadSafetyMode.ExecutionAndPublication);

    public static CudaEpProbeResult Probe() => CachedResult.Value;

    /// <summary>Starts the probe in the background so bootstrap does not pay its latency later.</summary>
    public static void KickOffInBackground() => _ = Task.Run(static () => _ = Probe());

    /// <summary>True when a command-line argument requests sacrificial probe mode.</summary>
    public static bool IsProbeArgument(string? argument) =>
        string.Equals(argument, ProbeArgument, StringComparison.Ordinal);

    /// <summary>
    /// Child side of the probe contract, executed inside the sacrificial subprocess: create a
    /// CUDA session over the embedded probe model and run one inference. Conv of the negative
    /// input plane with the all-ones kernel is negative everywhere, so Relu must yield exactly
    /// 0; an identity/pass-through bug would return the input unchanged. Any managed failure
    /// exits nonzero; a native crash is observed by the parent as a nonzero exit with whatever
    /// stderr was captured.
    /// </summary>
    public static int RunProbeInProcess()
    {
        try
        {
            using var sessionOptions = new SessionOptions();
            sessionOptions.AppendExecutionProvider_CUDA(deviceId: 0);
            using var session = new InferenceSession(CudaProbeModel.BuildProbeModel(), sessionOptions);
            using IDisposableReadOnlyCollection<DisposableNamedOnnxValue> results = session.Run(CudaProbeModel.CreateInputs());
            float output = results[0].AsTensor<float>().GetValue(0);
            if (output != 0f)
            {
                Console.Error.WriteLine($"[probe] probe output was {output}, not 0; the CUDA kernel did not execute correctly.");
                return InvalidOutputExitCode;
            }

            Console.WriteLine(SuccessMarker);
            Console.Out.Flush();
            return 0;
        }
        catch (Exception ex)
        {
            Console.Error.WriteLine($"[probe] CUDA probe failed: {ex}");
            return ManagedFailureExitCode;
        }
    }

    private static CudaEpProbeResult RunProbeSafely()
    {
        try
        {
            return RunProbe();
        }
        catch (Exception ex)
        {
            return new CudaEpProbeResult(false, $"CUDA probe could not run: {ex.Message}");
        }
    }

    private static CudaEpProbeResult RunProbe()
    {
        string? processPath = Environment.ProcessPath;
        if (string.IsNullOrEmpty(processPath) || !File.Exists(processPath))
        {
            return new CudaEpProbeResult(false, "CUDA probe needs the worker executable path, which is unavailable.");
        }

        string fingerprint = ProbeCache.ComputeFingerprint();
        CudaEpProbeResult? cached = TryUseCachedResult();
        if (cached is not null)
        {
            return cached;
        }

        CudaEpProbeResult asIs = SpawnProbe(prependOverride: null);
        if (asIs.Success)
        {
            ProbeCache.Write(new ProbeCacheEntry(fingerprint, true, [], asIs.Detail));
            return asIs;
        }

        return ProbeWithRepair(asIs);
    }

    private static CudaEpProbeResult? TryUseCachedResult()
    {
        ProbeCacheEntry? cached = ProbeCache.Read();
        if (cached is null) return null;
        if (cached.Fingerprint != ProbeCache.ComputeFingerprint()) return null;
        if (!cached.IsFresh()) return null;

        if (!cached.Success)
        {
            return new CudaEpProbeResult(false, $"CUDA probe recently failed for this machine configuration (cached): {cached.Detail}");
        }

        if (!cached.PrependDirectoriesExist())
        {
            return null;
        }

        ProbeCache.ApplyPrepend(cached.Prepend);
        return new CudaEpProbeResult(true, $"CUDA execution provider viability proven by a recent probe (cached). {cached.Detail}");
    }

    // The as-is environment failed. Instead of degrading, try every correctly-paired
    // installation on the machine empirically: a winning correction is applied to this
    // process so the real session creation inherits it.
    private static CudaEpProbeResult ProbeWithRepair(CudaEpProbeResult asIs)
    {
        string fingerprint = ProbeCache.ComputeFingerprint();
        IReadOnlyList<string> candidates = WindowsCudaRuntimeDiscovery.FindPreferredPrepend();
        if (candidates.Count == 0)
        {
            ProbeCache.Write(new ProbeCacheEntry(fingerprint, false, [], asIs.Detail));
            return asIs;
        }

        CudaEpProbeResult repaired = SpawnProbe(candidates);
        if (repaired.Success)
        {
            ProbeCache.ApplyPrepend(candidates);
            ProbeCache.Write(new ProbeCacheEntry(fingerprint, true, candidates.ToArray(), repaired.Detail));
            return new CudaEpProbeResult(
                true,
                $"CUDA probe failed as-is but passed with the discovered cuDNN/CUDA pairing, which was applied to this process. {repaired.Detail}");
        }

        string detail = $"{asIs.Detail} Repaired-pairing probe also failed: {repaired.Detail}";
        ProbeCache.Write(new ProbeCacheEntry(fingerprint, false, [], detail));
        return new CudaEpProbeResult(false, detail);
    }

    private static CudaEpProbeResult SpawnProbe(IReadOnlyList<string>? prependOverride)
    {
        using var process = new Process();
        process.StartInfo = CreateStartInfo(Environment.ProcessPath!);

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
            return new CudaEpProbeResult(false, $"CUDA probe did not finish within {ProbeTimeoutMilliseconds / 1000} s.");
        }

        process.WaitForExit();
        if (process.ExitCode == 0 && stdout.ToString().Contains(SuccessMarker, StringComparison.Ordinal))
        {
            return new CudaEpProbeResult(true, "CUDA execution provider probe created a session and ran a kernel.");
        }

        return new CudaEpProbeResult(false, DescribeFailure(process, stderr));
    }

    private static string DescribeFailure(Process process, StringBuilder stderr)
    {
        string tail = Tail(stderr.ToString());
        string diagnostics = tail.Length > 0 ? $"stderr tail: {tail}" : "No diagnostics were captured.";
        return $"CUDA probe process exited with code {process.ExitCode}. {diagnostics}";
    }

    private static void AppendIfData(StringBuilder builder, string? data)
    {
        if (data is not null) builder.AppendLine(data);
    }

    internal static ProcessStartInfo CreateStartInfo(string processPath)
    {
        return new ProcessStartInfo
        {
            FileName = processPath,
            Arguments = ProbeArgument,
            UseShellExecute = false,
            RedirectStandardInput = true,
            RedirectStandardOutput = true,
            RedirectStandardError = true,
            CreateNoWindow = true,
            KillOnParentExit = true,
        };
    }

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
    private static readonly string CachePath = Path.Join(
        Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),
        "Trackdub",
        "cuda-ep-probe-cache.json");

    public static ProbeCacheEntry? Read()
    {
        try
        {
            return File.Exists(CachePath)
                ? JsonSerializer.Deserialize<ProbeCacheEntry>(File.ReadAllText(CachePath))
                : null;
        }
        catch
        {
            return null;
        }
    }

    public static void Write(ProbeCacheEntry entry)
    {
        try
        {
            Directory.CreateDirectory(Path.GetDirectoryName(CachePath)!);
            string temp = CachePath + ".tmp";
            File.WriteAllText(temp, JsonSerializer.Serialize(entry));
            File.Move(temp, CachePath, overwrite: true);
        }
        catch
        {
            // A cache that cannot be written only costs a repeated probe.
        }
    }

    /// <summary>
    /// Applies a winning pairing to this process's PATH exactly as discovery would, so the
    /// real CUDA session creation inherits the environment the probe validated empirically.
    /// </summary>
    public static void ApplyPrepend(IReadOnlyList<string> directories)
    {
        if (directories.Count == 0)
        {
            return;
        }

        string current = Environment.GetEnvironmentVariable("PATH") ?? string.Empty;
        string addition = string.Join(Path.PathSeparator, directories);
        Environment.SetEnvironmentVariable("PATH", addition + Path.PathSeparator + current);
    }

    /// <summary>
    /// Fingerprints the machine inputs that determine the probe outcome: the identities of the
    /// cuDNN the loader resolves, the CUDA runtime, the nvcuda driver dll (driver updates are
    /// a probe-relevant change), and the ORT binary. Any change to an input invalidates the
    /// cache, which is what makes multi-day positive caching sound.
    /// </summary>
    public static string ComputeFingerprint()
    {
        string nvcuda = Path.Join(
            Environment.GetFolderPath(Environment.SpecialFolder.System),
            "nvcuda.dll");
        string ort = Path.Join(AppContext.BaseDirectory, "onnxruntime.dll");
        return string.Join('|', new[]
        {
            FileFingerprint(WindowsCudaRuntimeDiscovery.ResolveCudnnOnSearchPath()),
            FileFingerprint(ResolveFirstCudaRuntimeOnSearchPath()),
            FileFingerprint(File.Exists(nvcuda) ? nvcuda : null),
            FileFingerprint(File.Exists(ort) ? ort : null),
        });
    }

    private static string? ResolveFirstCudaRuntimeOnSearchPath()
    {
        string path = Environment.GetEnvironmentVariable("PATH") ?? string.Empty;
        foreach (string dir in path.Split(Path.PathSeparator, StringSplitOptions.RemoveEmptyEntries))
        {
            try
            {
                string? cudart = Directory.EnumerateFiles(dir, "cudart64_*.dll").FirstOrDefault();
                if (cudart is not null)
                {
                    return cudart;
                }
            }
            catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
            {
                // Unreadable PATH entries carry no fingerprint information.
            }
        }

        return null;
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
