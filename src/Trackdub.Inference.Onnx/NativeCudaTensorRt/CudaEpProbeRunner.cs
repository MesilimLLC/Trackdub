using System.Diagnostics;
using System.Text;

namespace Trackdub.Inference.Onnx.NativeCudaTensorRt;

/// <summary>
/// Result of the sacrificial CUDA probe: success means a subprocess created a CUDA
/// InferenceSession and executed a real kernel; failure carries operator-readable detail.
/// </summary>
internal sealed record CudaEpProbeResult(bool Success, string Detail);

/// <summary>
/// Validates CUDA execution provider viability in a sacrificial copy of the worker process.
/// CUDA EP failures (missing or mismatched cuDNN/cudart, unsupported GPU, broken driver) are
/// native crashes that terminate the host process without a managed exception. Running the
/// first real CUDA session in a throwaway subprocess converts that uncontrolled death into a
/// managed fail-closed result: if the probe crashes, the host survives and reports CUDA as
/// unavailable. The result is cached for the process lifetime because EP viability does not
/// change within a process.
/// </summary>
internal static class CudaEpProbeRunner
{
    public const string ProbeArgument = "--probe-cuda-ep";
    public const string SuccessMarker = "cuda-ep-probe-ok";

    private const int ProbeTimeoutMilliseconds = 120_000;

    private static readonly Lazy<CudaEpProbeResult> CachedResult =
        new(RunProbeSafely, LazyThreadSafetyMode.ExecutionAndPublication);

    public static CudaEpProbeResult Probe() => CachedResult.Value;

    /// <summary>Starts the probe in the background so bootstrap does not pay its latency later.</summary>
    public static void KickOffInBackground() => _ = Task.Run(static () => _ = Probe());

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

        using var process = new Process();
        process.StartInfo = CreateStartInfo(processPath);

        var stdout = new StringBuilder();
        var stderr = new StringBuilder();
        process.OutputDataReceived += (_, e) => { if (e.Data is not null) stdout.AppendLine(e.Data); };
        process.ErrorDataReceived += (_, e) => { if (e.Data is not null) stderr.AppendLine(e.Data); };

        process.Start();
        process.BeginOutputReadLine();
        process.BeginErrorReadLine();

        if (!process.WaitForExit(ProbeTimeoutMilliseconds))
        {
            try { process.Kill(entireProcessTree: true); } catch (InvalidOperationException) { }
            return new CudaEpProbeResult(false, $"CUDA probe did not finish within {ProbeTimeoutMilliseconds / 1000} s.");
        }

        process.WaitForExit();
        bool succeeded = process.ExitCode == 0 && stdout.ToString().Contains(SuccessMarker, StringComparison.Ordinal);
        if (succeeded)
        {
            return new CudaEpProbeResult(true, "CUDA execution provider probe created a session and ran a kernel.");
        }

        string tail = Tail(stderr.ToString(), 400);
        return new CudaEpProbeResult(
            false,
            $"CUDA probe process exited with code {process.ExitCode}. {(tail.Length > 0 ? $"stderr tail: {tail}" : "No diagnostics were captured.")}");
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

    private static string Tail(string text, int maxLength) =>
        text.Length <= maxLength ? text : text[^maxLength..];
}
