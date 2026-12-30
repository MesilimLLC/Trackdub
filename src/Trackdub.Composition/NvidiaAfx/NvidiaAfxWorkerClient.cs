using System.Diagnostics;
using System.Text;
using System.Text.Json;

namespace Trackdub.Composition.NvidiaAfx;

/// <summary>
/// Runs NVIDIA Maxine AFX probes and enhancement in an isolated child process
/// (<c>afx-worker/Trackdub.AfxWorker.exe</c>) so AFX's bundled CUDA 12 / TensorRT 10
/// (<c>nvinfer_10.dll</c>) and OpenSSL 3 libraries never collide with Trackdub's own
/// CUDA 13 / TensorRT runtime in the host process.
/// </summary>
internal static class NvidiaAfxWorkerClient
{
    public const string WorkerPathEnvironmentVariable = "TRACKDUB_AFX_WORKER_PATH";
    public const string InProcessEnvironmentVariable = "TRACKDUB_AFX_IN_PROCESS";
    public const string TimeoutSecondsEnvironmentVariable = "TRACKDUB_AFX_WORKER_TIMEOUT_SECONDS";
    private const string WorkerExecutableName = "Trackdub.AfxWorker.exe";
    private const string WorkerSubdirectory = "afx-worker";
    private const int MinTimeoutSeconds = 5;
    private const int MaxTimeoutSeconds = 600;
    internal static readonly TimeSpan DefaultProbeTimeout = TimeSpan.FromMinutes(2);

    internal static TimeSpan ResolveProbeTimeout()
    {
        string? raw = Environment.GetEnvironmentVariable(TimeoutSecondsEnvironmentVariable);
        return int.TryParse(
            raw,
            System.Globalization.NumberStyles.Integer,
            System.Globalization.CultureInfo.InvariantCulture,
            out int seconds)
            ? TimeSpan.FromSeconds(Math.Clamp(seconds, MinTimeoutSeconds, MaxTimeoutSeconds))
            : DefaultProbeTimeout;
    }

    public static bool ShouldUseOutOfProcessWorker() =>
        OperatingSystem.IsWindows()
        && !string.Equals(
            Environment.GetEnvironmentVariable(InProcessEnvironmentVariable),
            "1",
            StringComparison.Ordinal)
        && ResolveWorkerExecutablePath() is not null;

    public static string? ResolveWorkerExecutablePath()
    {
        string? overridePath = Environment.GetEnvironmentVariable(WorkerPathEnvironmentVariable);
        if (!string.IsNullOrWhiteSpace(overridePath))
        {
            string fullOverride = Path.GetFullPath(overridePath.Trim());
            if (File.Exists(fullOverride))
            {
                return fullOverride;
            }
        }

        string inSubdir = Path.Join(AppContext.BaseDirectory, WorkerSubdirectory, WorkerExecutableName);
        if (File.Exists(inSubdir))
        {
            return inSubdir;
        }

        string adjacent = Path.Join(AppContext.BaseDirectory, WorkerExecutableName);
        return File.Exists(adjacent) ? adjacent : null;
    }

    public static NvidiaAfxWorkerResponse ExecuteSync(
        NvidiaAfxWorkerRequest request,
        TimeSpan? timeout = null)
    {
        TimeSpan effectiveTimeout = timeout ?? ResolveProbeTimeout();
        using var cts = new CancellationTokenSource(effectiveTimeout);
        try
        {
            return ExecuteAsync(request, cts.Token).GetAwaiter().GetResult();
        }
        catch (OperationCanceledException) when (cts.IsCancellationRequested)
        {
            return new NvidiaAfxWorkerResponse(
                Succeeded: false,
                FailureReason: $"NVIDIA AFX worker timed out after {effectiveTimeout.TotalSeconds:0.#}s.");
        }
    }

    public static async Task<NvidiaAfxWorkerResponse> ExecuteAsync(
        NvidiaAfxWorkerRequest request,
        CancellationToken cancellationToken)
    {
        ArgumentNullException.ThrowIfNull(request);

        string workerPath = ResolveWorkerExecutablePath()
            ?? throw new FileNotFoundException(
                $"NVIDIA AFX worker executable '{WorkerExecutableName}' was not found under '{AppContext.BaseDirectory}'.");

        NvidiaAfxWorkerRequest normalizedRequest = NormalizeRequestPaths(request);

        var startInfo = new ProcessStartInfo
        {
            FileName = workerPath,
            WorkingDirectory = Path.GetDirectoryName(workerPath) ?? AppContext.BaseDirectory,
            UseShellExecute = false,
            CreateNoWindow = true,
            RedirectStandardInput = true,
            RedirectStandardOutput = true,
            RedirectStandardError = true,
            StandardInputEncoding = new UTF8Encoding(encoderShouldEmitUTF8Identifier: false),
            StandardOutputEncoding = new UTF8Encoding(encoderShouldEmitUTF8Identifier: false),
            StandardErrorEncoding = new UTF8Encoding(encoderShouldEmitUTF8Identifier: false),
        };

        using var process = new Process { StartInfo = startInfo };
        if (!process.Start())
        {
            throw new InvalidOperationException($"Failed to start NVIDIA AFX worker '{workerPath}'.");
        }

        using CancellationTokenRegistration cancelRegistration = cancellationToken.Register(() => TryKillProcess(process));

        // Drain redirected pipes without the caller's token so cancellation racing just after
        // WaitForExitAsync cannot fault the post-exit read; TryKillProcess closes the pipes on cancel.
        Task<string> stdoutTask = process.StandardOutput.ReadToEndAsync(CancellationToken.None);
        Task<string> stderrTask = process.StandardError.ReadToEndAsync(CancellationToken.None);

        string payload = JsonSerializer.Serialize(normalizedRequest, NvidiaAfxWorkerProtocol.JsonOptions);
        await process.StandardInput.WriteAsync(payload.AsMemory(), cancellationToken).ConfigureAwait(false);
        await process.StandardInput.FlushAsync(cancellationToken).ConfigureAwait(false);
        process.StandardInput.Close();

        try
        {
            await process.WaitForExitAsync(cancellationToken).ConfigureAwait(false);
        }
        catch (OperationCanceledException)
        {
            TryKillProcess(process);
            throw;
        }

        string stdout = await stdoutTask.ConfigureAwait(false);
        string stderr = await stderrTask.ConfigureAwait(false);

        NvidiaAfxWorkerResponse? parsed = NvidiaAfxWorkerProtocol.TryParseResponse(stdout);
        if (parsed is not null)
        {
            return parsed;
        }

        if (!string.IsNullOrWhiteSpace(stdout))
        {
            string stdoutTail = TrimDiagnosticTail(stdout);
            string stderrTail = TrimDiagnosticTail(stderr);
            return new NvidiaAfxWorkerResponse(
                Succeeded: false,
                FailureReason: $"NVIDIA AFX worker returned malformed JSON (exit {process.ExitCode}): " +
                    $"missing '{NvidiaAfxWorkerProtocol.ResponseMarker}' marker | stdout: {stdoutTail}" +
                    (string.IsNullOrEmpty(stderrTail) ? string.Empty : $" | stderr: {stderrTail}"));
        }

        string errorTail = TrimDiagnosticTail(stderr);
        return new NvidiaAfxWorkerResponse(
            Succeeded: false,
            FailureReason: $"NVIDIA AFX worker exited with code {process.ExitCode} without a response" +
                (string.IsNullOrEmpty(errorTail) ? "." : $": {errorTail}"));
    }

    internal static NvidiaAfxWorkerRequest NormalizeRequestPaths(NvidiaAfxWorkerRequest request) =>
        request with
        {
            RuntimeRoot = NormalizePath(request.RuntimeRoot) ?? request.RuntimeRoot,
            SourceAudioPath = NormalizePath(request.SourceAudioPath),
            DestinationPath = NormalizePath(request.DestinationPath),
            FarEndReferenceAudioPath = NormalizePath(request.FarEndReferenceAudioPath),
        };

    private static string? NormalizePath(string? path) =>
        string.IsNullOrWhiteSpace(path) ? path : Path.GetFullPath(path);

    private static string TrimDiagnosticTail(string stderr)
    {
        if (string.IsNullOrWhiteSpace(stderr))
        {
            return string.Empty;
        }

        string trimmed = stderr.Trim();
        return trimmed.Length <= 400 ? trimmed : trimmed[^400..];
    }

    private static void TryKillProcess(Process process)
    {
        try
        {
            if (!process.HasExited)
            {
                process.Kill(entireProcessTree: true);
            }
        }
        catch (Exception ex) when (ex is InvalidOperationException or System.ComponentModel.Win32Exception or NotSupportedException)
        {
            // Process already exited or cannot be terminated.
        }
    }
}
