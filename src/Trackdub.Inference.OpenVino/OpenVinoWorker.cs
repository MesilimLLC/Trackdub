using System.ComponentModel;
using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Text.Json;

namespace Trackdub.Inference.OpenVino;

public sealed record OpenVinoDevice(string Id, string Name);
public sealed record OpenVinoProbe(string RuntimeVersion, OpenVinoDevice[] Devices);
public sealed record OpenVinoSegment(double StartSeconds, double EndSeconds, string Text);
public sealed record OpenVinoTranscript(
    string RuntimeVersion,
    string RequestedDevice,
    string DeviceName,
    string ExecutionVerificationLevel,
    string Language,
    double InitMs,
    double InferenceMs,
    string Text,
    OpenVinoSegment[] Segments);

public interface IOpenVinoWorker
{
    Task<OpenVinoProbe> ProbeAsync(CancellationToken cancellationToken);

    Task<OpenVinoTranscript> TranscribeWhisperAsync(
        string modelDirectory, string wavePath, string device, string language, CancellationToken cancellationToken);
}

public sealed class OpenVinoWorker(string? workerPath = null) : IOpenVinoWorker
{
    private static readonly JsonSerializerOptions JsonOptions = new(JsonSerializerDefaults.Web);

    public Task<OpenVinoProbe> ProbeAsync(CancellationToken cancellationToken) =>
        RunAsync<OpenVinoProbe>(["probe"], TimeSpan.FromSeconds(15), cancellationToken);

    public Task<OpenVinoTranscript> TranscribeWhisperAsync(
        string modelDirectory, string wavePath, string device, string language, CancellationToken cancellationToken) =>
        RunAsync<OpenVinoTranscript>(
            ["transcribe", modelDirectory, Path.GetFullPath(wavePath), device, language],
            TimeSpan.FromMinutes(5), cancellationToken);

    private async Task<T> RunAsync<T>(string[] args, TimeSpan timeout, CancellationToken cancellationToken)
    {
        cancellationToken.ThrowIfCancellationRequested();
        string name = OperatingSystem.IsWindows() ? "trackdub-openvino-worker.exe" : "trackdub-openvino-worker";
        string path = Path.GetFullPath(workerPath ?? Environment.GetEnvironmentVariable("TRACKDUB_OPENVINO_WORKER_PATH") ??
            Path.Join(AppContext.BaseDirectory, "runtimes", RuntimeInformation.RuntimeIdentifier, "native", "openvino", name));
        if (!File.Exists(path))
        {
            throw new InvalidOperationException("The optional native OpenVINO worker is missing.");
        }

        var start = new ProcessStartInfo(path)
        {
            UseShellExecute = false,
            CreateNoWindow = true,
            RedirectStandardError = true,
            RedirectStandardOutput = true,
        };
        foreach (string arg in args)
        {
            start.ArgumentList.Add(arg);
        }

        using var process = new Process { StartInfo = start };
        using var deadline = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken);
        deadline.CancelAfter(timeout);
        try
        {
            if (!process.Start())
            {
                throw new InvalidOperationException("The native OpenVINO worker could not start.");
            }

            Task<string> output = process.StandardOutput.ReadToEndAsync(deadline.Token);
            Task<string> errors = process.StandardError.ReadToEndAsync(deadline.Token);
            await Task.WhenAll(output, errors, process.WaitForExitAsync(deadline.Token)).ConfigureAwait(false);
            if (process.ExitCode != 0)
            {
                string detail = (await errors.ConfigureAwait(false)).Trim();
                throw new InvalidOperationException($"Native OpenVINO worker exited with code {process.ExitCode}: {detail[..Math.Min(detail.Length, 2048)]}");
            }

            return JsonSerializer.Deserialize<T>(await output.ConfigureAwait(false), JsonOptions)
                ?? throw new InvalidOperationException("Native OpenVINO worker returned an empty response.");
        }
        catch (OperationCanceledException)
        {
            try
            {
                process.Kill(entireProcessTree: true);
                using var cleanupDeadline = new CancellationTokenSource(TimeSpan.FromSeconds(2));
                await process.WaitForExitAsync(cleanupDeadline.Token).ConfigureAwait(false);
            }
            catch (InvalidOperationException)
            {
                // The process may have already exited.
            }
            catch (OperationCanceledException)
            {
                // Cleanup is bounded even if the OS delays reaping the process.
            }
            catch (Win32Exception)
            {
                // The process may have exited between cancellation and termination.
            }

            cancellationToken.ThrowIfCancellationRequested();
            throw new TimeoutException($"Native OpenVINO worker command '{args[0]}' exceeded {timeout.TotalSeconds:F0} seconds.");
        }
        catch (Win32Exception ex)
        {
            throw new InvalidOperationException($"The native OpenVINO worker could not start: {ex.Message}", ex);
        }
        catch (JsonException ex)
        {
            throw new InvalidOperationException("The native OpenVINO worker returned invalid JSON.", ex);
        }
    }
}
