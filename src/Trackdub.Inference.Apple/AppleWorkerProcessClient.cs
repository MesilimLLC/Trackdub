using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Text.Json;
using Trackdub.Domain;

namespace Trackdub.Inference.Apple;

public interface IAppleWorkerClient
{
    bool IsWorkerAvailable { get; }

    Task<AppleWorkerResponse> ProbeAsync(
        string? locale = null,
        string? requestedAcceleration = null,
        CancellationToken cancellationToken = default);

    Task<AppleWorkerResponse> AcquireAsync(
        string locale,
        int? timeoutSeconds = null,
        double? maxCacheGb = null,
        CancellationToken cancellationToken = default);

    Task<AppleWorkerResponse> TranscribeAsync(
        string audioPath,
        string locale,
        string? requestedAcceleration = null,
        bool includeVolatileResults = true,
        bool failOnEmptyFinal = true,
        int? timeoutSeconds = null,
        CancellationToken cancellationToken = default);

    Task<AppleWorkerResponse> ProbeEngineAsync(
        string engineFamily,
        string? locale = null,
        string? modelDirectory = null,
        string? requestedAcceleration = null,
        CancellationToken cancellationToken = default) =>
        ProbeAsync(locale, requestedAcceleration, cancellationToken);

    Task<AppleWorkerResponse> ProbeEngineVariantAsync(
        string engineFamily,
        string? modelVariant = null,
        string? locale = null,
        string? modelDirectory = null,
        string? requestedAcceleration = null,
        bool allowUnquantizedTurbo = false,
        CancellationToken cancellationToken = default) =>
        ProbeEngineAsync(engineFamily, locale, modelDirectory, requestedAcceleration, cancellationToken);

    Task<AppleWorkerResponse> AcquireEngineAsync(
        string engineFamily,
        string locale,
        string? modelDirectory = null,
        int? timeoutSeconds = null,
        double? maxCacheGb = null,
        CancellationToken cancellationToken = default) =>
        AcquireAsync(locale, timeoutSeconds, maxCacheGb, cancellationToken);

    Task<AppleWorkerResponse> AcquireEngineVariantAsync(
        string engineFamily,
        string locale,
        string? modelVariant = null,
        string? modelDirectory = null,
        string? requestedAcceleration = null,
        bool allowUnquantizedTurbo = false,
        int? timeoutSeconds = null,
        double? maxCacheGb = null,
        CancellationToken cancellationToken = default) =>
        AcquireEngineAsync(engineFamily, locale, modelDirectory, timeoutSeconds, maxCacheGb, cancellationToken);

    Task<AppleWorkerResponse> TranscribeEngineAsync(
        string engineFamily,
        string audioPath,
        string? locale = null,
        string? sourceLanguage = null,
        string? modelVariant = null,
        string? modelDirectory = null,
        string? requestedAcceleration = null,
        bool allowUnquantizedTurbo = false,
        bool failOnEmptyFinal = true,
        int? timeoutSeconds = null,
        CancellationToken cancellationToken = default) =>
        throw new NotSupportedException($"Worker client does not implement transcription for engine '{engineFamily}'.");

    Task<AppleWorkerResponse> DiarizeAsync(
        string audioPath,
        string? modelDirectory = null,
        string? requestedAcceleration = null,
        int? timeoutSeconds = null,
        CancellationToken cancellationToken = default) =>
        throw new NotSupportedException("Worker client does not implement FluidAudio diarization.");

    Task<AppleWorkerResponse> TranslateAsync(
        string engineFamily,
        string sourceLanguage,
        string targetLanguage,
        IReadOnlyList<AppleTranslationSegmentInputPayload> segments,
        string? modelDirectory = null,
        string? requestedAcceleration = null,
        int? timeoutSeconds = null,
        CancellationToken cancellationToken = default) =>
        throw new NotSupportedException($"Worker client does not implement translation for engine '{engineFamily}'.");

    Task<AppleWorkerResponse> SynthesizeAsync(
        string engineFamily,
        string text,
        string outputAudioPath,
        string? targetLanguage = null,
        string? voiceId = null,
        float speed = 1.0f,
        string? referenceAudioPath = null,
        string? referenceText = null,
        string? modelDirectory = null,
        string? requestedAcceleration = null,
        int? timeoutSeconds = null,
        CancellationToken cancellationToken = default) =>
        throw new NotSupportedException($"Worker client does not implement synthesis for engine '{engineFamily}'.");
}

public interface IAppleWorkerSession : IAppleWorkerClient, IAsyncDisposable
{
}

internal delegate Task<AppleWorkerResponse> AppleWorkerCommandSender(
    AppleWorkerRequest request,
    TimeSpan timeout,
    CancellationToken cancellationToken);

internal static class AppleWorkerCommandFactory
{
    internal static Task<AppleWorkerResponse> AcquireAsync(
        IAppleWorkerClient client,
        string locale,
        int? timeoutSeconds,
        double? maxCacheGb,
        CancellationToken cancellationToken) =>
        client.AcquireEngineVariantAsync(
            engineFamily: AppleWorkerConstants.SpeechAnalyzerEngineFamily,
            locale: locale,
            modelVariant: null,
            modelDirectory: null,
            requestedAcceleration: null,
            allowUnquantizedTurbo: false,
            timeoutSeconds: timeoutSeconds,
            maxCacheGb: maxCacheGb,
            cancellationToken: cancellationToken);

    internal static Task<AppleWorkerResponse> AcquireEngineAsync(
        IAppleWorkerClient client,
        string engineFamily,
        string locale,
        string? modelDirectory,
        int? timeoutSeconds,
        double? maxCacheGb,
        CancellationToken cancellationToken) =>
        client.AcquireEngineVariantAsync(
            engineFamily: engineFamily,
            locale: locale,
            modelVariant: null,
            modelDirectory: modelDirectory,
            requestedAcceleration: null,
            allowUnquantizedTurbo: false,
            timeoutSeconds: timeoutSeconds,
            maxCacheGb: maxCacheGb,
            cancellationToken: cancellationToken);

    internal static Task<AppleWorkerResponse> ProbeEngineVariantAsync(
        AppleWorkerCommandSender send,
        string engineFamily,
        string? modelVariant,
        string? locale,
        string? modelDirectory,
        string? requestedAcceleration,
        bool allowUnquantizedTurbo,
        CancellationToken cancellationToken) =>
        send(
            new AppleWorkerRequest(
                Id: Guid.NewGuid().ToString("N"),
                Command: "probe",
                EngineFamily: engineFamily,
                Locale: locale,
                ModelDirectory: modelDirectory,
                RequestedAcceleration: requestedAcceleration ?? "automatic",
                ModelVariant: modelVariant,
                AllowUnquantizedTurbo: allowUnquantizedTurbo ? true : null),
            TimeSpan.FromSeconds(AppleWorkerConstants.DefaultProbeTimeoutSeconds),
            cancellationToken);

    internal static Task<AppleWorkerResponse> AcquireEngineVariantAsync(
        AppleWorkerCommandSender send,
        string engineFamily,
        string locale,
        string? modelVariant,
        string? modelDirectory,
        string? requestedAcceleration,
        bool allowUnquantizedTurbo,
        int? timeoutSeconds,
        double? maxCacheGb,
        CancellationToken cancellationToken)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(engineFamily);

        int boundedTimeout = Math.Clamp(
            timeoutSeconds ?? AppleWorkerConstants.DefaultAcquireTimeoutSeconds,
            10,
            1800);
        double boundedCacheGb = Math.Clamp(
            maxCacheGb ?? AppleWorkerConstants.DefaultMaxCacheGb,
            0.5,
            32.0);

        return send(
            new AppleWorkerRequest(
                Id: Guid.NewGuid().ToString("N"),
                Command: "acquire",
                EngineFamily: engineFamily,
                Locale: locale,
                ModelDirectory: modelDirectory,
                TimeoutSeconds: boundedTimeout,
                MaxCacheGb: boundedCacheGb,
                RequestedAcceleration: requestedAcceleration,
                ModelVariant: modelVariant,
                AllowUnquantizedTurbo: allowUnquantizedTurbo ? true : null),
            TimeSpan.FromSeconds(boundedTimeout),
            cancellationToken);
    }
}

public static class AppleWorkerLocator
{
    public const string EnvironmentVariableName = "TRACKDUB_APPLE_WORKER_PATH";
    public const string BinaryName = "trackdub-apple-worker";

    public static string? ResolveWorkerExecutablePath(string? baseDirectory = null)
    {
        string? overridePath = Environment.GetEnvironmentVariable(EnvironmentVariableName);
        if (!string.IsNullOrWhiteSpace(overridePath) && File.Exists(overridePath))
        {
            return Path.GetFullPath(overridePath);
        }

        string root = string.IsNullOrWhiteSpace(baseDirectory) ? AppContext.BaseDirectory : baseDirectory;
        string[] candidates =
        [
            Path.Join(root, "runtimes", "osx-arm64", "native", BinaryName),
            Path.Join(root, "runtimes", "osx-x64", "native", BinaryName),
            Path.Join(root, "native", BinaryName),
            Path.Join(root, BinaryName),
        ];

        foreach (string candidate in candidates)
        {
            if (File.Exists(candidate))
            {
                return Path.GetFullPath(candidate);
            }
        }

        return null;
    }
}

public sealed class AppleWorkerProcessClient : IAppleWorkerClient
{
    private static readonly JsonSerializerOptions SerializerOptions = new(JsonSerializerDefaults.Web);
    private readonly Func<string?> workerPathResolver;

    public AppleWorkerProcessClient(Func<string?>? workerPathResolver = null)
    {
        this.workerPathResolver = workerPathResolver ?? (() => AppleWorkerLocator.ResolveWorkerExecutablePath());
    }

    public bool IsWorkerAvailable =>
        OperatingSystem.IsMacOS() && !string.IsNullOrWhiteSpace(workerPathResolver());

    public IAppleWorkerSession CreateSession() => new AppleWorkerProcessSession(workerPathResolver);

    public Task<AppleWorkerResponse> ProbeAsync(
        string? locale = null,
        string? requestedAcceleration = null,
        CancellationToken cancellationToken = default) =>
        ProbeEngineVariantAsync(
            AppleWorkerConstants.SpeechAnalyzerEngineFamily,
            modelVariant: null,
            locale: locale,
            modelDirectory: null,
            requestedAcceleration: requestedAcceleration,
            allowUnquantizedTurbo: false,
            cancellationToken: cancellationToken);

    public Task<AppleWorkerResponse> ProbeEngineAsync(
        string engineFamily,
        string? locale = null,
        string? modelDirectory = null,
        string? requestedAcceleration = null,
        CancellationToken cancellationToken = default) =>
        ProbeEngineVariantAsync(
            engineFamily,
            modelVariant: null,
            locale: locale,
            modelDirectory: modelDirectory,
            requestedAcceleration: requestedAcceleration,
            allowUnquantizedTurbo: false,
            cancellationToken: cancellationToken);

    public Task<AppleWorkerResponse> ProbeEngineVariantAsync(
        string engineFamily,
        string? modelVariant = null,
        string? locale = null,
        string? modelDirectory = null,
        string? requestedAcceleration = null,
        bool allowUnquantizedTurbo = false,
        CancellationToken cancellationToken = default) =>
        AppleWorkerCommandFactory.ProbeEngineVariantAsync(
            InvokeAsync,
            engineFamily,
            modelVariant,
            locale,
            modelDirectory,
            requestedAcceleration,
            allowUnquantizedTurbo,
            cancellationToken);

    public Task<AppleWorkerResponse> AcquireAsync(
        string locale,
        int? timeoutSeconds = null,
        double? maxCacheGb = null,
        CancellationToken cancellationToken = default) =>
        AppleWorkerCommandFactory.AcquireAsync(this, locale, timeoutSeconds, maxCacheGb, cancellationToken);

    public Task<AppleWorkerResponse> AcquireEngineAsync(
        string engineFamily,
        string locale,
        string? modelDirectory = null,
        int? timeoutSeconds = null,
        double? maxCacheGb = null,
        CancellationToken cancellationToken = default) =>
        AppleWorkerCommandFactory.AcquireEngineAsync(
            this,
            engineFamily,
            locale,
            modelDirectory,
            timeoutSeconds,
            maxCacheGb,
            cancellationToken);

    public Task<AppleWorkerResponse> AcquireEngineVariantAsync(
        string engineFamily,
        string locale,
        string? modelVariant = null,
        string? modelDirectory = null,
        string? requestedAcceleration = null,
        bool allowUnquantizedTurbo = false,
        int? timeoutSeconds = null,
        double? maxCacheGb = null,
        CancellationToken cancellationToken = default)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(locale);

        return AppleWorkerCommandFactory.AcquireEngineVariantAsync(
            InvokeAsync,
            engineFamily,
            locale,
            modelVariant,
            modelDirectory,
            requestedAcceleration,
            allowUnquantizedTurbo,
            timeoutSeconds,
            maxCacheGb,
            cancellationToken);
    }

    public Task<AppleWorkerResponse> DiarizeAsync(
        string audioPath,
        string? modelDirectory = null,
        string? requestedAcceleration = null,
        int? timeoutSeconds = null,
        CancellationToken cancellationToken = default)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(audioPath);
        int boundedTimeout = Math.Clamp(
            timeoutSeconds ?? AppleWorkerConstants.DefaultDiarizeTimeoutSeconds,
            5,
            1800);
        return InvokeAsync(
            new AppleWorkerRequest(
                Id: Guid.NewGuid().ToString("N"),
                Command: "diarize",
                EngineFamily: AppleWorkerConstants.FluidAudioEngineFamily,
                AudioPath: audioPath,
                ModelDirectory: modelDirectory,
                TimeoutSeconds: boundedTimeout,
                RequestedAcceleration: requestedAcceleration ?? "automatic"),
            TimeSpan.FromSeconds(boundedTimeout),
            cancellationToken);
    }

    public Task<AppleWorkerResponse> TranscribeAsync(
        string audioPath,
        string locale,
        string? requestedAcceleration = null,
        bool includeVolatileResults = true,
        bool failOnEmptyFinal = true,
        int? timeoutSeconds = null,
        CancellationToken cancellationToken = default)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(audioPath);
        ArgumentException.ThrowIfNullOrWhiteSpace(locale);
        int boundedTimeout = Math.Clamp(
            timeoutSeconds ?? AppleWorkerConstants.DefaultTranscribeTimeoutSeconds,
            5,
            1800);
        return InvokeAsync(
            new AppleWorkerRequest(
                Id: Guid.NewGuid().ToString("N"),
                Command: "transcribe",
                EngineFamily: AppleWorkerConstants.SpeechAnalyzerEngineFamily,
                Locale: locale,
                AudioPath: audioPath,
                TimeoutSeconds: boundedTimeout,
                RequestedAcceleration: requestedAcceleration ?? "automatic",
                IncludeVolatileResults: includeVolatileResults,
                FailOnEmptyFinal: failOnEmptyFinal),
            TimeSpan.FromSeconds(boundedTimeout),
            cancellationToken);
    }

    public Task<AppleWorkerResponse> TranscribeEngineAsync(
        string engineFamily,
        string audioPath,
        string? locale = null,
        string? sourceLanguage = null,
        string? modelVariant = null,
        string? modelDirectory = null,
        string? requestedAcceleration = null,
        bool allowUnquantizedTurbo = false,
        bool failOnEmptyFinal = true,
        int? timeoutSeconds = null,
        CancellationToken cancellationToken = default)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(engineFamily);
        ArgumentException.ThrowIfNullOrWhiteSpace(audioPath);
        bool requiresLocale = string.Equals(
            engineFamily,
            AppleWorkerConstants.SpeechAnalyzerEngineFamily,
            StringComparison.OrdinalIgnoreCase);
        if (requiresLocale && string.IsNullOrWhiteSpace(locale))
        {
            throw new ArgumentException("locale is required for Speech Analyzer transcription.", nameof(locale));
        }

        int boundedTimeout = Math.Clamp(
            timeoutSeconds ?? AppleWorkerConstants.DefaultTranscribeTimeoutSeconds,
            5,
            1800);
        return InvokeAsync(
            new AppleWorkerRequest(
                Id: Guid.NewGuid().ToString("N"),
                Command: "transcribe",
                EngineFamily: engineFamily,
                Locale: locale,
                AudioPath: audioPath,
                ModelDirectory: modelDirectory,
                TimeoutSeconds: boundedTimeout,
                RequestedAcceleration: requestedAcceleration ?? "automatic",
                IncludeVolatileResults: false,
                FailOnEmptyFinal: failOnEmptyFinal,
                ModelVariant: modelVariant,
                SourceLanguage: sourceLanguage,
                AllowUnquantizedTurbo: allowUnquantizedTurbo ? true : null),
            TimeSpan.FromSeconds(boundedTimeout),
            cancellationToken);
    }

    public Task<AppleWorkerResponse> TranslateAsync(
        string engineFamily,
        string sourceLanguage,
        string targetLanguage,
        IReadOnlyList<AppleTranslationSegmentInputPayload> segments,
        string? modelDirectory = null,
        string? requestedAcceleration = null,
        int? timeoutSeconds = null,
        CancellationToken cancellationToken = default)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(engineFamily);
        ArgumentException.ThrowIfNullOrWhiteSpace(sourceLanguage);
        ArgumentException.ThrowIfNullOrWhiteSpace(targetLanguage);
        ArgumentNullException.ThrowIfNull(segments);
        int boundedTimeout = Math.Clamp(
            timeoutSeconds ?? AppleWorkerConstants.DefaultTranslateTimeoutSeconds,
            5,
            1800);
        return InvokeAsync(
            new AppleWorkerRequest(
                Id: Guid.NewGuid().ToString("N"),
                Command: "translate",
                EngineFamily: engineFamily,
                ModelDirectory: modelDirectory,
                TimeoutSeconds: boundedTimeout,
                RequestedAcceleration: requestedAcceleration ?? "gpu",
                SourceLanguage: sourceLanguage,
                TargetLanguage: targetLanguage,
                Segments: segments),
            TimeSpan.FromSeconds(boundedTimeout),
            cancellationToken);
    }

    public Task<AppleWorkerResponse> SynthesizeAsync(
        string engineFamily,
        string text,
        string outputAudioPath,
        string? targetLanguage = null,
        string? voiceId = null,
        float speed = 1.0f,
        string? referenceAudioPath = null,
        string? referenceText = null,
        string? modelDirectory = null,
        string? requestedAcceleration = null,
        int? timeoutSeconds = null,
        CancellationToken cancellationToken = default)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(engineFamily);
        ArgumentException.ThrowIfNullOrWhiteSpace(text);
        ArgumentException.ThrowIfNullOrWhiteSpace(outputAudioPath);
        int boundedTimeout = Math.Clamp(
            timeoutSeconds ?? AppleWorkerConstants.DefaultSynthesizeTimeoutSeconds,
            5,
            1800);
        return InvokeAsync(
            new AppleWorkerRequest(
                Id: Guid.NewGuid().ToString("N"),
                Command: "synthesize",
                EngineFamily: engineFamily,
                Locale: targetLanguage,
                ModelDirectory: modelDirectory,
                TimeoutSeconds: boundedTimeout,
                RequestedAcceleration: requestedAcceleration ?? "automatic",
                TargetLanguage: targetLanguage,
                Text: text,
                VoiceId: voiceId,
                Speed: speed,
                OutputAudioPath: outputAudioPath,
                ReferenceAudioPath: referenceAudioPath,
                ReferenceText: referenceText),
            TimeSpan.FromSeconds(boundedTimeout),
            cancellationToken);
    }

    private async Task<AppleWorkerResponse> InvokeAsync(
        AppleWorkerRequest request,
        TimeSpan timeout,
        CancellationToken cancellationToken)
    {
        cancellationToken.ThrowIfCancellationRequested();

        if (!OperatingSystem.IsMacOS())
        {
            return CreateSyntheticError(
                request.Id,
                "unsupported_platform",
                $"Apple native worker is supported on macOS only (current OS: {RuntimeInformation.OSDescription}).");
        }

        string? workerPath = workerPathResolver();
        if (string.IsNullOrWhiteSpace(workerPath) || !File.Exists(workerPath))
        {
            return CreateSyntheticError(
                request.Id,
                "worker_not_found",
                $"Apple native worker binary '{AppleWorkerLocator.BinaryName}' was not found.");
        }

        string requestJson = JsonSerializer.Serialize(request, SerializerOptions);
        var psi = new ProcessStartInfo
        {
            FileName = workerPath,
            UseShellExecute = false,
            RedirectStandardInput = true,
            RedirectStandardOutput = true,
            RedirectStandardError = true,
            CreateNoWindow = true,
        };

        using var process = new Process { StartInfo = psi };
        try
        {
            if (!process.Start())
            {
                return CreateSyntheticError(
                    request.Id,
                    "worker_start_failed",
                    "Failed to start Apple native worker process.",
                    requestedAcceleration: request.RequestedAcceleration);
            }
        }
        catch (System.ComponentModel.Win32Exception ex)
        {
            return CreateSyntheticError(
                request.Id,
                "worker_start_failed",
                $"Failed to start Apple native worker: {ex.Message}",
                requestedAcceleration: request.RequestedAcceleration);
        }
        catch (ObjectDisposedException ex)
        {
            return CreateSyntheticError(
                request.Id,
                "worker_start_failed",
                $"Failed to start Apple native worker: {ex.Message}",
                requestedAcceleration: request.RequestedAcceleration);
        }
        catch (InvalidOperationException ex)
        {
            return CreateSyntheticError(
                request.Id,
                "worker_start_failed",
                $"Failed to start Apple native worker: {ex.Message}",
                requestedAcceleration: request.RequestedAcceleration);
        }

        using var timeoutCts = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken);
        timeoutCts.CancelAfter(timeout);

        Task<string> stderrTask = process.StandardError.ReadToEndAsync(CancellationToken.None);
        try
        {
            try
            {
                await process.StandardInput.WriteLineAsync(requestJson.AsMemory(), timeoutCts.Token).ConfigureAwait(false);
                await process.StandardInput.FlushAsync(timeoutCts.Token).ConfigureAwait(false);
                process.StandardInput.Close();
            }
            catch (IOException ex)
            {
                using var exitCts = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken);
                exitCts.CancelAfter(TimeSpan.FromSeconds(2));
                try
                {
                    await process.WaitForExitAsync(exitCts.Token).ConfigureAwait(false);
                }
                catch (OperationCanceledException) when (!cancellationToken.IsCancellationRequested)
                {
                    TryKill(process);
                }

                string exitDescription = process.HasExited ? $"exit code {process.ExitCode}" : "process killed after closing stdin";
                string brokenPipeStderr = await SafeReadStderrAsync(stderrTask).ConfigureAwait(false);
                return CreateSyntheticError(
                    request.Id,
                    "worker_broken_pipe",
                    $"Apple native worker closed stdin prematurely ({exitDescription}): {ex.Message}",
                    detail: string.IsNullOrWhiteSpace(brokenPipeStderr) ? null : brokenPipeStderr.Trim(),
                    requestedAcceleration: request.RequestedAcceleration);
            }

            Task<string?> stdoutTask = process.StandardOutput.ReadLineAsync(timeoutCts.Token).AsTask();
            Task<string> drainStdoutTask = stdoutTask.ContinueWith(
                _ => process.StandardOutput.ReadToEndAsync(CancellationToken.None),
                CancellationToken.None,
                TaskContinuationOptions.ExecuteSynchronously,
                TaskScheduler.Default).Unwrap();

            string? line = await stdoutTask.ConfigureAwait(false);
            await drainStdoutTask.WaitAsync(timeoutCts.Token).ConfigureAwait(false);
            await process.WaitForExitAsync(timeoutCts.Token).ConfigureAwait(false);
            string stderr = await SafeReadStderrAsync(stderrTask).ConfigureAwait(false);

            if (string.IsNullOrWhiteSpace(line))
            {
                return CreateSyntheticError(
                    request.Id,
                    "worker_empty_output",
                    $"Apple native worker exited with code {process.ExitCode} and produced no JSON output.",
                    detail: string.IsNullOrWhiteSpace(stderr) ? null : stderr.Trim(),
                    requestedAcceleration: request.RequestedAcceleration);
            }

            AppleWorkerResponse? parsed = JsonSerializer.Deserialize<AppleWorkerResponse>(line, SerializerOptions);
            if (parsed is null)
            {
                return CreateSyntheticError(
                    request.Id,
                    "worker_invalid_json",
                    "Apple native worker returned null JSON payload.",
                    requestedAcceleration: request.RequestedAcceleration);
            }

            return parsed;
        }
        catch (OperationCanceledException) when (cancellationToken.IsCancellationRequested)
        {
            TryKill(process);
            throw;
        }
        catch (OperationCanceledException)
        {
            TryKill(process);
            string timeoutStderr = await SafeReadStderrAsync(stderrTask).ConfigureAwait(false);
            return CreateSyntheticError(
                request.Id,
                "worker_timeout",
                $"Apple native worker command '{request.Command}' timed out after {timeout.TotalSeconds:F0}s.",
                retryable: true,
                detail: string.IsNullOrWhiteSpace(timeoutStderr) ? null : timeoutStderr.Trim(),
                requestedAcceleration: request.RequestedAcceleration);
        }
        catch (JsonException ex)
        {
            TryKill(process);
            return CreateSyntheticError(
                request.Id,
                "worker_invalid_json",
                $"Apple native worker returned invalid JSON: {ex.Message}",
                requestedAcceleration: request.RequestedAcceleration);
        }
    }

    private static async Task<string> SafeReadStderrAsync(Task<string> stderrTask)
    {
        try
        {
            return await stderrTask.WaitAsync(TimeSpan.FromSeconds(2)).ConfigureAwait(false);
        }
        catch (TimeoutException)
        {
            return string.Empty;
        }
        catch (OperationCanceledException)
        {
            return string.Empty;
        }
        catch (IOException)
        {
            return string.Empty;
        }
        catch (ObjectDisposedException)
        {
            return string.Empty;
        }
    }

    internal static void TryKill(Process process)
    {
        try
        {
            if (!process.HasExited)
            {
                process.Kill(entireProcessTree: true);
            }
        }
        catch (System.ComponentModel.Win32Exception)
        {
        }
        catch (ObjectDisposedException)
        {
        }
        catch (InvalidOperationException)
        {
        }
        catch (NotSupportedException)
        {
        }
    }

    private static AppleWorkerResponse CreateSyntheticError(
        string? id,
        string code,
        string message,
        bool retryable = false,
        string? detail = null,
        string? requestedAcceleration = null) =>
        new(
            Id: id,
            ProtocolVersion: AppleWorkerConstants.ProtocolVersion,
            WorkerVersion: AppleWorkerConstants.DefaultWorkerVersion,
            BackendId: RuntimeBackendIds.AppleNative,
            Ok: false,
            Error: new AppleWorkerError(code, message, retryable, detail),
            Memory: new AppleWorkerMemorySnapshot(
                ClientRssBytes: null,
                ClientPhysicalFootprintBytes: null,
                SystemUmaTotalBytes: null,
                SystemUmaAvailableBytes: null,
                SystemUmaWiredBytes: null,
                SystemUmaActiveBytes: null,
                MeasurementScope: "unavailable",
                SamplingIntervalMs: null,
                UnavailableTelemetry: [AppleWorkerConstants.XpcServiceName]),
            Acceleration: new AppleWorkerAccelerationEvidence(
                Requested: string.IsNullOrWhiteSpace(requestedAcceleration) ? "automatic" : requestedAcceleration,
                Planned: null,
                Verified: null,
                VerificationLevel: RuntimeExecutionVerificationLevels.Unverified,
                Detail: message));
}

internal sealed class AppleWorkerProcessSession : IAppleWorkerSession
{
    private static readonly JsonSerializerOptions SerializerOptions = new(JsonSerializerDefaults.Web);
    private readonly Func<string?> workerPathResolver;
    private readonly SemaphoreSlim requestLock = new(1, 1);
    private Process? process;
    private Task<string>? stderrTask;
    private bool disposed;

    public AppleWorkerProcessSession(Func<string?> workerPathResolver)
    {
        this.workerPathResolver = workerPathResolver;
    }

    public bool IsWorkerAvailable =>
        OperatingSystem.IsMacOS() && !string.IsNullOrWhiteSpace(workerPathResolver());

    public Task<AppleWorkerResponse> ProbeAsync(
        string? locale = null,
        string? requestedAcceleration = null,
        CancellationToken cancellationToken = default) =>
        ProbeEngineVariantAsync(
            AppleWorkerConstants.SpeechAnalyzerEngineFamily,
            modelVariant: null,
            locale: locale,
            modelDirectory: null,
            requestedAcceleration: requestedAcceleration,
            allowUnquantizedTurbo: false,
            cancellationToken: cancellationToken);

    public Task<AppleWorkerResponse> ProbeEngineAsync(
        string engineFamily,
        string? locale = null,
        string? modelDirectory = null,
        string? requestedAcceleration = null,
        CancellationToken cancellationToken = default) =>
        ProbeEngineVariantAsync(
            engineFamily,
            modelVariant: null,
            locale: locale,
            modelDirectory: modelDirectory,
            requestedAcceleration: requestedAcceleration,
            allowUnquantizedTurbo: false,
            cancellationToken: cancellationToken);

    public Task<AppleWorkerResponse> ProbeEngineVariantAsync(
        string engineFamily,
        string? modelVariant = null,
        string? locale = null,
        string? modelDirectory = null,
        string? requestedAcceleration = null,
        bool allowUnquantizedTurbo = false,
        CancellationToken cancellationToken = default) =>
        AppleWorkerCommandFactory.ProbeEngineVariantAsync(
            SendAsync,
            engineFamily,
            modelVariant,
            locale,
            modelDirectory,
            requestedAcceleration,
            allowUnquantizedTurbo,
            cancellationToken);

    public Task<AppleWorkerResponse> AcquireAsync(
        string locale,
        int? timeoutSeconds = null,
        double? maxCacheGb = null,
        CancellationToken cancellationToken = default) =>
        AppleWorkerCommandFactory.AcquireAsync(this, locale, timeoutSeconds, maxCacheGb, cancellationToken);

    public Task<AppleWorkerResponse> AcquireEngineAsync(
        string engineFamily,
        string locale,
        string? modelDirectory = null,
        int? timeoutSeconds = null,
        double? maxCacheGb = null,
        CancellationToken cancellationToken = default) =>
        AppleWorkerCommandFactory.AcquireEngineAsync(
            this,
            engineFamily,
            locale,
            modelDirectory,
            timeoutSeconds,
            maxCacheGb,
            cancellationToken);

    public Task<AppleWorkerResponse> AcquireEngineVariantAsync(
        string engineFamily,
        string locale,
        string? modelVariant = null,
        string? modelDirectory = null,
        string? requestedAcceleration = null,
        bool allowUnquantizedTurbo = false,
        int? timeoutSeconds = null,
        double? maxCacheGb = null,
        CancellationToken cancellationToken = default) =>
        AppleWorkerCommandFactory.AcquireEngineVariantAsync(
            SendAsync,
            engineFamily,
            locale,
            modelVariant,
            modelDirectory,
            requestedAcceleration,
            allowUnquantizedTurbo,
            timeoutSeconds,
            maxCacheGb,
            cancellationToken);

    public Task<AppleWorkerResponse> TranscribeAsync(
        string audioPath,
        string locale,
        string? requestedAcceleration = null,
        bool includeVolatileResults = true,
        bool failOnEmptyFinal = true,
        int? timeoutSeconds = null,
        CancellationToken cancellationToken = default)
    {
        int boundedTimeout = Math.Clamp(timeoutSeconds ?? AppleWorkerConstants.DefaultTranscribeTimeoutSeconds, 5, 1800);
        return SendAsync(
            new AppleWorkerRequest(
                Id: Guid.NewGuid().ToString("N"),
                Command: "transcribe",
                EngineFamily: AppleWorkerConstants.SpeechAnalyzerEngineFamily,
                Locale: locale,
                AudioPath: audioPath,
                TimeoutSeconds: boundedTimeout,
                RequestedAcceleration: requestedAcceleration ?? "automatic",
                IncludeVolatileResults: includeVolatileResults,
                FailOnEmptyFinal: failOnEmptyFinal),
            TimeSpan.FromSeconds(boundedTimeout),
            cancellationToken);
    }

    public Task<AppleWorkerResponse> TranscribeEngineAsync(
        string engineFamily,
        string audioPath,
        string? locale = null,
        string? sourceLanguage = null,
        string? modelVariant = null,
        string? modelDirectory = null,
        string? requestedAcceleration = null,
        bool allowUnquantizedTurbo = false,
        bool failOnEmptyFinal = true,
        int? timeoutSeconds = null,
        CancellationToken cancellationToken = default)
    {
        bool requiresLocale = string.Equals(
            engineFamily,
            AppleWorkerConstants.SpeechAnalyzerEngineFamily,
            StringComparison.OrdinalIgnoreCase);
        if (requiresLocale && string.IsNullOrWhiteSpace(locale))
        {
            throw new ArgumentException("locale is required for Speech Analyzer transcription.", nameof(locale));
        }

        int boundedTimeout = Math.Clamp(timeoutSeconds ?? AppleWorkerConstants.DefaultTranscribeTimeoutSeconds, 5, 1800);
        return SendAsync(
            new AppleWorkerRequest(
                Id: Guid.NewGuid().ToString("N"),
                Command: "transcribe",
                EngineFamily: engineFamily,
                Locale: locale,
                AudioPath: audioPath,
                ModelDirectory: modelDirectory,
                TimeoutSeconds: boundedTimeout,
                RequestedAcceleration: requestedAcceleration ?? "automatic",
                IncludeVolatileResults: false,
                FailOnEmptyFinal: failOnEmptyFinal,
                ModelVariant: modelVariant,
                SourceLanguage: sourceLanguage,
                AllowUnquantizedTurbo: allowUnquantizedTurbo ? true : null),
            TimeSpan.FromSeconds(boundedTimeout),
            cancellationToken);
    }

    public Task<AppleWorkerResponse> DiarizeAsync(
        string audioPath,
        string? modelDirectory = null,
        string? requestedAcceleration = null,
        int? timeoutSeconds = null,
        CancellationToken cancellationToken = default)
    {
        int boundedTimeout = Math.Clamp(timeoutSeconds ?? AppleWorkerConstants.DefaultDiarizeTimeoutSeconds, 5, 1800);
        return SendAsync(
            new AppleWorkerRequest(
                Id: Guid.NewGuid().ToString("N"),
                Command: "diarize",
                EngineFamily: AppleWorkerConstants.FluidAudioEngineFamily,
                AudioPath: audioPath,
                ModelDirectory: modelDirectory,
                TimeoutSeconds: boundedTimeout,
                RequestedAcceleration: requestedAcceleration ?? "automatic"),
            TimeSpan.FromSeconds(boundedTimeout),
            cancellationToken);
    }

    public Task<AppleWorkerResponse> TranslateAsync(
        string engineFamily,
        string sourceLanguage,
        string targetLanguage,
        IReadOnlyList<AppleTranslationSegmentInputPayload> segments,
        string? modelDirectory = null,
        string? requestedAcceleration = null,
        int? timeoutSeconds = null,
        CancellationToken cancellationToken = default)
    {
        int boundedTimeout = Math.Clamp(timeoutSeconds ?? AppleWorkerConstants.DefaultTranslateTimeoutSeconds, 5, 1800);
        return SendAsync(
            new AppleWorkerRequest(
                Id: Guid.NewGuid().ToString("N"),
                Command: "translate",
                EngineFamily: engineFamily,
                ModelDirectory: modelDirectory,
                TimeoutSeconds: boundedTimeout,
                RequestedAcceleration: requestedAcceleration ?? "gpu",
                SourceLanguage: sourceLanguage,
                TargetLanguage: targetLanguage,
                Segments: segments),
            TimeSpan.FromSeconds(boundedTimeout),
            cancellationToken);
    }

    public Task<AppleWorkerResponse> SynthesizeAsync(
        string engineFamily,
        string text,
        string outputAudioPath,
        string? targetLanguage = null,
        string? voiceId = null,
        float speed = 1.0f,
        string? referenceAudioPath = null,
        string? referenceText = null,
        string? modelDirectory = null,
        string? requestedAcceleration = null,
        int? timeoutSeconds = null,
        CancellationToken cancellationToken = default)
    {
        int boundedTimeout = Math.Clamp(timeoutSeconds ?? AppleWorkerConstants.DefaultSynthesizeTimeoutSeconds, 5, 1800);
        return SendAsync(
            new AppleWorkerRequest(
                Id: Guid.NewGuid().ToString("N"),
                Command: "synthesize",
                EngineFamily: engineFamily,
                Locale: targetLanguage,
                ModelDirectory: modelDirectory,
                TimeoutSeconds: boundedTimeout,
                RequestedAcceleration: requestedAcceleration ?? "automatic",
                TargetLanguage: targetLanguage,
                Text: text,
                VoiceId: voiceId,
                Speed: speed,
                OutputAudioPath: outputAudioPath,
                ReferenceAudioPath: referenceAudioPath,
                ReferenceText: referenceText),
            TimeSpan.FromSeconds(boundedTimeout),
            cancellationToken);
    }

    private async Task<AppleWorkerResponse> SendAsync(
        AppleWorkerRequest request,
        TimeSpan timeout,
        CancellationToken cancellationToken)
    {
        ObjectDisposedException.ThrowIf(disposed, this);
        cancellationToken.ThrowIfCancellationRequested();

        if (!OperatingSystem.IsMacOS())
        {
            return new AppleWorkerResponse(
                request.Id,
                AppleWorkerConstants.ProtocolVersion,
                AppleWorkerConstants.DefaultWorkerVersion,
                RuntimeBackendIds.AppleNative,
                false,
                new AppleWorkerError("unsupported_platform", $"Apple native worker is supported on macOS only (current OS: {RuntimeInformation.OSDescription})."));
        }

        await requestLock.WaitAsync(cancellationToken).ConfigureAwait(false);
        try
        {
            EnsureStarted(request.Id, out AppleWorkerResponse? startError);
            if (startError is not null || process is null)
            {
                return startError!;
            }

            using var timeoutCts = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken);
            timeoutCts.CancelAfter(timeout);

            string requestJson = JsonSerializer.Serialize(request, SerializerOptions);
            await process.StandardInput.WriteLineAsync(requestJson.AsMemory(), timeoutCts.Token).ConfigureAwait(false);
            await process.StandardInput.FlushAsync(timeoutCts.Token).ConfigureAwait(false);

            string? line = await process.StandardOutput.ReadLineAsync(timeoutCts.Token).ConfigureAwait(false);
            if (string.IsNullOrWhiteSpace(line))
            {
                string stderr = stderrTask is not null ? await SafeReadSessionStderrAsync(stderrTask).ConfigureAwait(false) : string.Empty;
                DiscardProcess();
                return new AppleWorkerResponse(
                    request.Id,
                    AppleWorkerConstants.ProtocolVersion,
                    AppleWorkerConstants.DefaultWorkerVersion,
                    RuntimeBackendIds.AppleNative,
                    false,
                    new AppleWorkerError("worker_empty_output", "Apple native worker produced no JSON output.", Detail: string.IsNullOrWhiteSpace(stderr) ? null : stderr.Trim()));
            }

            AppleWorkerResponse? parsed = JsonSerializer.Deserialize<AppleWorkerResponse>(line, SerializerOptions);
            if (parsed is null)
            {
                DiscardProcess();
                return new AppleWorkerResponse(
                    request.Id,
                    AppleWorkerConstants.ProtocolVersion,
                    AppleWorkerConstants.DefaultWorkerVersion,
                    RuntimeBackendIds.AppleNative,
                    false,
                    new AppleWorkerError("worker_invalid_json", "Apple native worker returned null JSON."));
            }

            if (!string.Equals(parsed.Id, request.Id, StringComparison.Ordinal))
            {
                DiscardProcess();
                return new AppleWorkerResponse(
                    request.Id,
                    AppleWorkerConstants.ProtocolVersion,
                    AppleWorkerConstants.DefaultWorkerVersion,
                    RuntimeBackendIds.AppleNative,
                    false,
                    new AppleWorkerError(
                        "worker_session_error",
                        $"Apple native worker returned mismatched response id '{parsed.Id ?? "<null>"}' for request '{request.Id ?? "<null>"}'.",
                        Retryable: true));
            }

            return parsed;
        }
        catch (OperationCanceledException)
        {
            DiscardProcess();
            throw;
        }
        catch (Exception ex) when (ex is not OperationCanceledException)
        {
            DiscardProcess();
            return new AppleWorkerResponse(
                request.Id,
                AppleWorkerConstants.ProtocolVersion,
                AppleWorkerConstants.DefaultWorkerVersion,
                RuntimeBackendIds.AppleNative,
                false,
                new AppleWorkerError("worker_session_error", ex.Message, Retryable: true));
        }
        finally
        {
            requestLock.Release();
        }
    }

    private void DiscardProcess()
    {
        if (process is not null)
        {
            using Process stale = process;
            process = null;
            stderrTask = null;
            AppleWorkerProcessClient.TryKill(stale);
        }
    }

    private static async Task<string> SafeReadSessionStderrAsync(Task<string> task)
    {
        try
        {
            return await task.WaitAsync(TimeSpan.FromSeconds(1)).ConfigureAwait(false);
        }
        catch (TimeoutException)
        {
            return string.Empty;
        }
        catch (OperationCanceledException)
        {
            return string.Empty;
        }
        catch (IOException)
        {
            return string.Empty;
        }
        catch (ObjectDisposedException)
        {
            return string.Empty;
        }
    }

    private void EnsureStarted(string? requestId, out AppleWorkerResponse? error)
    {
        error = null;
        if (process is { HasExited: false })
        {
            return;
        }

        process?.Dispose();
        process = null;

        string? workerPath = workerPathResolver();
        if (string.IsNullOrWhiteSpace(workerPath) || !File.Exists(workerPath))
        {
            error = new AppleWorkerResponse(
                requestId,
                AppleWorkerConstants.ProtocolVersion,
                AppleWorkerConstants.DefaultWorkerVersion,
                RuntimeBackendIds.AppleNative,
                false,
                new AppleWorkerError("worker_not_found", $"Apple native worker binary '{AppleWorkerLocator.BinaryName}' was not found."));
            return;
        }

        var psi = new ProcessStartInfo
        {
            FileName = workerPath,
            UseShellExecute = false,
            RedirectStandardInput = true,
            RedirectStandardOutput = true,
            RedirectStandardError = true,
            CreateNoWindow = true,
        };

        var proc = new Process { StartInfo = psi };
        if (!proc.Start())
        {
            proc.Dispose();
            error = new AppleWorkerResponse(
                requestId,
                AppleWorkerConstants.ProtocolVersion,
                AppleWorkerConstants.DefaultWorkerVersion,
                RuntimeBackendIds.AppleNative,
                false,
                new AppleWorkerError("worker_start_failed", "Failed to start persistent Apple native worker process."));
            return;
        }

        process = proc;
        stderrTask = proc.StandardError.ReadToEndAsync(CancellationToken.None);
    }

    public async ValueTask DisposeAsync()
    {
        if (disposed)
        {
            return;
        }

        disposed = true;
        if (process is not null)
        {
            using Process activeProcess = process;
            process = null;
            try
            {
                if (!activeProcess.HasExited)
                {
                    await activeProcess.StandardInput.WriteLineAsync("{\"command\":\"shutdown\"}").ConfigureAwait(false);
                    await activeProcess.StandardInput.FlushAsync().ConfigureAwait(false);
                    activeProcess.StandardInput.Close();
                    using var exitCts = new CancellationTokenSource(TimeSpan.FromSeconds(2));
                    await activeProcess.WaitForExitAsync(exitCts.Token).ConfigureAwait(false);
                }
            }
            catch (ObjectDisposedException)
            {
                AppleWorkerProcessClient.TryKill(activeProcess);
            }
            catch (InvalidOperationException)
            {
                AppleWorkerProcessClient.TryKill(activeProcess);
            }
            catch (IOException)
            {
                AppleWorkerProcessClient.TryKill(activeProcess);
            }
            catch (OperationCanceledException)
            {
                AppleWorkerProcessClient.TryKill(activeProcess);
            }
        }

        requestLock.Dispose();
    }
}
