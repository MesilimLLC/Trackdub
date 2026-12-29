using System.Collections.Concurrent;
using System.ComponentModel;
using System.Diagnostics;
using System.Text;
using System.Text.Json;
using Trackdub.Contracts.Diagnostics;
using Trackdub.Contracts.Pipeline;
using Trackdub.Inference.Onnx.Pool;
using Trackdub.Inference.Runtime.Planning;

namespace Trackdub.Inference.Onnx.Worker;

/// <summary>Runs engines that need ORT 1.30 in the out-of-process inference worker (ADR-0017).</summary>
public interface IInferenceWorkerClient
{
    /// <summary>Whether a worker executable was found; says nothing about whether it starts.</summary>
    bool IsInstalled { get; }

    /// <summary>Starts the worker if needed and returns its handshake, or null when it is unusable.</summary>
    Task<WorkerHelloResult?> TryGetHelloAsync(CancellationToken cancellationToken);

    /// <param name="nonEvictingWarmup">
    /// Optimization-only warmups pass true: the worker then declines to evict a resident model and
    /// returns a result with <see cref="WorkerTranslationResult.NotAttempted"/> set instead.
    /// </param>
    Task<WorkerTranslationResult> TranslateAsync(
        TranslationRequest request,
        StageRuntimePlan plan,
        CancellationToken cancellationToken,
        bool nonEvictingWarmup = false);

    /// <remarks>
    /// Cancelling a call while its request is still being written kills the worker, because its
    /// input pipe may then hold a partial frame. Other calls in flight on that worker fail with
    /// <see cref="InferenceWorkerException"/>, and the next call starts a fresh worker.
    /// </remarks>
    Task<TtsSynthesisResult> SynthesizeTtsAsync(
        TtsSynthesisRequest request,
        StageRuntimePlan plan,
        CancellationToken cancellationToken);

    /// <summary>
    /// Asks the worker to construct its Kokoro engine and real session for
    /// <paramref name="plan"/> without synthesizing. Success means a real session exists in
    /// the worker; failure throws <see cref="InferenceWorkerException"/> with the worker's
    /// reason and leaves the worker usable for a lazy inline synthesis retry.
    /// </summary>
    Task<WorkerWarmResult> WarmTtsAsync(
        StageRuntimePlan plan,
        CancellationToken cancellationToken);

    /// <summary>
    /// Separates a source in the worker, which writes the stem files itself. A cancelled call returns only once the
    /// worker has stopped, so the caller can delete the output directory.
    /// </summary>
    Task<WorkerSeparationResult> SeparateAsync(
        StemSeparationRequest request,
        StageRuntimePlan plan,
        IProgress<StemSeparationProgress>? progress,
        CancellationToken cancellationToken);

    /// <summary>Runs one short inference of the plan's separation model in the worker.</summary>
    Task<WorkerSeparationSmokeResult> SmokeTestSeparationAsync(
        StageRuntimePlan plan,
        CancellationToken cancellationToken);

    Task<WorkerSpeechAnalysisResult<TResult>> RunSpeechAnalysisAsync<TRequest, TResult>(
        TRequest request,
        StageRuntimePlan plan,
        CancellationToken cancellationToken) =>
        throw new NotSupportedException("This inference worker client does not support speech analysis.");

    Task<ExecutionProviderSmokeTestResult> SmokeTestSpeechAnalysisAsync(
        ExecutionProviderSmokeTestRequest request,
        CancellationToken cancellationToken) =>
        throw new NotSupportedException("This inference worker client does not support speech analysis.");
}

/// <summary>
/// Supervises one worker process: lazy start, version handshake, request correlation,
/// cancellation forwarding, and restart after a crash (at most <see cref="MaxStarts"/> starts per
/// client). A failed or mismatched worker fails the call with its reason; nothing falls back to
/// in-process execution silently.
/// </summary>
public sealed class InferenceWorkerClient : IInferenceWorkerClient, IAsyncDisposable, IDisposable
{
    public const string WorkerPathEnvironmentVariable = "TRACKDUB_INFERENCE_WORKER_PATH";

    /// <summary>Cold-start evidence source label for worker-hosted TTS completions.</summary>
    internal const string SynthesisSource = "inference-worker:tts";

    /// <summary>Cold-start evidence source label for worker-hosted separation completions.</summary>
    internal const string SeparationSource = "inference-worker:separation";
    public const string WorkerDirectoryName = "inference-worker";
    public const string WorkerExecutableName = "Trackdub.InferenceWorker.exe";
    private const int MaxStarts = 3;
    private const int StderrTailLines = 40;
    private const long MaxTranslationCharsPerWorkerCall = 16L * 1024 * 1024;

    private readonly string? executablePath;
    private readonly bool latentsyncOnly;
    private readonly SemaphoreSlim startGate = new(1, 1);
    private readonly SemaphoreSlim writeGate = new(1, 1);
    private readonly ConcurrentDictionary<long, PendingCall> pending = new();
    private readonly Queue<string> stderrTail = new();
    private Process? process;

    // Crash-restarted and still-draining replaced workers' handles. A replaced worker's handle is
    // disposed (and removed) once its calls drain; liveness checks go through IsAlive, which
    // treats a disposed handle as exited, so a stale fast-path snapshot never throws.
    private readonly List<Process> retired = [];

    // A failed tuning refresh is not retried for the same tuning environment until this delay
    // passes, so idle requests keep using the healthy worker instead of spawning a candidate each.
    internal TimeSpan RefreshRetryDelay { get; init; } = TimeSpan.FromSeconds(30);

    /// <summary>How long a cancelled separation may take to stop before its worker is killed.</summary>
    internal TimeSpan SeparationCancelGrace { get; init; } = TimeSpan.FromSeconds(15);
    private volatile IReadOnlyDictionary<string, string>? failedRefreshEnvironment;
    private long refreshRetryAfterTicks;

    /// <summary>Number of worker processes this client started; observable by tests.</summary>
    internal int ProcessesStarted => Volatile.Read(ref processesStarted);
    private int processesStarted;

    /// <summary>The client-wide failure reason, if any; observable by tests.</summary>
    internal string? UnusableReason => unusableReason;

    /// <summary>Retired handles still held; observable by tests.</summary>
    internal int RetiredCount
    {
        get
        {
            lock (workerGate)
            {
                return retired.Count;
            }
        }
    }

    // Guards request registration against the kill of a replaced worker.
    private readonly object workerGate = new();
    private readonly HashSet<Process> draining = [];

    // Workers whose response stream reached EOF or broke. Such a worker can still accept writes but
    // can never answer, so it is neither published as a replacement nor selected for requests.
    private readonly HashSet<Process> channelClosed = [];

    // Workers this client still manages, from handshake start until their single release in
    // ReleaseTracking. ReadLoopAsync records closure only for tracked workers, so a worker released
    // before its read loop exits does not re-add an entry nothing would ever remove.
    private readonly HashSet<Process> tracked = [];

    /// <summary>Workers still tracked for closure bookkeeping; observable by tests.</summary>
    internal (int Tracked, int ChannelClosed, int Draining) TrackingCounts
    {
        get
        {
            lock (workerGate)
            {
                return (tracked.Count, channelClosed.Count, draining.Count);
            }
        }
    }

    // One tuning refresh at a time, off the request path; cancelled when the client is disposed.
    private readonly CancellationTokenSource disposeCancellation = new();
    private Task refreshTask = Task.CompletedTask;
    private int refreshing;

    // A handshaken worker is published as one immutable snapshot so callers on the lock-free fast
    // path never pair a process with another process's handshake.
    private volatile RunningWorker? current;
    private string? unusableReason;
    private long nextId;
    private int starts;
    private int disposed;

    public InferenceWorkerClient(string? executablePath = null, bool latentsyncOnly = false)
    {
        this.executablePath = executablePath ?? LocateExecutable();
        this.latentsyncOnly = latentsyncOnly;
    }

    public bool IsInstalled => executablePath is not null;

    public async Task<WorkerTranslationResult> TranslateAsync(
        TranslationRequest request,
        StageRuntimePlan plan,
        CancellationToken cancellationToken,
        bool nonEvictingWarmup = false)
    {
        ArgumentNullException.ThrowIfNull(request);
        ArgumentNullException.ThrowIfNull(plan);
        WorkerPlan workerPlan = WorkerPlan.From(plan);
        var segments = new List<TranslatedTextSegment>(request.Segments.Count);
        StageRuntimeExecutionSummary? executionSummary = null;
        TranslationExecutionMetadata? translationMetadata = null;
        foreach (IReadOnlyList<TranslationInputSegment> chunk in ChunkSegments(request.Segments.OrderBy(static segment => segment.Index).ToList()))
        {
            WorkerTranslationResult partial = await SendRequestAsync<WorkerTranslationRequest, WorkerTranslationResult>(
                InferenceWorkerProtocol.Translation,
                new WorkerTranslationRequest(request with { Segments = chunk }, workerPlan, nonEvictingWarmup),
                cancellationToken).ConfigureAwait(false);
            if (partial.NotAttempted)
            {
                return new WorkerTranslationResult([], partial.ExecutionSummary, NotAttempted: true, Detail: partial.Detail,
                    TranslationMetadata: partial.TranslationMetadata);
            }

            segments.AddRange(partial.Segments);
            executionSummary = partial.ExecutionSummary ?? executionSummary;
            translationMetadata = partial.TranslationMetadata ?? translationMetadata;
        }

        return new WorkerTranslationResult(segments, executionSummary, TranslationMetadata: translationMetadata);
    }

    /// <summary>
    /// Splits segments so each worker call stays well below <see cref="InferenceWorkerProtocol.MaxMessageBytes"/>.
    /// Always yields at least one chunk so empty requests still reach the worker.
    /// </summary>
    internal static IEnumerable<IReadOnlyList<TranslationInputSegment>> ChunkSegments(
        IReadOnlyList<TranslationInputSegment> segments)
    {
        var chunk = new List<TranslationInputSegment>();
        long chunkChars = 0;
        foreach (TranslationInputSegment segment in segments)
        {
            int length = segment.Text.Length;
            if (chunk.Count > 0 && chunkChars + length > MaxTranslationCharsPerWorkerCall)
            {
                yield return chunk;
                chunk = [];
                chunkChars = 0;
            }

            chunk.Add(segment);
            chunkChars += length;
        }

        yield return chunk;
    }

    public static string? LocateExecutable()
    {
        string? configured = Environment.GetEnvironmentVariable(WorkerPathEnvironmentVariable);
        if (!string.IsNullOrWhiteSpace(configured))
        {
            return File.Exists(configured) ? Path.GetFullPath(configured) : null;
        }

        string candidate = Path.Join(AppContext.BaseDirectory, WorkerDirectoryName, WorkerExecutableName);
        return File.Exists(candidate) ? candidate : null;
    }

    public async Task<WorkerHelloResult?> TryGetHelloAsync(CancellationToken cancellationToken)
    {
        try
        {
            return (await EnsureStartedAsync(cancellationToken).ConfigureAwait(false)).Hello;
        }
        catch (Exception ex) when (ex is InferenceWorkerException
            or System.ComponentModel.Win32Exception
            or InvalidDataException
            or JsonException
            or IOException)
        {
            // Discovery asks whether the worker is usable; a worker that cannot start or answers
            // garbage is simply unusable, not a reason to fail discovery for every provider.
            return null;
        }
    }

    public Task<TtsSynthesisResult> SynthesizeTtsAsync(
        TtsSynthesisRequest request,
        StageRuntimePlan plan,
        CancellationToken cancellationToken) =>
        SynthesizeTtsAsync(request, plan, cancellationToken, voiceCloningAuthorized: false);

    internal async Task<TtsSynthesisResult> SynthesizeTtsAsync(
        TtsSynthesisRequest request,
        StageRuntimePlan plan,
        CancellationToken cancellationToken,
        bool voiceCloningAuthorized)
    {
        ArgumentNullException.ThrowIfNull(request);
        ArgumentNullException.ThrowIfNull(plan);
        if (request.VoiceCloneReference is not null &&
            (!voiceCloningAuthorized || plan.Stage != Domain.RuntimeStage.Tts ||
             !CudaSpeechWorkerRoutes.Supports(plan.Stage, plan.EngineFamily)))
        {
            throw new NotSupportedException("The inference worker does not run voice cloning for this model.");
        }

        VoiceCloneReference? voiceClone = request.VoiceCloneReference;
        WorkerMessage response = await SendAsync(
            InferenceWorkerProtocol.TtsSynthesize,
            InferenceWorkerProtocol.ToPayload(new WorkerTtsRequest(
                request.Text,
                request.LanguageCode,
                request.Voice,
                request.Speed,
                request.PhonemeOverride,
                request.TargetDurationSeconds,
                WorkerPlan.From(plan),
                voiceClone is null ? null : voiceClone with { ReferenceClipPath = Path.GetFullPath(voiceClone.ReferenceClipPath) })),
            cancellationToken).ConfigureAwait(false);
        // The worker process has no ambient capture of its own, so the host reports the
        // completion here: the result arrived, so the out-of-process inference completed.
        ColdStartCapture.MarkInferenceCompleted(SynthesisSource);
        WorkerTtsResult result = InferenceWorkerProtocol.FromPayload<WorkerTtsResult>(response.Payload);
        byte[] wavBytes = RequireTtsBinaryPayload(response);
        LastTtsExecutionSummary = result.ExecutionSummary;
        return new TtsSynthesisResult(
            wavBytes,
            result.DurationSamples,
            result.SampleRate,
            result.ModelId,
            result.VoiceId,
            result.Provider);
    }

    internal static byte[] RequireTtsBinaryPayload(WorkerMessage response) =>
        response.BinaryPayload
        ?? throw new InvalidDataException("The inference worker TTS response did not include binary audio.");

    public async Task<WorkerWarmResult> WarmTtsAsync(
        StageRuntimePlan plan,
        CancellationToken cancellationToken)
    {
        ArgumentNullException.ThrowIfNull(plan);
        return await SendRequestAsync<WorkerWarmRequest, WorkerWarmResult>(
            InferenceWorkerProtocol.TtsWarm,
            new WorkerWarmRequest(WorkerPlan.From(plan)),
            cancellationToken).ConfigureAwait(false);
    }

    public async Task<WorkerSeparationResult> SeparateAsync(
        StemSeparationRequest request,
        StageRuntimePlan plan,
        IProgress<StemSeparationProgress>? progress,
        CancellationToken cancellationToken)
    {
        ArgumentNullException.ThrowIfNull(request);
        ArgumentNullException.ThrowIfNull(plan);
        WorkerMessage response = await SendAsync(
            InferenceWorkerProtocol.Separation,
            InferenceWorkerProtocol.ToPayload(new WorkerSeparationRequest(WithFullPaths(request), WorkerPlan.From(plan))),
            cancellationToken,
            new SendOptions(
                message =>
                {
                    if (!cancellationToken.IsCancellationRequested)
                    {
                        progress?.Report(InferenceWorkerProtocol.FromPayload<StemSeparationProgress>(message.Payload));
                    }
                },
                SeparationCancelGrace)).ConfigureAwait(false);
        ColdStartCapture.MarkInferenceCompleted(SeparationSource);
        return InferenceWorkerProtocol.FromPayload<WorkerSeparationResult>(response.Payload);
    }

    public Task<WorkerSeparationSmokeResult> SmokeTestSeparationAsync(
        StageRuntimePlan plan,
        CancellationToken cancellationToken)
    {
        ArgumentNullException.ThrowIfNull(plan);
        return SendRequestAsync<WorkerSeparationSmokeRequest, WorkerSeparationSmokeResult>(
            InferenceWorkerProtocol.SeparationSmoke,
            new WorkerSeparationSmokeRequest(WorkerPlan.From(plan)),
            cancellationToken);
    }

    public Task<WorkerSpeechAnalysisResult<TResult>> RunSpeechAnalysisAsync<TRequest, TResult>(
        TRequest request,
        StageRuntimePlan plan,
        CancellationToken cancellationToken) =>
        SendRequestAsync<WorkerSpeechAnalysisRequest<TRequest>, WorkerSpeechAnalysisResult<TResult>>(
            InferenceWorkerProtocol.SpeechAnalysis,
            new WorkerSpeechAnalysisRequest<TRequest>(request, WorkerPlan.From(plan)),
            cancellationToken,
            new SendOptions(null, SeparationCancelGrace));

    public Task<ExecutionProviderSmokeTestResult> SmokeTestSpeechAnalysisAsync(
        ExecutionProviderSmokeTestRequest request,
        CancellationToken cancellationToken) =>
        SendRequestAsync<ExecutionProviderSmokeTestRequest, ExecutionProviderSmokeTestResult>(
            InferenceWorkerProtocol.SpeechAnalysisSmoke,
            request,
            cancellationToken);

    /// <summary>Dedicated repair workers cannot retain a speech/separation session.
    /// Cancellation waits for the worker to stop (or retires it) before the caller
    /// may clean staged frames.</summary>
    public async Task<WorkerLatentSyncResult> RepairLatentSyncAsync(FrameExtractionResult frames,
        string audioPath, string stagedFramesDirectory, StageRuntimePlan plan, CancellationToken cancellationToken,
        LipSynthesisFaceAnchor? approvedFaceAnchor = null, LipSynthesisOptions? options = null)
    {
        if (!latentsyncOnly)
            throw new InvalidOperationException("LatentSync requires a dedicated inference worker.");
        WorkerMessage response = await SendAsync(InferenceWorkerProtocol.LatentSyncRepair,
            InferenceWorkerProtocol.ToPayload(new WorkerLatentSyncRequest(
                frames with { FramesDirectory = Path.GetFullPath(frames.FramesDirectory) },
                Path.GetFullPath(audioPath), Path.GetFullPath(stagedFramesDirectory), WorkerPlan.From(plan), approvedFaceAnchor, options)),
            cancellationToken, new SendOptions(null, SeparationCancelGrace)).ConfigureAwait(false);
        return InferenceWorkerProtocol.FromPayload<WorkerLatentSyncResult>(response.Payload);
    }
    // The worker runs in its own working directory, so a relative path would name another file there.
    internal static StemSeparationRequest WithFullPaths(StemSeparationRequest request) =>
        request with
        {
            SourceAudioPath = Path.GetFullPath(request.SourceAudioPath),
            VocalsOutputPath = Path.GetFullPath(request.VocalsOutputPath),
            AmbianceOutputPath = Path.GetFullPath(request.AmbianceOutputPath),
            MusicOutputPath = FullPathOrNull(request.MusicOutputPath),
            SoundEffectsOutputPath = FullPathOrNull(request.SoundEffectsOutputPath),
            RawStemOutputPaths = request.RawStemOutputPaths?.ToDictionary(
                static pair => pair.Key, static pair => Path.GetFullPath(pair.Value), StringComparer.OrdinalIgnoreCase),
            Prompt = request.Prompt is { Video: { } video } prompt
                ? prompt with
                {
                    Video = video with
                    {
                        Frames = [.. video.Frames.Select(static frame => Path.IsPathFullyQualified(frame.PixelsPath)
                            ? frame
                            : frame with { PixelsPath = Path.GetFullPath(frame.PixelsPath) })],
                    },
                }
                : request.Prompt,
        };

    private static string? FullPathOrNull(string? path) =>
        string.IsNullOrWhiteSpace(path) ? null : Path.GetFullPath(path);

    private async Task<TResponse> SendRequestAsync<TRequest, TResponse>(
        string messageKind,
        TRequest request,
        CancellationToken cancellationToken,
        SendOptions? options = null)
    {
        WorkerMessage response = await SendAsync(
            messageKind,
            InferenceWorkerProtocol.ToPayload(request),
            cancellationToken,
            options).ConfigureAwait(false);
        return InferenceWorkerProtocol.FromPayload<TResponse>(response.Payload);
    }

    /// <summary>Execution summary the worker reported for the most recent synthesis.</summary>
    public StageRuntimeExecutionSummary? LastTtsExecutionSummary { get; private set; }

    /// <summary>Registers a request of an arbitrary kind and awaits its reply; for tests.</summary>
    internal Task<WorkerMessage> SendRawAsync(string kind, CancellationToken cancellationToken) =>
        SendAsync(kind, InferenceWorkerProtocol.ToPayload(0), cancellationToken);

    private async Task<WorkerMessage> SendAsync(
        string kind,
        JsonElement payload,
        CancellationToken cancellationToken,
        SendOptions? options = null)
    {
        long id = Interlocked.Increment(ref nextId);
        var completion = new TaskCompletionSource<WorkerMessage>(TaskCreationOptions.RunContinuationsAsynchronously);
        Process running;
        while (true)
        {
            running = (await EnsureStartedAsync(cancellationToken).ConfigureAwait(false)).Process;
            // Registration and the draining check share one lock with the refresh's kill decision,
            // so a worker being replaced is never killed under a request that just chose it.
            lock (workerGate)
            {
                // A worker that is no longer current was replaced; selecting it again would write to a
                // process already chosen for termination, so repeat the selection instead.
                if (ReferenceEquals(current?.Process, running) && !draining.Contains(running) && !channelClosed.Contains(running))
                {
                    pending[id] = new PendingCall(running, completion, options?.OnProgress);
                    break;
                }
            }
        }

        try
        {
            await WriteAsync(running, new WorkerMessage(id, kind, payload), cancellationToken).ConfigureAwait(false);
            using CancellationTokenRegistration registration = cancellationToken.Register(() => _ = SendCancelAsync(running, id));
            WorkerMessage response = options?.CancelGrace is { } grace
                ? await WaitUntilStoppedAsync(running, completion.Task, grace, cancellationToken).ConfigureAwait(false)
                : await completion.Task.WaitAsync(cancellationToken).ConfigureAwait(false);
            ThrowIfErrorResponse(response, cancellationToken);

            return response;
        }
        finally
        {
            pending.TryRemove(id, out _);
            KillIfDrained(running);
        }
    }

    internal static void ThrowIfErrorResponse(WorkerMessage response, CancellationToken cancellationToken)
    {
        if (response.Kind != InferenceWorkerProtocol.Error)
        {
            return;
        }

        if (response.ErrorType == nameof(OperationCanceledException))
        {
            throw new OperationCanceledException(response.Error, cancellationToken);
        }

        throw new InferenceWorkerException($"Inference worker failed ({response.ErrorType}): {response.Error}")
        {
            IsExternalMemoryAdmissionFailure = response.ErrorType == nameof(ExternalMemoryAdmissionException),
        };
    }

    /// <summary>
    /// Awaits the reply. When cancelled, waits for the worker to confirm that it stopped, and kills it after
    /// <paramref name="grace"/>, because a request that writes files must not outlive its caller.
    /// </summary>
    private static async Task<WorkerMessage> WaitUntilStoppedAsync(
        Process owner,
        Task<WorkerMessage> reply,
        TimeSpan grace,
        CancellationToken cancellationToken)
    {
        try
        {
            return await reply.WaitAsync(cancellationToken).ConfigureAwait(false);
        }
        catch (OperationCanceledException) when (cancellationToken.IsCancellationRequested)
        {
            try
            {
                await reply.WaitAsync(grace, CancellationToken.None).ConfigureAwait(false);
            }
            catch (TimeoutException)
            {
                KillQuietly(owner);
                await WaitForExitQuietlyAsync(owner).ConfigureAwait(false);
            }
            catch (InferenceWorkerException)
            {
                // The read loop stopped the worker before failing the reply, so it cannot write any more files.
            }

            throw;
        }
    }

    private static async Task WaitForExitQuietlyAsync(Process target)
    {
        try
        {
            using var timeout = new CancellationTokenSource(TimeSpan.FromSeconds(5));
            await target.WaitForExitAsync(timeout.Token).ConfigureAwait(false);
        }
        catch (Exception ex) when (ex is OperationCanceledException or InvalidOperationException or Win32Exception)
        {
            // Killed already; a handle that lingers or was released changes nothing for the caller.
        }
    }

    // A replaced worker keeps serving calls it already owns; the last one to finish stops it.
    private void KillIfDrained(Process candidate)
    {
        bool kill;
        lock (workerGate)
        {
            kill = draining.Contains(candidate) && !pending.Values.Any(call => ReferenceEquals(call.Owner, candidate));
            if (kill)
            {
                ReleaseTracking(candidate);
            }
        }

        if (kill)
        {
            // No call owns the replaced worker and it is no longer current, so nothing can select
            // it again: its handle is released here instead of being held until DisposeAsync.
            KillQuietly(candidate);
            candidate.Dispose();
        }
    }

    // The one place a worker leaves every tracking set. Callers hold workerGate.
    private void ReleaseTracking(Process target)
    {
        draining.Remove(target);
        retired.Remove(target);
        channelClosed.Remove(target);
        tracked.Remove(target);
    }

    private async Task<RunningWorker> EnsureStartedAsync(CancellationToken cancellationToken)
    {
        ObjectDisposedException.ThrowIf(Volatile.Read(ref disposed) != 0, this);
        if (current is { } running && IsUsable(running.Process))
        {
            // A stale tuning snapshot is refreshed in the background; this request keeps using the
            // healthy worker instead of waiting for the replacement's hello.
            if (NeedsTuningRefresh(running))
            {
                StartBackgroundRefresh();
            }

            return running;
        }

        await startGate.WaitAsync(cancellationToken).ConfigureAwait(false);
        try
        {
            if (current is { } alreadyRunning && IsUsable(alreadyRunning.Process))
            {
                return alreadyRunning;
            }

            // DisposeAsync may have run while this call waited for the gate.
            ObjectDisposedException.ThrowIf(Volatile.Read(ref disposed) != 0, this);

            if (unusableReason is not null)
            {
                throw new InferenceWorkerException(unusableReason);
            }

            if (executablePath is null)
            {
                throw new InferenceWorkerException(
                    $"The inference worker is not installed (expected {WorkerDirectoryName}/{WorkerExecutableName} next to the application, or {WorkerPathEnvironmentVariable}).");
            }

            if (++starts > MaxStarts)
            {
                unusableReason = $"The inference worker stopped {MaxStarts} times; not restarting it again. Last output: {StderrSnapshot()}";
                throw new InferenceWorkerException(unusableReason);
            }

            IReadOnlyDictionary<string, string> tuningEnvironment =
                Trackdub.Contracts.Diagnostics.InferenceTuning.Current.ToWorkerEnvironment();
            Process started = Start(executablePath, tuningEnvironment);

            // Crash restart: the previous process is already gone.
            current = null;
            Process? crashed = process;
            if (crashed is not null)
            {
                lock (workerGate)
                {
                    retired.Add(crashed);
                    draining.Add(crashed);
                }

                // Same lifecycle as a refresh-replaced worker: stopped now unless a call still owns it.
                KillIfDrained(crashed);
            }

            process = started;
            bool handshaken = false;
            try
            {
                RunningWorker handshake = await HandshakeAsync(started, isRefresh: false, cancellationToken).ConfigureAwait(false);
                RunningWorker worker = handshake with { TuningEnvironment = tuningEnvironment };
                handshaken = true;
                current = worker;
                return worker;
            }
            finally
            {
                // A worker that never completed the handshake must not linger holding GPU memory.
                if (!handshaken)
                {
                    KillQuietly(started);
                }
            }
        }
        finally
        {
            startGate.Release();
        }
    }

    private void StartBackgroundRefresh()
    {
        if (Interlocked.CompareExchange(ref refreshing, 1, 0) != 0)
        {
            return;
        }

        lock (workerGate)
        {
            refreshTask = Task.Run(RefreshInBackgroundAsync, CancellationToken.None);
        }
    }

    /// <summary>Completes when the in-flight background refresh, if any, has finished; for tests.</summary>
    internal Task WaitForRefreshAsync()
    {
        lock (workerGate)
        {
            return refreshTask;
        }
    }

    private async Task RefreshInBackgroundAsync()
    {
        try
        {
            CancellationToken token = disposeCancellation.Token;
            await startGate.WaitAsync(token).ConfigureAwait(false);
            try
            {
                if (Volatile.Read(ref disposed) != 0 ||
                    executablePath is null ||
                    unusableReason is not null ||
                    current is not { } healthy ||
                    !IsUsable(healthy.Process) ||
                    !IsTuningStale(healthy))
                {
                    return;
                }

                IReadOnlyDictionary<string, string> tuningEnvironment =
                    Trackdub.Contracts.Diagnostics.InferenceTuning.Current.ToWorkerEnvironment();
                try
                {
                    await RefreshAsync(executablePath, healthy, tuningEnvironment, token).ConfigureAwait(false);
                }
                catch (Exception ex) when (ex is not OperationCanceledException)
                {
                    // The refresh is optional: the healthy worker keeps serving, and the same
                    // tuning snapshot is not retried until the delay passes.
                    failedRefreshEnvironment = tuningEnvironment;
                    Volatile.Write(ref refreshRetryAfterTicks, Environment.TickCount64 + (long)RefreshRetryDelay.TotalMilliseconds);
                }
            }
            finally
            {
                startGate.Release();
            }
        }
        catch (Exception ex) when (ex is OperationCanceledException or ObjectDisposedException)
        {
            // The client was disposed while the refresh waited or ran.
        }
        finally
        {
            Volatile.Write(ref refreshing, 0);
        }
    }

    /// <summary>
    /// Starts a replacement for an idle, healthy worker whose tuning is stale. The healthy worker
    /// stays current until the replacement handshakes, so a cancelled or failed refresh leaves it
    /// tracked and usable. A failed candidate was never published, so its handle is disposed here.
    /// </summary>
    private async Task<RunningWorker> RefreshAsync(
        string path,
        RunningWorker healthy,
        IReadOnlyDictionary<string, string> tuningEnvironment,
        CancellationToken cancellationToken)
    {
        Process started = Start(path, tuningEnvironment);
        Process replaced = healthy.Process;
        bool handshaken = false;
        try
        {
            RunningWorker handshake = await HandshakeAsync(started, isRefresh: true, cancellationToken).ConfigureAwait(false);
            RunningWorker worker = handshake with { TuningEnvironment = tuningEnvironment };
            lock (workerGate)
            {
                // A candidate whose response stream already closed can never answer a request.
                if (channelClosed.Contains(started))
                {
                    throw new InferenceWorkerException(
                        $"The replacement inference worker closed its response stream after the handshake. Output: {StderrSnapshot()}");
                }

                current = worker;
                retired.Add(replaced);
                process = started;
                draining.Add(replaced);
            }

            handshaken = true;

            failedRefreshEnvironment = null;
            KillIfDrained(replaced);
            return worker;
        }
        finally
        {
            if (!handshaken)
            {
                lock (workerGate)
                {
                    ReleaseTracking(started);
                }

                KillQuietly(started);
                started.Dispose();
            }
        }
    }

    /// <param name="isRefresh">
    /// True when a healthy worker remains: a build mismatch then rejects only this candidate and
    /// does not mark the whole client unusable.
    /// </param>
    private async Task<RunningWorker> HandshakeAsync(Process started, bool isRefresh, CancellationToken cancellationToken)
    {
        WorkerMessage response;
        long id = Interlocked.Increment(ref nextId);
        var completion = new TaskCompletionSource<WorkerMessage>(TaskCreationOptions.RunContinuationsAsynchronously);
        pending[id] = new PendingCall(started, completion);
        lock (workerGate)
        {
            tracked.Add(started);
        }

        _ = Task.Run(() => ReadLoopAsync(started), CancellationToken.None);
        try
        {
            await WriteAsync(started, new WorkerMessage(id, InferenceWorkerProtocol.Hello), cancellationToken).ConfigureAwait(false);
            response = await completion.Task.WaitAsync(TimeSpan.FromSeconds(60), cancellationToken).ConfigureAwait(false);
        }
        catch (TimeoutException)
        {
            throw new InferenceWorkerException($"The inference worker did not answer the handshake. Output: {StderrSnapshot()}");
        }
        finally
        {
            pending.TryRemove(id, out _);
        }

        if (response.Kind == InferenceWorkerProtocol.Error)
        {
            throw new InferenceWorkerException($"Inference worker handshake failed: {response.Error}");
        }

        WorkerHelloResult result = InferenceWorkerProtocol.FromPayload<WorkerHelloResult>(response.Payload);
        if (result.ProtocolVersion != InferenceWorkerProtocol.Version ||
            !string.Equals(result.BuildStamp, InferenceWorkerProtocol.BuildStamp, StringComparison.Ordinal))
        {
            string mismatch =
                $"The inference worker at '{executablePath}' is from a different build (protocol {result.ProtocolVersion}, " +
                $"build {result.BuildStamp}; expected protocol {InferenceWorkerProtocol.Version}, build {InferenceWorkerProtocol.BuildStamp}).";
            if (!isRefresh)
            {
                unusableReason = mismatch;
            }

            throw new InferenceWorkerException(mismatch);
        }

        return new RunningWorker(started, result);
    }

    // Runs from a cancellation callback that nothing awaits, so it must never fault.
    private async Task SendCancelAsync(Process target, long requestId)
    {
        try
        {
            await WriteAsync(target, new WorkerMessage(Interlocked.Increment(ref nextId), InferenceWorkerProtocol.Cancel,
                InferenceWorkerProtocol.ToPayload(requestId)), CancellationToken.None).ConfigureAwait(false);
        }
        catch (Exception ex) when (ex is InferenceWorkerException or ObjectDisposedException or InvalidOperationException)
        {
            // The worker is gone or the client is disposed; the caller's wait is already cancelled.
        }
    }

    /// <summary>
    /// True when the saved tuning preferences changed since the worker started and no call is in
    /// flight on it. The worker reads tuning only from its environment at startup, so an idle
    /// worker is replaced; a busy one keeps serving its in-flight calls and is refreshed later.
    /// </summary>
    private bool NeedsTuningRefresh(RunningWorker running) =>
        IsTuningStale(running) && !pending.Values.Any(call => ReferenceEquals(call.Owner, running.Process));

    // The refresh task re-checks only staleness: the request that triggered it is registered in
    // pending, and a busy worker is replaced anyway (it drains its calls before being stopped).
    private bool IsTuningStale(RunningWorker running)
    {
        IReadOnlyDictionary<string, string> now =
            Trackdub.Contracts.Diagnostics.InferenceTuning.Current.ToWorkerEnvironment();
        if (failedRefreshEnvironment is { } failed &&
            !TuningEnvironmentChanged(failed, now) &&
            Environment.TickCount64 < Volatile.Read(ref refreshRetryAfterTicks))
        {
            return false;
        }

        return TuningEnvironmentChanged(running.TuningEnvironment, now);
    }

    /// <summary>True when the environment a worker started with differs from the current one.</summary>
    internal static bool TuningEnvironmentChanged(
        IReadOnlyDictionary<string, string>? startedWith,
        IReadOnlyDictionary<string, string> now) =>
        startedWith is not null &&
        !(startedWith.Count == now.Count &&
          startedWith.All(pair => now.TryGetValue(pair.Key, out string? value) && value == pair.Value));

    private Process Start(string path, IReadOnlyDictionary<string, string> tuningEnvironment)
    {
        var startInfo = new ProcessStartInfo(path)
        {
            UseShellExecute = false,
            RedirectStandardInput = true,
            RedirectStandardOutput = true,
            RedirectStandardError = true,
            CreateNoWindow = true,
            WorkingDirectory = Path.GetDirectoryName(path)!,
        };
        if (latentsyncOnly)
            startInfo.ArgumentList.Add("--latentsync-only");

        // The worker reads only environment variables, so saved tuning preferences reach it here.
        foreach ((string name, string value) in tuningEnvironment)
        {
            startInfo.Environment[name] = value;
        }

        if (OperatingSystem.IsWindows() || OperatingSystem.IsLinux())
        {
            startInfo.KillOnParentExit = true;
        }

        Process started = Process.Start(startInfo)
            ?? throw new InferenceWorkerException($"The inference worker at '{path}' did not start.");
        try
        {
            started.ErrorDataReceived += (_, e) =>
            {
                if (e.Data is null)
                {
                    return;
                }

                lock (stderrTail)
                {
                    stderrTail.Enqueue(e.Data);
                    while (stderrTail.Count > StderrTailLines)
                    {
                        stderrTail.Dequeue();
                    }
                }
            };
            Interlocked.Increment(ref processesStarted);
            started.BeginErrorReadLine();
        }
        catch
        {
            // The caller never receives the process, so nothing else would stop or release it.
            KillQuietly(started);
            started.Dispose();
            throw;
        }

        // The read loop starts from HandshakeAsync once the hello call is registered, so a worker
        // that closes stdout immediately still fails that call instead of timing out.
        return started;
    }

    private async Task ReadLoopAsync(Process owner)
    {
        string reason = "The inference worker exited unexpectedly.";
        try
        {
            Stream output = owner.StandardOutput.BaseStream;
            while (await InferenceWorkerProtocol.ReadAsync(output, CancellationToken.None).ConfigureAwait(false) is { } message)
            {
                if (pending.TryGetValue(message.Id, out PendingCall? call))
                {
                    if (message.Kind == InferenceWorkerProtocol.Progress)
                    {
                        ReportQuietly(call, message);
                    }
                    else
                    {
                        call.Completion.TrySetResult(message);
                    }
                }
            }
        }
        catch (Exception ex) when (ex is IOException or InvalidDataException or JsonException or ObjectDisposedException)
        {
            // A broken or closed pipe is how a worker exit shows up; the calls below fail with it.
            reason = $"The inference worker stream closed ({ex.GetType().Name}: {ex.Message}).";
        }
        catch (Exception ex)
        {
            // Nothing observes this loop's task, so every failure must reach the pending calls.
            reason = $"The inference worker connection failed ({ex.GetType().Name}: {ex.Message}).";
        }

        // The worker exited or its stream broke: every outstanding call fails with what it said.
        lock (workerGate)
        {
            if (tracked.Contains(owner))
            {
                channelClosed.Add(owner);
            }
        }

        // A closed or corrupt stream does not mean the process ended, and a caller deletes its output files as soon as
        // its call fails, so the worker is stopped before any call hears of it.
        KillQuietly(owner);
        await WaitForExitQuietlyAsync(owner).ConfigureAwait(false);

        reason = $"{reason} Output: {StderrSnapshot()}";
        // Only this process's calls: a replacement worker's requests share the map.
        foreach (PendingCall call in pending.Values.Where(call => ReferenceEquals(call.Owner, owner)))
        {
            call.Completion.TrySetException(new InferenceWorkerException(reason));
        }
    }

    // This loop serves every call on the worker, so one caller's faulty progress handler must not end it.
    private static void ReportQuietly(PendingCall call, WorkerMessage message)
    {
        try
        {
            call.OnProgress?.Invoke(message);
        }
        catch (Exception ex)
        {
            Trace.TraceWarning($"Inference worker progress #{message.Id} was not delivered: {ex.Message}");
        }
    }

    private async Task WriteAsync(Process target, WorkerMessage message, CancellationToken cancellationToken)
    {
        await writeGate.WaitAsync(cancellationToken).ConfigureAwait(false);
        try
        {
            cancellationToken.ThrowIfCancellationRequested();
            try
            {
                await InferenceWorkerProtocol.WriteAsync(target.StandardInput.BaseStream, message, cancellationToken).ConfigureAwait(false);
            }
            catch (OperationCanceledException)
            {
                // Cancelled mid-frame (a worker that stopped draining its input can block the write
                // indefinitely): the pipe may hold a partial frame, so this worker cannot be trusted
                // with another message. Killing it ends its read loop and the next call restarts it.
                KillQuietly(target);
                throw;
            }
        }
        catch (IOException ex)
        {
            throw new InferenceWorkerException($"The inference worker is not accepting requests: {ex.Message}. Output: {StderrSnapshot()}");
        }
        finally
        {
            writeGate.Release();
        }
    }

    private string StderrSnapshot()
    {
        lock (stderrTail)
        {
            return stderrTail.Count == 0 ? "(none)" : string.Join(Environment.NewLine, stderrTail);
        }
    }

    // A disposed handle (a drained replaced worker) reads as exited instead of throwing.
    private bool IsUsable(Process target)
    {
        if (!IsAlive(target))
        {
            return false;
        }

        lock (workerGate)
        {
            return !channelClosed.Contains(target);
        }
    }

    private static bool IsAlive(Process target)
    {
        try
        {
            return !target.HasExited;
        }
        catch (InvalidOperationException)
        {
            return false;
        }
    }

    private static void KillQuietly(Process target)
    {
        try
        {
            if (!target.HasExited)
            {
                target.Kill(entireProcessTree: true);
            }
        }
        catch (Exception ex) when (ex is InvalidOperationException or Win32Exception or AggregateException)
        {
            // The process already exited or is exiting between the check and the kill; nothing is left to stop.
        }
    }

    // DI containers disposed synchronously (console hosts) require IDisposable on singletons.
    public void Dispose() => DisposeAsync().AsTask().GetAwaiter().GetResult();

    public async ValueTask DisposeAsync()
    {
        if (Interlocked.Exchange(ref disposed, 1) != 0)
        {
            return;
        }

        // Wait out any start in progress so the process it creates is the one killed below.
        // Callers queued behind it then see the disposed flag inside the gate.
        await disposeCancellation.CancelAsync().ConfigureAwait(false);
        await startGate.WaitAsync().ConfigureAwait(false);

        if (process is { } running && IsAlive(running))
        {
            try
            {
                await WriteAsync(running, new WorkerMessage(Interlocked.Increment(ref nextId), InferenceWorkerProtocol.Shutdown), CancellationToken.None)
                    .ConfigureAwait(false);
                using var timeout = new CancellationTokenSource(TimeSpan.FromSeconds(5));
                await running.WaitForExitAsync(timeout.Token).ConfigureAwait(false);
            }
            catch (Exception ex) when (ex is InferenceWorkerException or OperationCanceledException)
            {
                // The worker ignored or could not receive the shutdown request; it is killed below.
            }

            KillQuietly(running);
        }

        process?.Dispose();
        Process[] retiredSnapshot;
        lock (workerGate)
        {
            retiredSnapshot = [.. retired];
            retired.Clear();
        }

        foreach (Process old in retiredSnapshot)
        {
            KillQuietly(old);
            old.Dispose();
        }

        Task pendingRefresh;
        lock (workerGate)
        {
            pendingRefresh = refreshTask;
        }

        await pendingRefresh.ConfigureAwait(false);
        disposeCancellation.Dispose();
        writeGate.Dispose();

        // Not disposed: queued EnsureStartedAsync callers must wake and throw, not hang.
        startGate.Release();
    }

    private sealed record RunningWorker(Process Process, WorkerHelloResult Hello)
    {
        /// <summary>The tuning environment the process was started with.</summary>
        public IReadOnlyDictionary<string, string>? TuningEnvironment { get; init; }
    }

    private sealed record PendingCall(
        Process Owner,
        TaskCompletionSource<WorkerMessage> Completion,
        Action<WorkerMessage>? OnProgress = null);

    /// <param name="CancelGrace">Set when a cancelled call must wait for the worker to stop.</param>
    private sealed record SendOptions(Action<WorkerMessage>? OnProgress, TimeSpan? CancelGrace);
}

public sealed class InferenceWorkerException(string message) : InvalidOperationException(message)
{
    internal bool IsExternalMemoryAdmissionFailure { get; init; }
}
