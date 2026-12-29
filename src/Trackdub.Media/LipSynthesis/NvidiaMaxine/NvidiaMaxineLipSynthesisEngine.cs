using System.Collections.Concurrent;
using System.Globalization;
using Trackdub.Contracts.Pipeline;
using Trackdub.Media.Process;

namespace Trackdub.Media.LipSynthesis.NvidiaMaxine;

/// <summary>
/// Video lip synthesis through NVIDIA Maxine AR SDK LipSync, run out of process. The AR SDK ships
/// its own CUDA and TensorRT DLLs, so it runs in a separate host executable rather than in
/// Trackdub's process, where other CUDA/TensorRT runtimes may already be loaded.
/// </summary>
/// <remarks>
/// When the configured host is Trackdub's persistent host (<c>tools/native/maxine-lipsync-host</c>),
/// one process serves every turn and frames stream through it without intermediate files. Any other
/// host, such as the SDK's LipSyncApp sample, is started once per turn with file arguments. The
/// patched clip is a full-frame video that starts at the turn start and lasts the whole turn, which
/// is what the video recomposer overlays.
/// </remarks>
public sealed class NvidiaMaxineLipSynthesisEngine : ILipSynthesisEngine, IDisposable
{
    public const string ProviderIdValue = "nvidia-maxine-lipsync";
    public const string ModelAliasPrefix = "nvidia-maxine-lipsync";
    public const string ModelIdValue = "nvidia/maxine/nvarlipsync";

    /// <summary>Short alias of the catalog entry; accepts the same language suffixes.</summary>
    public const string CatalogAliasPrefix = "maxine-lipsync";

    /// <summary>Model id of the catalog entry that installs the AR SDK LipSync packages.</summary>
    public const string CatalogModelId = "nvidia/maxine-arsdk-lipsync";

    /// <summary>
    /// True when <paramref name="alias"/> names the Maxine engine: the engine alias
    /// (<c>nvidia-maxine-lipsync[-lang]</c>), the catalog alias (<c>maxine-lipsync[-lang]</c>)
    /// or the catalog model id.
    /// </summary>
    public static bool IsMaxineAlias(string? alias) => MatchedAliasPrefix(alias) is not null;

    /// <summary>
    /// The alias prefix <paramref name="alias"/> starts with, or null when it does not name Maxine.
    /// A prefix only matches on its own or when followed by a <c>-</c> or <c>:</c> separator.
    /// </summary>
    internal static string? MatchedAliasPrefix(string? alias)
    {
        if (string.IsNullOrWhiteSpace(alias))
        {
            return null;
        }
        foreach (string prefix in (ReadOnlySpan<string>)[ModelAliasPrefix, CatalogAliasPrefix, CatalogModelId])
        {
            if (NamesPrefix(alias, prefix))
            {
                return prefix;
            }
        }
        return null;
    }

    private static bool NamesPrefix(string alias, string prefix)
    {
        if (!alias.StartsWith(prefix, StringComparison.OrdinalIgnoreCase))
        {
            return false;
        }

        return alias.Length == prefix.Length || alias[prefix.Length] is '-' or ':';
    }

    /// <summary>
    /// LipSync buffers 14 frames (its NumInitialFrames) before it outputs an animated frame, so
    /// shorter turns would come back unchanged or as flush frames.
    /// </summary>
    internal const int MinimumTurnFrames = 15;

    private static readonly TimeSpan DefaultPerTurnTimeout = TimeSpan.FromMinutes(30);
    private static readonly TimeSpan HostProbeTimeout = TimeSpan.FromSeconds(15);
    private static readonly TimeSpan HandshakeTimeout = TimeSpan.FromSeconds(30);

    /// <summary>
    /// The host keeps a CUDA context while it waits, so it is stopped once lip synthesis has been
    /// idle this long instead of holding GPU memory for the rest of a desktop session.
    /// </summary>
    internal static readonly TimeSpan SessionIdleTimeout = TimeSpan.FromMinutes(2);

    private readonly Func<NvidiaMaxineLipSyncOptions> optionsProvider;
    private readonly IProcessRunner processRunner;
    private readonly PipedProcessLauncher launcher;
    private readonly FfmpegToolResolver toolResolver;
    private readonly string workRoot;
    private readonly ConcurrentDictionary<string, bool> persistentHostSupport = new(StringComparer.OrdinalIgnoreCase);
    private readonly SemaphoreSlim sessionGate = new(1, 1);
    private MaxineLipSyncHostSession? session;
    private string? sessionKey;
    private Timer? idleTimer;
    private bool disposed;

    public NvidiaMaxineLipSynthesisEngine(NvidiaMaxineLipSyncOptions options, string? ffmpegPath = null)
        : this(ConstantOptions(options), new ProcessRunner(), ffmpegPath, workRoot: null)
    {
    }

    /// <summary>
    /// Reads the configuration on every use, so changes made in Settings apply without a restart.
    /// </summary>
    public NvidiaMaxineLipSynthesisEngine(Func<NvidiaMaxineLipSyncOptions> optionsProvider, string? ffmpegPath = null)
        : this(optionsProvider, new ProcessRunner(), ffmpegPath, workRoot: null)
    {
    }

    internal NvidiaMaxineLipSynthesisEngine(
        NvidiaMaxineLipSyncOptions options,
        IProcessRunner processRunner,
        string? ffmpegPath,
        string? workRoot)
        : this(ConstantOptions(options), processRunner, ffmpegPath, workRoot)
    {
    }

    internal NvidiaMaxineLipSynthesisEngine(
        Func<NvidiaMaxineLipSyncOptions> optionsProvider,
        IProcessRunner processRunner,
        string? ffmpegPath,
        string? workRoot,
        PipedProcessLauncher? launcher = null)
    {
        this.optionsProvider = optionsProvider ?? throw new ArgumentNullException(nameof(optionsProvider));
        this.processRunner = processRunner ?? throw new ArgumentNullException(nameof(processRunner));
        this.launcher = launcher ?? PipedProcess.Start;
        toolResolver = new FfmpegToolResolver(ffmpegPath);
        this.workRoot = workRoot ?? Path.Join(Path.GetTempPath(), "trackdub-maxine-lipsync");
    }

    /// <summary>How long Dispose waits for a turn in flight after it has stopped the host.</summary>
    internal TimeSpan DisposeWaitLimit { get; init; } = TimeSpan.FromSeconds(10);

    internal bool IsDisposed => disposed;

    public bool IsAvailable => GetUnavailableReason(optionsProvider()) is null;

    /// <summary>Why the engine cannot run with the current configuration, or null when it can.</summary>
    public string? UnavailableReason => GetUnavailableReason(optionsProvider());

    public bool IsExperimental => false;

    public string ProviderId => ProviderIdValue;

    public string ModelId => ModelIdValue;

    /// <summary>
    /// Null when the host executable, the AR SDK runtime, the LipSync feature and its models are
    /// all present. This checks files only; it does not start the host.
    /// </summary>
    public static string? GetUnavailableReason(NvidiaMaxineLipSyncOptions options)
    {
        if (string.IsNullOrWhiteSpace(options.HostExecutablePath) || !File.Exists(options.HostExecutablePath))
        {
            return $"Maxine LipSync host was not found; set {NvidiaMaxineLipSyncOptions.HostExecutableEnvironmentVariable}.";
        }

        if (string.IsNullOrWhiteSpace(options.ArSdkRoot) || !Directory.Exists(options.ArSdkRoot))
        {
            return $"Maxine AR SDK was not found; set {NvidiaMaxineLipSyncOptions.ArSdkRootEnvironmentVariable}.";
        }

        bool isWindows = OperatingSystem.IsWindows();
        if (!File.Exists(NvidiaMaxineArSdkLayout.CoreLibraryPath(options.ArSdkRoot, isWindows)))
        {
            return $"Maxine AR SDK runtime ({NvidiaMaxineArSdkLayout.CoreLibraryFileName(isWindows)}) is missing from " +
                $"<ArSdkRoot>/{NvidiaMaxineArSdkLayout.LibraryFolderName(options.ArSdkRoot, isWindows)}.";
        }

        if (!Directory.Exists(NvidiaMaxineArSdkLayout.FeatureDirectory(options.ArSdkRoot, "nvarlipsync")))
        {
            return "Maxine LipSync feature is not installed under <ArSdkRoot>/features/nvarlipsync.";
        }

        string? modelDirectory = options.ModelDirectory;
        if (modelDirectory is null || !Directory.Exists(modelDirectory) ||
            !Directory.EnumerateFiles(modelDirectory, "lipsync_fp16_*.trtpkg").Any())
        {
            return $"Maxine LipSync models are missing from <ArSdkRoot>/{NvidiaMaxineArSdkLayout.LibraryFolderName(options.ArSdkRoot, isWindows)}/models.";
        }

        return null;
    }

    public async Task<LipSynthesisResult> SynthesizeTurnAsync(
        LipSynthesisRequest request,
        CancellationToken cancellationToken)
    {
        ArgumentNullException.ThrowIfNull(request);
        cancellationToken.ThrowIfCancellationRequested();
        if (request.ApprovedFaceAnchor is not null)
            return Skipped(request, "Maxine cannot honor an approved face anchor.");

        NvidiaMaxineLipSyncOptions options = optionsProvider();
        string? unavailable = GetUnavailableReason(options);
        if (unavailable is not null)
        {
            return Skipped(request, unavailable);
        }

        if (request.TurnEnd <= request.TurnStart)
        {
            return Skipped(request, "Turn has no duration.");
        }

        string turnDirectory = Path.Join(workRoot, request.SegmentId.ToString("N"));
        Directory.CreateDirectory(turnDirectory);
        string turnVideoPath = Path.Join(turnDirectory, "turn.mp4");
        string turnAudioPath = Path.Join(turnDirectory, "turn-16k.wav");
        string hostOutputPath = Path.Join(turnDirectory, "lipsync.avi");
        // Lives beside the turn directory so the directory can be deleted while the caller still uses the clip.
        string patchedClipPath = Path.Join(workRoot, $"patched-{request.SegmentId:N}-{Guid.NewGuid():N}.mp4");
        bool delivered = false;

        try
        {
            string ffmpegPath = toolResolver.ResolveFfmpegPath();
            double framesPerSecond = await ProbeFrameRateAsync(request.OriginalVideoPath, cancellationToken)
                .ConfigureAwait(false);
            TurnFrameWindow window = TurnFrameWindow.Create(request.TurnStart, request.TurnEnd, framesPerSecond);
            if (window.FrameCount < MinimumTurnFrames)
            {
                return Skipped(request,
                    $"Turn is {window.FrameCount} frames; Maxine LipSync needs at least {MinimumTurnFrames} to animate the mouth.");
            }

            await RunOrThrowAsync(ffmpegPath, BuildTurnAudioArguments(request.DubbedAudioPath, window, turnAudioPath),
                "extract turn audio", options: null, cancellationToken).ConfigureAwait(false);

            NvidiaMaxineLipSyncLanguage language =
                NvidiaMaxineLipSyncLanguages.FromModelAlias(request.PreferredModelAlias) ?? options.DefaultLanguage;
            if (await SupportsPersistentHostAsync(options, cancellationToken).ConfigureAwait(false))
            {
                LipSynthesisResult streamed = await SynthesizeWithPersistentHostAsync(
                        request, options, ffmpegPath, window, language, turnAudioPath, patchedClipPath, cancellationToken)
                    .ConfigureAwait(false);
                delivered = streamed.Status == LipSynthesisEngineStatus.Synthesized;
                return streamed;
            }

            await RunOrThrowAsync(ffmpegPath, BuildTurnVideoArguments(request.OriginalVideoPath, window, turnVideoPath),
                "extract turn video", options: null, cancellationToken).ConfigureAwait(false);
            await RunOrThrowAsync(
                    options.HostExecutablePath!,
                    BuildHostArguments(options.ModelDirectory!, turnVideoPath, turnAudioPath, hostOutputPath, language),
                    "Maxine LipSync",
                    new ProcessRunOptions(
                        Timeout: options.PerTurnTimeout ?? DefaultPerTurnTimeout,
                        EnvironmentVariables: BuildHostEnvironment(options)),
                    cancellationToken)
                .ConfigureAwait(false);

            if (!File.Exists(hostOutputPath))
            {
                return Failed(request, "Maxine LipSync finished without writing its output video.");
            }

            await RunOrThrowAsync(ffmpegPath, BuildPatchedClipArguments(hostOutputPath, window, patchedClipPath),
                "encode patched clip", options: null, cancellationToken).ConfigureAwait(false);

            delivered = true;
            return Synthesized(request, patchedClipPath);
        }
        catch (OperationCanceledException)
        {
            throw;
        }
        catch (Exception ex) when (ex is InvalidOperationException or IOException or ProcessRunnerTimeoutException
                                       or FileNotFoundException or UnauthorizedAccessException
                                       or System.ComponentModel.Win32Exception)
        {
            return Failed(request, ex.Message);
        }
        finally
        {
            TryDeleteDirectory(turnDirectory);
            if (!delivered)
            {
                TryDelete(patchedClipPath);
            }
        }
    }

    public void Dispose()
    {
        if (disposed)
        {
            return;
        }

        disposed = true;

        // A turn in flight holds the gate for as long as the host takes. Stop the host first so that turn
        // fails fast and releases it, instead of shutdown waiting for the per-turn timeout.
        Volatile.Read(ref session)?.Abort();
        if (!sessionGate.Wait(DisposeWaitLimit))
        {
            // The host is already killed, so nothing is left running; the in-flight turn cleans up its own state.
            return;
        }

        try
        {
            idleTimer?.Dispose();
            DropSession();
        }
        finally
        {
            sessionGate.Release();
        }
    }

    /// <summary>
    /// Asks the host for its protocol handshake once per executable. The persistent host prints it
    /// and exits; LipSyncApp rejects the unknown flag and exits within a second. The missing input
    /// paths keep any host from falling back to a camera.
    /// </summary>
    private async Task<bool> SupportsPersistentHostAsync(
        NvidiaMaxineLipSyncOptions options,
        CancellationToken cancellationToken)
    {
        string hostPath = Path.GetFullPath(options.HostExecutablePath!);
        string cacheKey = $"{hostPath}|{File.GetLastWriteTimeUtc(hostPath).Ticks}";
        if (persistentHostSupport.TryGetValue(cacheKey, out bool supported))
        {
            return supported;
        }

        string missing = Path.Join(workRoot, "probe-missing");
        try
        {
            ProcessResult result = await processRunner.RunAsync(
                    hostPath,
                    ["--protocol", $"--in_video={missing}.mp4", $"--in_audio={missing}.wav"],
                    cancellationToken,
                    new ProcessRunOptions(Timeout: HostProbeTimeout, EnvironmentVariables: BuildHostEnvironment(options)))
                .ConfigureAwait(false);
            supported = IsHandshake(result.StandardOutput);
        }
        catch (ProcessRunnerTimeoutException)
        {
            supported = false;
        }

        persistentHostSupport[cacheKey] = supported;
        return supported;
    }

    internal static bool IsHandshake(string standardOutput) =>
        standardOutput.Split('\n', StringSplitOptions.TrimEntries).FirstOrDefault() == MaxineLipSyncHostSession.Handshake;

    private async Task<LipSynthesisResult> SynthesizeWithPersistentHostAsync(
        LipSynthesisRequest request,
        NvidiaMaxineLipSyncOptions options,
        string ffmpegPath,
        TurnFrameWindow window,
        NvidiaMaxineLipSyncLanguage language,
        string turnAudioPath,
        string patchedClipPath,
        CancellationToken cancellationToken)
    {
        (int width, int height) = await ProbeFrameSizeAsync(request.OriginalVideoPath, cancellationToken).ConfigureAwait(false);
        if (width > MaxineLipSyncHostJob.MaxDimension || height > MaxineLipSyncHostJob.MaxDimension)
        {
            return Failed(request,
                $"Video is {width}x{height}; Maxine LipSync accepts up to {MaxineLipSyncHostJob.MaxDimension} pixels per side.");
        }

        var job = new MaxineLipSyncHostJob(
            width, height, window.FramesPerSecond, language, checked((int)window.FrameCount), Path.GetFullPath(turnAudioPath));

        await sessionGate.WaitAsync(cancellationToken).ConfigureAwait(false);
        try
        {
            ObjectDisposedException.ThrowIf(disposed, this);
            MaxineLipSyncHostSession hostSession = await GetSessionAsync(options, cancellationToken).ConfigureAwait(false);
            using IPipedProcess decoder = launcher(
                ffmpegPath, BuildFrameDecodeArguments(request.OriginalVideoPath, window), null, false, true);
            using IPipedProcess encoder = launcher(
                ffmpegPath, BuildFrameEncodeArguments(width, height, window, patchedClipPath), null, true, false);
            using var timeout = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken);
            timeout.CancelAfter(options.PerTurnTimeout ?? DefaultPerTurnTimeout);

            MaxineLipSyncHostReply reply;
            try
            {
                reply = await hostSession.RunAsync(job, decoder.Output, encoder.Input, timeout.Token).ConfigureAwait(false);
            }
            catch (OperationCanceledException) when (!cancellationToken.IsCancellationRequested)
            {
                DropSession();
                return Failed(request, "Maxine LipSync exceeded the per-turn timeout.");
            }
            catch (OperationCanceledException)
            {
                DropSession();
                throw;
            }
            catch (MaxineLipSyncHostProtocolException ex)
            {
                DropSession();
                string decoderError = decoder.ErrorTail;
                return Failed(request, decoderError.Length == 0 ? ex.Message : $"{ex.Message} Decoder: {Trim(decoderError)}");
            }

            await encoder.Input.DisposeAsync().ConfigureAwait(false);
            int encoderExit = await encoder.WaitForExitAsync(cancellationToken).ConfigureAwait(false);
            int? decoderExit = await WaitForDecoderAsync(decoder, cancellationToken).ConfigureAwait(false);
            if (!reply.Succeeded)
            {
                return Failed(request, $"Maxine LipSync failed: {reply.Message}");
            }

            if (decoderExit is not (null or 0))
            {
                // The session pads a crashed decode with its last frame, so it would otherwise pass as a clip.
                return Failed(request, $"decode turn video failed with exit code {decoderExit}: {Trim(decoder.ErrorTail)}");
            }

            if (encoderExit != 0 || !File.Exists(patchedClipPath))
            {
                return Failed(request, $"encode patched clip failed with exit code {encoderExit}: {Trim(encoder.ErrorTail)}");
            }

            return Synthesized(request, patchedClipPath);
        }
        finally
        {
            try
            {
                if (disposed)
                {
                    // Dispose may have timed out, or snapshotted a null session, before this turn started its host.
                    DropSession();
                }
                else
                {
                    ScheduleIdleShutdown();
                }
            }
            finally
            {
                sessionGate.Release();
            }
        }
    }

    /// <summary>The decoder's exit code, or null when it was still running after the grace period and was stopped.</summary>
    private static async Task<int?> WaitForDecoderAsync(IPipedProcess decoder, CancellationToken cancellationToken)
    {
        using var grace = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken);
        grace.CancelAfter(TimeSpan.FromSeconds(10));
        try
        {
            return await decoder.WaitForExitAsync(grace.Token).ConfigureAwait(false);
        }
        catch (OperationCanceledException) when (!cancellationToken.IsCancellationRequested)
        {
            decoder.Kill();
            return null;
        }
    }

    private void ScheduleIdleShutdown()
    {
        if (disposed || session is null)
        {
            return;
        }

        idleTimer ??= new Timer(_ => StopIdleSession(), null, Timeout.InfiniteTimeSpan, Timeout.InfiniteTimeSpan);
        idleTimer.Change(SessionIdleTimeout, Timeout.InfiniteTimeSpan);
    }

    private void StopIdleSession()
    {
        // A turn in progress reschedules the shutdown when it finishes.
        if (!sessionGate.Wait(0))
        {
            return;
        }

        try
        {
            if (!disposed)
            {
                DropSession();
            }
        }
        finally
        {
            sessionGate.Release();
        }
    }

    /// <summary>Starts the persistent host, or reuses it while the host path and models are unchanged.</summary>
    private async Task<MaxineLipSyncHostSession> GetSessionAsync(
        NvidiaMaxineLipSyncOptions options,
        CancellationToken cancellationToken)
    {
        string key = $"{Path.GetFullPath(options.HostExecutablePath!)}|{options.ModelDirectory}";
        if (session is { IsAlive: true } && sessionKey == key)
        {
            return session;
        }

        DropSession();
        IPipedProcess process = launcher(
            options.HostExecutablePath!, [$"--model_path={options.ModelDirectory}"], BuildHostEnvironment(options), true, true);
        session = await MaxineLipSyncHostSession.ConnectAsync(process, HandshakeTimeout, cancellationToken).ConfigureAwait(false)
            ?? throw new InvalidOperationException("The Maxine LipSync host did not start (no handshake).");
        sessionKey = key;
        return session;
    }

    private void DropSession()
    {
        session?.Dispose();
        session = null;
        sessionKey = null;
    }

    private async Task<(int Width, int Height)> ProbeFrameSizeAsync(string videoPath, CancellationToken cancellationToken)
    {
        ProcessResult result = await processRunner.RunAsync(
            toolResolver.ResolveFfprobePath(),
            [
                "-v", "error",
                "-select_streams", "v:0",
                "-show_entries", "stream=width,height:stream_side_data=rotation",
                "-of", "default=noprint_wrappers=1",
                Path.GetFullPath(videoPath),
            ],
            cancellationToken).ConfigureAwait(false);
        if (result.ExitCode != 0)
        {
            throw new InvalidOperationException($"ffprobe failed on the source video: {Trim(result.StandardError)}");
        }

        return ParseDisplayFrameSize(result.StandardOutput)
            ?? throw new InvalidOperationException("Could not read the source video frame size.");
    }

    /// <summary>
    /// Frame size as FFmpeg decodes it. FFmpeg applies rotation metadata, so a quarter turn swaps the
    /// stored width and height.
    /// </summary>
    internal static (int Width, int Height)? ParseDisplayFrameSize(string ffprobeOutput)
    {
        int? width = null, height = null;
        double rotation = 0;
        foreach (string line in ffprobeOutput.Split('\n', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries))
        {
            int separator = line.IndexOf('=');
            if (separator <= 0)
            {
                continue;
            }

            string key = line[..separator];
            string value = line[(separator + 1)..];
            if (key == "width" && int.TryParse(value, NumberStyles.Integer, CultureInfo.InvariantCulture, out int w) && w > 0)
            {
                width ??= w;
            }
            else if (key == "height" && int.TryParse(value, NumberStyles.Integer, CultureInfo.InvariantCulture, out int h) && h > 0)
            {
                height ??= h;
            }
            else if (key == "rotation" && double.TryParse(value, NumberStyles.Float, CultureInfo.InvariantCulture, out double r))
            {
                rotation = r;
            }
        }

        if (width is null || height is null)
        {
            return null;
        }

        bool quarterTurn = Math.Abs((int)Math.Round(rotation / 90.0)) % 2 == 1;
        return quarterTurn ? (height.Value, width.Value) : (width.Value, height.Value);
    }

    internal static IReadOnlyList<string> BuildFrameDecodeArguments(string sourceVideoPath, TurnFrameWindow window) =>
    [
        // stdin is not redirected, so keep FFmpeg from reading keystrokes from the console.
        "-nostdin", "-hide_banner", "-loglevel", "error",
        "-ss", FormatSeconds(window.StartSeconds),
        "-i", Path.GetFullPath(sourceVideoPath),
        "-frames:v", window.FrameCount.ToString(CultureInfo.InvariantCulture),
        "-an",
        "-vf", $"fps={FormatSeconds(window.FramesPerSecond)}",
        "-f", "rawvideo", "-pix_fmt", "bgr24",
        "-",
    ];

    internal static IReadOnlyList<string> BuildFrameEncodeArguments(
        int width,
        int height,
        TurnFrameWindow window,
        string outputPath) =>
    [
        "-y", "-hide_banner", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "bgr24",
        "-s", string.Create(CultureInfo.InvariantCulture, $"{width}x{height}"),
        "-r", FormatSeconds(window.FramesPerSecond),
        "-i", "-",
        "-frames:v", window.FrameCount.ToString(CultureInfo.InvariantCulture),
        "-an",
        "-c:v", "libx264", "-crf", "12", "-preset", "veryfast", "-pix_fmt", "yuv420p",
        Path.GetFullPath(outputPath),
    ];

    internal static IReadOnlyList<string> BuildTurnVideoArguments(
        string sourceVideoPath,
        TurnFrameWindow window,
        string outputPath) =>
    [
        "-y", "-hide_banner", "-loglevel", "error",
        "-ss", FormatSeconds(window.StartSeconds),
        "-i", Path.GetFullPath(sourceVideoPath),
        "-frames:v", window.FrameCount.ToString(CultureInfo.InvariantCulture),
        "-an",
        "-vf", $"fps={FormatSeconds(window.FramesPerSecond)}",
        "-c:v", "libx264", "-crf", "10", "-preset", "veryfast", "-pix_fmt", "yuv420p",
        Path.GetFullPath(outputPath),
    ];

    internal static IReadOnlyList<string> BuildTurnAudioArguments(
        string dubbedAudioPath,
        TurnFrameWindow window,
        string outputPath) =>
    [
        "-y", "-hide_banner", "-loglevel", "error",
        "-ss", FormatSeconds(window.StartSeconds),
        "-t", FormatSeconds(window.DurationSeconds),
        "-i", Path.GetFullPath(dubbedAudioPath),
        "-vn",
        // The host reads plain 16 kHz mono PCM WAV only (no WAVE_FORMAT_EXTENSIBLE).
        "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le",
        "-af", "apad",
        "-t", FormatSeconds(window.DurationSeconds),
        Path.GetFullPath(outputPath),
    ];

    internal static IReadOnlyList<string> BuildHostArguments(
        string modelDirectory,
        string turnVideoPath,
        string turnAudioPath,
        string outputPath,
        NvidiaMaxineLipSyncLanguage language) =>
    [
        $"--model_path={modelDirectory}",
        $"--in_video={Path.GetFullPath(turnVideoPath)}",
        $"--in_audio={Path.GetFullPath(turnAudioPath)}",
        $"--out={Path.GetFullPath(outputPath)}",
        // MJPG uses OpenCV's built-in AVI writer, so no OpenCV FFmpeg plugin DLL is needed.
        "--codec=MJPG",
        $"--language={((int)language).ToString(CultureInfo.InvariantCulture)}",
    ];

    internal static IReadOnlyList<string> BuildPatchedClipArguments(
        string hostOutputPath,
        TurnFrameWindow window,
        string outputPath) =>
    [
        "-y", "-hide_banner", "-loglevel", "error",
        "-i", Path.GetFullPath(hostOutputPath),
        // Pad by repeating the last frame in case the host returns fewer frames than the turn, then
        // cut to the exact count so the overlay never runs past the turn.
        "-vf", $"tpad=stop_mode=clone:stop=-1,fps={FormatSeconds(window.FramesPerSecond)}",
        "-frames:v", window.FrameCount.ToString(CultureInfo.InvariantCulture),
        "-an",
        "-c:v", "libx264", "-crf", "12", "-preset", "veryfast", "-pix_fmt", "yuv420p",
        Path.GetFullPath(outputPath),
    ];

    internal static IReadOnlyDictionary<string, string> BuildHostEnvironment(NvidiaMaxineLipSyncOptions options)
        => BuildHostEnvironment(options, OperatingSystem.IsWindows(), Environment.GetEnvironmentVariable);

    /// <summary>
    /// PATH always leads with the host folder and the SDK's native library folders. On Linux the
    /// dynamic loader reads LD_LIBRARY_PATH instead of PATH, so the same folders lead it too.
    /// </summary>
    internal static IReadOnlyDictionary<string, string> BuildHostEnvironment(
        NvidiaMaxineLipSyncOptions options,
        bool isWindows,
        Func<string, string?> getEnvironmentVariable)
    {
        string sdkRoot = Path.GetFullPath(options.ArSdkRoot!);
        IReadOnlyList<string> libraryDirectories = NvidiaMaxineArSdkLayout.NativeLibraryDirectories(sdkRoot, isWindows);
        var searchPath = new List<string> { Path.GetDirectoryName(Path.GetFullPath(options.HostExecutablePath!))! };
        searchPath.AddRange(libraryDirectories);
        var environment = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase)
        {
            ["PATH"] = JoinSearchPath(searchPath, getEnvironmentVariable("PATH")),
            // Load the SDK from the directories above instead of Program Files.
            ["NV_AR_SDK_PATH"] = "USE_APP_PATH",
        };
        if (!isWindows)
        {
            environment["LD_LIBRARY_PATH"] = JoinSearchPath(libraryDirectories, getEnvironmentVariable("LD_LIBRARY_PATH"));
        }

        return environment;
    }

    private static string JoinSearchPath(IEnumerable<string> leading, string? existing) =>
        string.Join(Path.PathSeparator, string.IsNullOrEmpty(existing) ? leading : leading.Append(existing));

    private async Task<double> ProbeFrameRateAsync(string videoPath, CancellationToken cancellationToken)
    {
        string ffprobePath = toolResolver.ResolveFfprobePath();
        ProcessResult result = await processRunner.RunAsync(
            ffprobePath,
            [
                "-v", "error",
                "-select_streams", "v:0",
                "-show_entries", "stream=avg_frame_rate,r_frame_rate",
                "-of", "default=noprint_wrappers=1:nokey=1",
                Path.GetFullPath(videoPath),
            ],
            cancellationToken).ConfigureAwait(false);
        if (result.ExitCode != 0)
        {
            throw new InvalidOperationException($"ffprobe failed on the source video: {Trim(result.StandardError)}");
        }

        return ParseFrameRate(result.StandardOutput)
            ?? throw new InvalidOperationException("Could not read the source video frame rate.");
    }

    internal static double? ParseFrameRate(string ffprobeOutput)
    {
        foreach (string[] parts in ffprobeOutput
                     .Split('\n', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries)
                     .Select(line => line.Split('/')))
        {
            if (parts.Length == 2 &&
                double.TryParse(parts[0], NumberStyles.Float, CultureInfo.InvariantCulture, out double numerator) &&
                double.TryParse(parts[1], NumberStyles.Float, CultureInfo.InvariantCulture, out double denominator) &&
                numerator > 0 && denominator > 0)
            {
                return numerator / denominator;
            }
        }

        return null;
    }

    private async Task RunOrThrowAsync(
        string executablePath,
        IReadOnlyList<string> arguments,
        string step,
        ProcessRunOptions? options,
        CancellationToken cancellationToken)
    {
        ProcessResult result = await processRunner.RunAsync(executablePath, arguments, cancellationToken, options)
            .ConfigureAwait(false);
        if (result.ExitCode != 0)
        {
            string detail = Trim(string.IsNullOrWhiteSpace(result.StandardError) ? result.StandardOutput : result.StandardError);
            throw new InvalidOperationException($"{step} failed with exit code {result.ExitCode}: {detail}");
        }
    }

    private static Func<NvidiaMaxineLipSyncOptions> ConstantOptions(NvidiaMaxineLipSyncOptions options)
    {
        ArgumentNullException.ThrowIfNull(options);
        return () => options;
    }

    private static string FormatSeconds(double value) => value.ToString("0.######", CultureInfo.InvariantCulture);

    private static string Trim(string text)
    {
        string trimmed = text.Trim();
        return trimmed.Length <= 500 ? trimmed : trimmed[^500..];
    }

    private static bool TryDelete(string path)
    {
        try
        {
            File.Delete(path);
            return true;
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
        {
            return false;
        }
    }

    private static bool TryDeleteDirectory(string path)
    {
        try
        {
            Directory.Delete(path, recursive: true);
            return true;
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
        {
            return false;
        }
    }

    private LipSynthesisResult Synthesized(LipSynthesisRequest request, string patchedClipPath) =>
        new(request.SegmentId, LipSynthesisEngineStatus.Synthesized, patchedClipPath, null, null, ProviderId, ModelId);

    private LipSynthesisResult Skipped(LipSynthesisRequest request, string reason) =>
        new(request.SegmentId, LipSynthesisEngineStatus.Skipped, null, reason, null, ProviderId, ModelId);

    private LipSynthesisResult Failed(LipSynthesisRequest request, string reason) =>
        new(request.SegmentId, LipSynthesisEngineStatus.Failed, null, null, reason, ProviderId, ModelId);
}

/// <summary>A speaker turn snapped to whole video frames.</summary>
internal readonly record struct TurnFrameWindow(long StartFrame, long FrameCount, double FramesPerSecond)
{
    public double StartSeconds => StartFrame / FramesPerSecond;

    public double DurationSeconds => FrameCount / FramesPerSecond;

    public static TurnFrameWindow Create(TimeSpan start, TimeSpan end, double framesPerSecond)
    {
        if (framesPerSecond <= 0 || double.IsNaN(framesPerSecond) || double.IsInfinity(framesPerSecond))
        {
            throw new ArgumentOutOfRangeException(nameof(framesPerSecond), "Frame rate must be positive.");
        }

        long startFrame = (long)Math.Round(start.TotalSeconds * framesPerSecond, MidpointRounding.AwayFromZero);
        long endFrame = (long)Math.Round(end.TotalSeconds * framesPerSecond, MidpointRounding.AwayFromZero);
        return new TurnFrameWindow(Math.Max(0, startFrame), Math.Max(0, endFrame - Math.Max(0, startFrame)), framesPerSecond);
    }
}
