using System.Runtime.InteropServices;
using Trackdub.Inference.Ggml.Vulkan;

namespace Trackdub.Inference.Ggml.Whisper;

internal sealed class WhisperCppNativeSession : IWhisperCppSession
{
    private readonly WhisperCppNative native;
    private readonly object gate = new();
    private nint context;
    private bool disposed;

    private WhisperCppNativeSession(WhisperCppNative native, nint context, VulkanDeviceChoice device)
    {
        this.native = native;
        this.context = context;
        DeviceIndex = device.Index;
        DeviceDescription = device.ExpectedName ?? $"Vulkan device {device.Index}";
    }

    public string LibraryVersion => native.Version;

    public string DeviceDescription { get; }

    public int DeviceIndex { get; }

    private static readonly object InitializationLogGate = new();
    private static readonly WhisperCppNative.LogCallback InitializationLogCallback = CaptureInitializationLog;
    private static readonly nint InitializationLogCallbackPointer = Marshal.GetFunctionPointerForDelegate(InitializationLogCallback);
    private static volatile List<string>? initializationLogTarget;

    private static void CaptureInitializationLog(int level, nint text, nint userData)
    {
        string message = WhisperCppNative.Text(text).Trim();
        List<string>? target = initializationLogTarget;
        if (message.Length != 0 && target is not null)
        {
            lock (target)
            {
                target.Add(message);
            }
        }
    }

    private static nint InitializeContext(
        WhisperCppNative native,
        string modelPath,
        WhisperCppNative.WhisperContextParams parameters,
        List<string> initializationLog)
    {
        // whisper.cpp's log callback is process-global. Serialize initialization in this process so the
        // short capture cannot mix with another context, then restore stderr logging before transcribing.
        lock (InitializationLogGate)
        {
            try
            {
                initializationLogTarget = initializationLog;
                native.LogSet(InitializationLogCallbackPointer, 0);
                return native.InitFromFileWithParams(modelPath, parameters);
            }
            finally
            {
                initializationLogTarget = null;
                native.LogSet(0, 0);
            }
        }
    }

    internal static string? ReadGpuBackendName(IReadOnlyList<string> initializationLog)
    {
        const string marker = "whisper_backend_init_gpu: using ";
        foreach (string line in initializationLog)
        {
            int markerIndex = line.IndexOf(marker, StringComparison.Ordinal);
            if (markerIndex >= 0)
            {
                int nameStart = markerIndex + marker.Length;
                int backendEnd = line.IndexOf(" backend", nameStart, StringComparison.Ordinal);
                return backendEnd > nameStart ? line[nameStart..backendEnd] : line[nameStart..];
            }
        }

        return null;
    }


    internal static bool IsVulkanBackendName(string? backendName, int expectedDeviceIndex) =>
        string.Equals(backendName, $"Vulkan{expectedDeviceIndex}", StringComparison.OrdinalIgnoreCase);

    internal static bool HasGpuBackendInitializationFailure(IReadOnlyList<string> initializationLog) =>
        initializationLog.Any(static line =>
            line.Contains("whisper_backend_init_gpu: failed to initialize", StringComparison.OrdinalIgnoreCase));

    private static string DescribeInitializationLog(IReadOnlyList<string> initializationLog) =>
        initializationLog.Count == 0
            ? "The library produced no initialization diagnostics."
            : "Initialization diagnostics: " + string.Join(' ', initializationLog.Take(8));

    public static WhisperCppNativeSession Open(
        WhisperCppNative native,
        string modelPath,
        VulkanDeviceChoice device)
    {
        WhisperCppNative.WhisperContextParams parameters = native.CreateContextParams();
        parameters.UseGpu = true;
        parameters.GpuDevice = device.Index;

        List<string> initializationLog = [];
        nint context = InitializeContext(native, modelPath, parameters, initializationLog);
        if (context == 0)
        {
            throw new InvalidOperationException(
                $"whisper.cpp {native.Version} could not load '{modelPath}' on Vulkan device {device.Index}. " +
                "Use a whisper.cpp v1.9.6 Vulkan build and an unmodified ggml-whisper model file. " +
                DescribeInitializationLog(initializationLog));
        }

        string? gpuBackendName = ReadGpuBackendName(initializationLog);
        bool initializationFailed = HasGpuBackendInitializationFailure(initializationLog);
        if (initializationFailed || !IsVulkanBackendName(gpuBackendName, device.Index))
        {
            native.Free(context);
            string observed = initializationFailed
                ? $"an initialization failure for '{gpuBackendName ?? $"Vulkan{device.Index}"}'"
                : gpuBackendName is null
                    ? "no GPU backend initialization marker"
                    : gpuBackendName.StartsWith("Vulkan", StringComparison.OrdinalIgnoreCase)
                        ? $"Vulkan backend '{gpuBackendName}' instead of the selected 'Vulkan{device.Index}'"
                        : $"non-Vulkan backend '{gpuBackendName}'";
            throw new InvalidOperationException(
                $"whisper.cpp {native.Version} did not initialize Vulkan device {device.Index} ({observed}); refusing to run the " +
                "GPU-selected lane on its silent CPU fallback, a non-Vulkan backend, or the wrong Vulkan GPU. " +
                $"If this driver numbers devices differently, set {WhisperCppRuntime.DeviceOverrideVariable} to the ggml number for the planned GPU. " +
                DescribeInitializationLog(initializationLog));
        }

        return new WhisperCppNativeSession(
            native,
            context,
            device with
            {
                ExpectedName = device.ExpectedName is null
                    ? gpuBackendName
                    : $"{device.ExpectedName} ({gpuBackendName})",
            });
    }

    public WhisperCppTranscript Transcribe(
        float[] mono16K,
        WhisperCppOptions options,
        CancellationToken cancellationToken)
    {
        ArgumentNullException.ThrowIfNull(mono16K);
        ArgumentNullException.ThrowIfNull(options);

        lock (gate)
        {
            ObjectDisposedException.ThrowIf(disposed, this);
            cancellationToken.ThrowIfCancellationRequested();
            string? transcriptionLanguage = RequireTranscriptionLanguage(options.Language, language => native.LangId(language));
            if (mono16K.Length == 0)
            {
                return new WhisperCppTranscript(transcriptionLanguage, []);
            }

            WhisperCppNative.WhisperFullParams parameters = native.CreateFullParams();
            parameters.Threads = Math.Max(1, options.Threads);
            parameters.Translate = options.TranslateToEnglish;
            parameters.NoContext = true;
            parameters.PrintProgress = false;
            parameters.PrintRealtime = false;
            parameters.PrintTimestamps = false;
            // Token probabilities are populated independently of the experimental token-timestamp pass. Leave that
            // pass off because Trackdub conservatively interpolates word times inside segment spans instead.
            parameters.TokenTimestamps = false;

            nint language = 0;
            WhisperCppNative.AbortCallback abort = _ => cancellationToken.IsCancellationRequested;
            parameters.AbortCallback = Marshal.GetFunctionPointerForDelegate(abort);
            try
            {
                // In whisper.cpp detect_language=true is a probe-only mode that returns before decoding.
                // A null/"auto" language performs detection and then continues into transcription.
                if (transcriptionLanguage is null)
                {
                    // The native defaults point at "en"; auto-detection requires explicitly clearing the copied pointer.
                    parameters.Language = 0;
                }
                else
                {
                    language = Marshal.StringToCoTaskMemUTF8(transcriptionLanguage);
                    parameters.Language = language;
                }

                int status = native.Full(context, parameters, mono16K, mono16K.Length);
                cancellationToken.ThrowIfCancellationRequested();
                if (status != 0)
                {
                    throw new InvalidOperationException($"whisper.cpp transcription failed with status {status}.");
                }

                return ReadTranscript(options.Language);
            }
            finally
            {
                if (language != 0)
                {
                    Marshal.FreeCoTaskMem(language);
                }

                GC.KeepAlive(abort);
            }
        }
    }

    public void Dispose()
    {
        lock (gate)
        {
            if (context != 0)
            {
                native.Free(context);
                context = 0;
            }

            disposed = true;
        }
    }

    private WhisperCppTranscript ReadTranscript(string? requestedLanguage)
    {
        string? language = ReadLanguage() ?? NormalizeLanguage(requestedLanguage);
        int segmentCount = native.FullNSegments(context);
        int endOfTranscriptToken = native.TokenEot(context);
        List<WhisperCppSegment> segments = new(segmentCount);

        for (int segmentIndex = 0; segmentIndex < segmentCount; segmentIndex++)
        {
            int tokenCount = native.FullNTokens(context, segmentIndex);
            List<WhisperCppToken> tokens = new(tokenCount);
            for (int tokenIndex = 0; tokenIndex < tokenCount; tokenIndex++)
            {
                int id = native.FullGetTokenId(context, segmentIndex, tokenIndex);
                if (id >= endOfTranscriptToken)
                {
                    continue;
                }

                tokens.Add(new WhisperCppToken(
                    WhisperCppNative.Text(native.FullGetTokenText(context, segmentIndex, tokenIndex)),
                    native.FullGetTokenP(context, segmentIndex, tokenIndex)));
            }

            segments.Add(new WhisperCppSegment(
                native.FullGetSegmentT0(context, segmentIndex),
                native.FullGetSegmentT1(context, segmentIndex),
                WhisperCppNative.Text(native.FullGetSegmentText(context, segmentIndex)),
                tokens));
        }

        return new WhisperCppTranscript(language, segments);
    }

    private string? ReadLanguage()
    {
        int id = native.FullLangId(context);
        if (id < 0)
        {
            return null;
        }

        return NormalizeLanguage(WhisperCppNative.Text(native.LangStr(id)));
    }

    internal static string? RequireTranscriptionLanguage(string? language, Func<string, int> languageId)
    {
        ArgumentNullException.ThrowIfNull(languageId);
        if (string.IsNullOrWhiteSpace(language) || string.Equals(language.Trim(), "auto", StringComparison.OrdinalIgnoreCase))
        {
            return null;
        }

        string? normalized = NormalizeTranscriptionLanguage(language);
        if (normalized is null || languageId(normalized) < 0)
        {
            throw new ArgumentException(
                $"whisper.cpp source language '{language}' is not supported. Use 'auto' or a language supported by whisper.cpp.",
                nameof(language));
        }

        return normalized;
    }

    internal static string? NormalizeTranscriptionLanguage(string? language)
    {
        if (string.IsNullOrWhiteSpace(language) || string.Equals(language, "auto", StringComparison.OrdinalIgnoreCase))
        {
            return null;
        }

        string normalized = language.Trim().ToLowerInvariant().Replace('_', '-');
        int separatorIndex = normalized.IndexOf('-', StringComparison.Ordinal);
        if (separatorIndex > 0)
        {
            normalized = normalized[..separatorIndex];
        }

        if (string.Equals(normalized, "auto", StringComparison.Ordinal))
        {
            return null;
        }

        return normalized.Length is >= 2 and <= 32 &&
               normalized.All(static character => (character is >= 'a' and <= 'z') || character == ' ')
            ? normalized
            : null;
    }

    private static string? NormalizeLanguage(string? language) =>
        NormalizeTranscriptionLanguage(language);
}
