using System.Collections.Concurrent;
using System.Runtime.InteropServices;
using Trackdub.Inference.Ggml.Runtime;

namespace Trackdub.Inference.Ggml.Whisper;

/// <summary>
/// The whisper.cpp v1.9.6 C API surface Trackdub uses, bound from an explicit library path. The large parameter
/// structs are version-sensitive, so the binding refuses any other upstream version instead of risking ABI drift.
/// </summary>
internal sealed class WhisperCppNative
{
    internal const string RequiredVersion = "1.9.6";

    // A usable library is kept for the life of the process: ggml's backends hold global state that is not safe to unload.
    private static readonly ConcurrentDictionary<string, Lazy<WhisperCppNative>> Loaded = new(StringComparer.Ordinal);

    private WhisperCppNative(nint library, string libraryPath)
    {
        Version = Text(Export<TextFunction>(library, "whisper_version")());
        if (!IsSupportedVersion(Version))
        {
            throw new NotSupportedException(
                $"whisper.cpp library '{libraryPath}' reports version '{Version}'; upstream version {RequiredVersion} " +
                "is required because its public parameter structs are bound by exact layout.");
        }

        ContextDefaultParamsByRef = Export<ContextDefaultParamsByRefFunction>(library, "whisper_context_default_params_by_ref");
        FreeContextParams = Export<FreeContextParamsFunction>(library, "whisper_free_context_params");
        FullDefaultParamsByRef = Export<FullDefaultParamsByRefFunction>(library, "whisper_full_default_params_by_ref");
        FreeParams = Export<FreeParamsFunction>(library, "whisper_free_params");
        InitFromFileWithParams = Export<InitFromFileWithParamsFunction>(library, "whisper_init_from_file_with_params");
        LogSet = Export<LogSetFunction>(library, "whisper_log_set");
        Free = Export<FreeFunction>(library, "whisper_free");
        Full = Export<FullFunction>(library, "whisper_full");
        FullNSegments = Export<CountFunction>(library, "whisper_full_n_segments");
        FullLangId = Export<CountFunction>(library, "whisper_full_lang_id");
        LangStr = Export<IndexedTextFunction>(library, "whisper_lang_str");
        LangId = Export<LangIdFunction>(library, "whisper_lang_id");
        FullGetSegmentT0 = Export<SegmentLongFunction>(library, "whisper_full_get_segment_t0");
        FullGetSegmentT1 = Export<SegmentLongFunction>(library, "whisper_full_get_segment_t1");
        FullGetSegmentText = Export<SegmentTextFunction>(library, "whisper_full_get_segment_text");
        FullNTokens = Export<SegmentCountFunction>(library, "whisper_full_n_tokens");
        FullGetTokenId = Export<TokenIntFunction>(library, "whisper_full_get_token_id");
        FullGetTokenText = Export<TokenTextFunction>(library, "whisper_full_get_token_text");
        FullGetTokenT0 = Export<TokenLongFunction>(library, "whisper_full_get_token_t0");
        FullGetTokenT1 = Export<TokenLongFunction>(library, "whisper_full_get_token_t1");
        FullGetTokenP = Export<TokenFloatFunction>(library, "whisper_full_get_token_p");
        TokenEot = Export<CountFunction>(library, "whisper_token_eot");
    }

    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    private delegate nint TextFunction();

    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    internal delegate nint ContextDefaultParamsByRefFunction();

    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    internal delegate void FreeContextParamsFunction(nint parameters);

    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    internal delegate nint FullDefaultParamsByRefFunction(WhisperSamplingStrategy strategy);

    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    internal delegate void FreeParamsFunction(nint parameters);

    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    internal delegate void LogSetFunction(nint callback, nint userData);

    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    internal delegate void LogCallback(int level, nint text, nint userData);

    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    internal delegate nint InitFromFileWithParamsFunction(
        [MarshalAs(UnmanagedType.LPUTF8Str)] string modelPath,
        WhisperContextParams parameters);

    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    internal delegate void FreeFunction(nint handle);

    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    internal delegate int FullFunction(nint context, WhisperFullParams parameters, [In] float[] samples, int sampleCount);

    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    internal delegate int CountFunction(nint context);

    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    internal delegate nint IndexedTextFunction(int id);

    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    internal delegate int LangIdFunction([MarshalAs(UnmanagedType.LPUTF8Str)] string language);

    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    internal delegate long SegmentLongFunction(nint context, int segment);

    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    internal delegate nint SegmentTextFunction(nint context, int segment);

    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    internal delegate int SegmentCountFunction(nint context, int segment);

    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    internal delegate int TokenIntFunction(nint context, int segment, int token);

    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    internal delegate nint TokenTextFunction(nint context, int segment, int token);

    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    internal delegate long TokenLongFunction(nint context, int segment, int token);

    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    internal delegate float TokenFloatFunction(nint context, int segment, int token);

    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    [return: MarshalAs(UnmanagedType.I1)]
    internal delegate bool AbortCallback(nint userData);

    public string Version { get; }

    internal ContextDefaultParamsByRefFunction ContextDefaultParamsByRef { get; }

    internal FreeContextParamsFunction FreeContextParams { get; }

    internal FullDefaultParamsByRefFunction FullDefaultParamsByRef { get; }

    internal FreeParamsFunction FreeParams { get; }

    internal LogSetFunction LogSet { get; }

    internal InitFromFileWithParamsFunction InitFromFileWithParams { get; }

    internal FreeFunction Free { get; }

    internal FullFunction Full { get; }

    internal CountFunction FullNSegments { get; }

    internal CountFunction FullLangId { get; }

    internal IndexedTextFunction LangStr { get; }

    internal LangIdFunction LangId { get; }

    internal SegmentLongFunction FullGetSegmentT0 { get; }

    internal SegmentLongFunction FullGetSegmentT1 { get; }

    internal SegmentTextFunction FullGetSegmentText { get; }

    internal SegmentCountFunction FullNTokens { get; }

    internal TokenIntFunction FullGetTokenId { get; }

    internal TokenTextFunction FullGetTokenText { get; }

    internal TokenLongFunction FullGetTokenT0 { get; }

    internal TokenLongFunction FullGetTokenT1 { get; }

    internal TokenFloatFunction FullGetTokenP { get; }

    internal CountFunction TokenEot { get; }

    public static WhisperCppNative Load(string libraryPath) =>
        Loaded.GetOrAdd(
            Path.GetFullPath(libraryPath),
            static path => new Lazy<WhisperCppNative>(() => Bind(path), LazyThreadSafetyMode.PublicationOnly)).Value;

    private static WhisperCppNative Bind(string libraryPath) =>
        GgmlNativeModuleGuard.SerializeLoad(() =>
        {
            GgmlNativeModuleGuard.EnsureNoConflictingModules(libraryPath);
            List<nint> companionHandles = [];
            nint library = 0;
            try
            {
                foreach (string dependencyPath in ResolveCompanionDependencyPaths(libraryPath))
                {
                    companionHandles.Add(NativeLibrary.Load(dependencyPath));
                }

                library = NativeLibrary.Load(libraryPath);
                try
                {
                    return new WhisperCppNative(library, libraryPath);
                }
                catch
                {
                    NativeLibrary.Free(library);
                    library = 0;
                    throw;
                }
            }
            catch
            {
                if (library != 0)
                {
                    NativeLibrary.Free(library);
                }

                for (int index = companionHandles.Count - 1; index >= 0; index--)
                {
                    NativeLibrary.Free(companionHandles[index]);
                }

                throw;
            }
        });

    internal static IReadOnlyList<string> ResolveCompanionDependencyPaths(string libraryPath)
    {
        string? directory = Path.GetDirectoryName(Path.GetFullPath(libraryPath));
        if (string.IsNullOrWhiteSpace(directory))
        {
            return [];
        }

        string[] stems = ["ggml-base", "ggml-cpu", "ggml-vulkan", "ggml"];
        return
        [
            .. stems
                .Select(stem =>
                {
                    string[] names = OperatingSystem.IsWindows()
                        ? [stem + ".dll"]
                        : [$"lib{stem}.so.1", $"lib{stem}.so"];
                    return names
                        .Select(name => Path.Join(directory, name))
                        .FirstOrDefault(File.Exists);
                })
                .Where(static existing => existing is not null)
                .Select(static existing => existing!),
        ];
    }

    internal static bool IsSupportedVersion(string? version) =>
        string.Equals(version, RequiredVersion, StringComparison.Ordinal);

    internal WhisperContextParams CreateContextParams()
    {
        nint nativeParams = ContextDefaultParamsByRef();
        if (nativeParams == 0)
        {
            throw new InvalidOperationException("whisper.cpp could not allocate default context parameters.");
        }

        try
        {
            return Marshal.PtrToStructure<WhisperContextParams>(nativeParams);
        }
        finally
        {
            FreeContextParams(nativeParams);
        }
    }

    internal WhisperFullParams CreateFullParams(WhisperSamplingStrategy strategy = WhisperSamplingStrategy.Greedy)
    {
        nint nativeParams = FullDefaultParamsByRef(strategy);
        if (nativeParams == 0)
        {
            throw new InvalidOperationException("whisper.cpp could not allocate default transcription parameters.");
        }

        try
        {
            return Marshal.PtrToStructure<WhisperFullParams>(nativeParams);
        }
        finally
        {
            FreeParams(nativeParams);
        }
    }

    public static string Text(nint utf8) => Marshal.PtrToStringUTF8(utf8) ?? string.Empty;

    private static T Export<T>(nint library, string name)
        where T : Delegate =>
        Marshal.GetDelegateForFunctionPointer<T>(NativeLibrary.GetExport(library, name));

    internal enum WhisperSamplingStrategy
    {
        Greedy = 0,
        BeamSearch = 1,
    }

    internal enum WhisperAlignmentHeadsPreset
    {
        None = 0,
        NTopMost = 1,
        Custom = 2,
        TinyEn = 3,
        Tiny = 4,
        BaseEn = 5,
        Base = 6,
        SmallEn = 7,
        Small = 8,
        MediumEn = 9,
        Medium = 10,
        LargeV1 = 11,
        LargeV2 = 12,
        LargeV3 = 13,
        LargeV3Turbo = 14,
    }

    [StructLayout(LayoutKind.Sequential)]
    internal struct WhisperAheads
    {
        public nuint Count;
        public nint Heads;
    }

    [StructLayout(LayoutKind.Sequential)]
    internal struct WhisperContextParams
    {
        [MarshalAs(UnmanagedType.I1)] public bool UseGpu;
        [MarshalAs(UnmanagedType.I1)] public bool FlashAttention;
        public int GpuDevice;
        [MarshalAs(UnmanagedType.I1)] public bool DtwTokenTimestamps;
        public WhisperAlignmentHeadsPreset DtwAheadsPreset;
        public int DtwNTop;
        public WhisperAheads DtwAheads;
        public nuint DtwMemSize;
    }

    [StructLayout(LayoutKind.Sequential)]
    internal struct WhisperVadParams
    {
        public float Threshold;
        public int MinSpeechDurationMs;
        public int MinSilenceDurationMs;
        public float MaxSpeechDurationSeconds;
        public int SpeechPadMs;
        public float SamplesOverlap;
    }

    [StructLayout(LayoutKind.Sequential)]
    internal struct WhisperGreedyParams
    {
        public int BestOf;
    }

    [StructLayout(LayoutKind.Sequential)]
    internal struct WhisperBeamSearchParams
    {
        public int BeamSize;
        public float Patience;
    }

    [StructLayout(LayoutKind.Sequential)]
    internal struct WhisperFullParams
    {
        public WhisperSamplingStrategy Strategy;
        public int Threads;
        public int MaxTextContext;
        public int OffsetMs;
        public int DurationMs;

        [MarshalAs(UnmanagedType.I1)] public bool Translate;
        [MarshalAs(UnmanagedType.I1)] public bool NoContext;
        [MarshalAs(UnmanagedType.I1)] public bool NoTimestamps;
        [MarshalAs(UnmanagedType.I1)] public bool SingleSegment;
        [MarshalAs(UnmanagedType.I1)] public bool PrintSpecial;
        [MarshalAs(UnmanagedType.I1)] public bool PrintProgress;
        [MarshalAs(UnmanagedType.I1)] public bool PrintRealtime;
        [MarshalAs(UnmanagedType.I1)] public bool PrintTimestamps;

        [MarshalAs(UnmanagedType.I1)] public bool TokenTimestamps;
        public float TimestampTokenProbabilityThreshold;
        public float TimestampTokenProbabilitySumThreshold;
        public int MaxLength;
        [MarshalAs(UnmanagedType.I1)] public bool SplitOnWord;
        public int MaxTokens;

        [MarshalAs(UnmanagedType.I1)] public bool DebugMode;
        public int AudioContext;

        [MarshalAs(UnmanagedType.I1)] public bool TinydiarizeEnable;

        public nint SuppressRegex;
        public nint InitialPrompt;
        [MarshalAs(UnmanagedType.I1)] public bool CarryInitialPrompt;
        public nint PromptTokens;
        public int PromptTokenCount;

        public nint Language;
        [MarshalAs(UnmanagedType.I1)] public bool DetectLanguage;

        [MarshalAs(UnmanagedType.I1)] public bool SuppressBlank;
        [MarshalAs(UnmanagedType.I1)] public bool SuppressNonSpeechTokens;

        public float Temperature;
        public float MaxInitialTimestamp;
        public float LengthPenalty;

        public float TemperatureIncrement;
        public float EntropyThreshold;
        public float LogProbabilityThreshold;
        public float NoSpeechThreshold;

        public WhisperGreedyParams Greedy;
        public WhisperBeamSearchParams BeamSearch;

        public nint NewSegmentCallback;
        public nint NewSegmentCallbackUserData;
        public nint ProgressCallback;
        public nint ProgressCallbackUserData;
        public nint EncoderBeginCallback;
        public nint EncoderBeginCallbackUserData;
        public nint AbortCallback;
        public nint AbortCallbackUserData;
        public nint LogitsFilterCallback;
        public nint LogitsFilterCallbackUserData;

        public nint GrammarRules;
        public nuint GrammarRuleCount;
        public nuint StartRuleIndex;
        public float GrammarPenalty;

        [MarshalAs(UnmanagedType.I1)] public bool Vad;
        public nint VadModelPath;
        public WhisperVadParams VadParams;
    }
}
