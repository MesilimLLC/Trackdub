using System.Collections.Concurrent;
using System.Runtime.InteropServices;
using Trackdub.Inference.Ggml.Runtime;

namespace Trackdub.Inference.Ggml.AudioCpp;

/// <summary>
/// The part of audio.cpp's C API (<c>include/audiocpp.h</c>) that separation uses, bound from an explicit library path.
/// </summary>
internal sealed class AudioCppNative
{
    /// <summary><c>audiocpp_session_backend</c> arrived in ABI 0.6. Minor versions only add entry points.</summary>
    private const uint RequiredAbiMajor = 0;
    private const uint RequiredAbiMinor = 6;

    // A usable library is kept for the life of the process: ggml's backends hold global state that is not safe to unload.
    private static readonly ConcurrentDictionary<string, Lazy<AudioCppNative>> Loaded = new(StringComparer.Ordinal);

    private readonly TextFunction lastError;
    private readonly StatusStringFunction statusString;

    private AudioCppNative(nint library, string libraryPath)
    {
        uint abi = Export<AbiVersionFunction>(library, "audiocpp_abi_version")();
        if (!IsSupportedAbi(abi))
        {
            throw new NotSupportedException(
                $"audio.cpp library '{libraryPath}' has C API version {abi >> 16}.{(abi >> 8) & 0xFF}.{abi & 0xFF}; " +
                $"version {RequiredAbiMajor}.{RequiredAbiMinor} or a later {RequiredAbiMajor}.x is required.");
        }

        lastError = Export<TextFunction>(library, "audiocpp_last_error");
        statusString = Export<StatusStringFunction>(library, "audiocpp_status_string");
        BuildVersion = Text(Export<TextFunction>(library, "audiocpp_build_version")());
        RegistryCreate = Export<RegistryCreateFunction>(library, "audiocpp_registry_create");
        RegistryFree = Export<FreeFunction>(library, "audiocpp_registry_free");
        ModelLoad = Export<ModelLoadFunction>(library, "audiocpp_model_load");
        ModelFree = Export<FreeFunction>(library, "audiocpp_model_free");
        SessionCreate = Export<SessionCreateFunction>(library, "audiocpp_session_create");
        SessionFree = Export<FreeFunction>(library, "audiocpp_session_free");
        SessionBackend = Export<SessionBackendFunction>(library, "audiocpp_session_backend");
        SessionRun = Export<SessionRunFunction>(library, "audiocpp_session_run");
        RequestCreate = Export<RequestCreateFunction>(library, "audiocpp_request_create");
        RequestFree = Export<FreeFunction>(library, "audiocpp_request_free");
        RequestSetText = Export<RequestSetTextFunction>(library, "audiocpp_request_set_text");
        RequestSetAudio = Export<RequestSetAudioFunction>(library, "audiocpp_request_set_audio");
        RequestSetOption = Export<RequestSetOptionFunction>(library, "audiocpp_request_set_option");
        ResultFree = Export<FreeFunction>(library, "audiocpp_result_free");
        ResultNamedAudioCount = Export<ResultNamedAudioCountFunction>(library, "audiocpp_result_named_audio_count");
        ResultNamedAudio = Export<ResultNamedAudioFunction>(library, "audiocpp_result_named_audio");
    }

    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    private delegate uint AbiVersionFunction();

    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    private delegate nint TextFunction();

    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    private delegate nint StatusStringFunction(int status);

    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    internal delegate void FreeFunction(nint handle);

    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    internal delegate int RegistryCreateFunction(nint configPath, out nint registry);

    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    internal delegate int ModelLoadFunction(nint registry, nint modelPath, in ModelConfig config, nint options, out nint model);

    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    internal delegate int SessionCreateFunction(
        nint model,
        [MarshalAs(UnmanagedType.LPUTF8Str)] string task,
        [MarshalAs(UnmanagedType.LPUTF8Str)] string mode,
        in BackendConfig backend,
        nint options,
        out nint session);

    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    internal delegate int SessionBackendFunction(
        nint session, out nint backend, out int device, out nint deviceName, out nint deviceDescription);

    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    internal delegate int SessionRunFunction(nint session, nint request, out nint result);

    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    internal delegate nint RequestCreateFunction();

    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    internal delegate int RequestSetTextFunction(nint request, [MarshalAs(UnmanagedType.LPUTF8Str)] string text, nint language);

    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    internal delegate int RequestSetAudioFunction(nint request, [In] float[] samples, nuint frames, int sampleRate, int channels);

    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    internal delegate int RequestSetOptionFunction(
        nint request,
        [MarshalAs(UnmanagedType.LPUTF8Str)] string key,
        [MarshalAs(UnmanagedType.LPUTF8Str)] string value);

    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    internal delegate nuint ResultNamedAudioCountFunction(nint result);

    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    internal delegate int ResultNamedAudioFunction(
        nint result, nuint index, out nint id, out nint samples, out nuint frames, out int sampleRate, out int channels);

    public string BuildVersion { get; }

    public RegistryCreateFunction RegistryCreate { get; }

    public FreeFunction RegistryFree { get; }

    public ModelLoadFunction ModelLoad { get; }

    public FreeFunction ModelFree { get; }

    public SessionCreateFunction SessionCreate { get; }

    public FreeFunction SessionFree { get; }

    public SessionBackendFunction SessionBackend { get; }

    public SessionRunFunction SessionRun { get; }

    public RequestCreateFunction RequestCreate { get; }

    public FreeFunction RequestFree { get; }

    public RequestSetTextFunction RequestSetText { get; }

    public RequestSetAudioFunction RequestSetAudio { get; }

    public RequestSetOptionFunction RequestSetOption { get; }

    public FreeFunction ResultFree { get; }

    public ResultNamedAudioCountFunction ResultNamedAudioCount { get; }

    public ResultNamedAudioFunction ResultNamedAudio { get; }

    /// <summary>Loads the library once per path. Throws when it cannot be loaded or its ABI is not supported.</summary>
    public static AudioCppNative Load(string libraryPath) =>
        Loaded.GetOrAdd(
            Path.GetFullPath(libraryPath),
            // PublicationOnly does not cache a failure, so replacing a bad library works without a restart.
            static path => new Lazy<AudioCppNative>(() => Bind(path), LazyThreadSafetyMode.PublicationOnly)).Value;

    /// <summary>
    /// A rejected library is unloaded again. No backend has started by then, and Windows keeps a loaded file locked, so
    /// the user could not replace it.
    /// </summary>
    private static AudioCppNative Bind(string libraryPath) =>
        GgmlNativeModuleGuard.SerializeLoad(() =>
        {
            GgmlNativeModuleGuard.EnsureNoConflictingModules(libraryPath);
            nint library = NativeLibrary.Load(libraryPath);
            try
            {
                return new AudioCppNative(library, libraryPath);
            }
            catch
            {
                NativeLibrary.Free(library);
                throw;
            }
        });

    internal static bool IsSupportedAbi(uint packed) =>
        packed >> 16 == RequiredAbiMajor && ((packed >> 8) & 0xFF) >= RequiredAbiMinor;

    /// <summary>Throws with the library's own message when a call failed.</summary>
    public void Check(int status, string action)
    {
        if (status == 0)
        {
            return;
        }

        string detail = Text(lastError());
        throw new InvalidOperationException(
            $"audio.cpp could not {action} ({Text(statusString(status))}){(detail.Length == 0 ? "." : $": {detail}")}");
    }

    public static string Text(nint utf8) => Marshal.PtrToStringUTF8(utf8) ?? string.Empty;

    private static T Export<T>(nint library, string name)
        where T : Delegate =>
        Marshal.GetDelegateForFunctionPointer<T>(NativeLibrary.GetExport(library, name));

    [StructLayout(LayoutKind.Sequential)]
    internal struct ModelConfig
    {
        [MarshalAs(UnmanagedType.LPUTF8Str)]
        public string? FamilyHint;

        [MarshalAs(UnmanagedType.LPUTF8Str)]
        public string? ConfigId;

        [MarshalAs(UnmanagedType.LPUTF8Str)]
        public string? WeightId;

        [MarshalAs(UnmanagedType.LPUTF8Str)]
        public string? ModelSpecOverride;
    }

    [StructLayout(LayoutKind.Sequential)]
    internal struct BackendConfig
    {
        [MarshalAs(UnmanagedType.LPUTF8Str)]
        public string? Backend;

        public int Device;

        public int Threads;
    }
}
