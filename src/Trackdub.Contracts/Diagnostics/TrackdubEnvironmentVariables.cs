namespace Trackdub.Contracts.Diagnostics;

/// <summary>
/// How a TRACKDUB_* environment variable is exposed to the user.
/// </summary>
public enum EnvironmentVariableExposure
{
    /// <summary>
    /// A user preference persisted as a <see cref="StudioSettings"/> property in settings.json,
    /// which the variable overrides. This library only guarantees the setting exists; whether a
    /// desktop Settings control edits it is decided by the app that hosts this library. A new user
    /// preference that only reads an environment variable must be added here and backed by a
    /// setting, or the guard test fails.
    /// </summary>
    SettingsControl,

    /// <summary>
    /// Deployment, CI, benchmark, diagnostic or credential knob. It stays environment-only on
    /// purpose: it selects how a host runs, not how the user wants Trackdub to behave.
    /// </summary>
    EnvironmentOnly,
}

/// <summary>One classified environment variable.</summary>
/// <param name="Name">Exact variable name.</param>
/// <param name="Exposure">How the value is exposed to the user.</param>
/// <param name="SettingPropertyName">
/// The <see cref="StudioSettings"/> property that controls the variable. Required for
/// <see cref="EnvironmentVariableExposure.SettingsControl"/> and null otherwise.
/// </param>
public sealed record TrackdubEnvironmentVariable(
    string Name,
    EnvironmentVariableExposure Exposure,
    string? SettingPropertyName = null);

/// <summary>
/// Single registry of every TRACKDUB_* environment variable the product reads.
/// </summary>
/// <remarks>
/// <see cref="Trackdub.Composition.Tests.StudioSettingsEnvironmentVariableCoverageTests"/>
/// scans the source for quoted TRACKDUB_* literals and fails when one is missing here. Add an
/// entry before you add the read, and give it a setting when it is a
/// user preference (a UI control for it lives in the host app, not in this repository).
/// </remarks>
public static class TrackdubEnvironmentVariables
{
    public const string EngineAutoWarm = "TRACKDUB_ENGINE_AUTOWARM";
    public const string EcoQos = "TRACKDUB_ECOQOS";
    public const string CpuInferenceMaxConcurrency = "TRACKDUB_CPU_INFERENCE_MAX_CONCURRENCY";
    public const string DisableCpuMemoryArena = "TRACKDUB_DISABLE_CPU_MEM_ARENA";
    public const string CoreMlComputeUnits = "TRACKDUB_COREML_COMPUTE_UNITS";
    public const string TensorRtRtxCudaGraphs = "TRACKDUB_TRT_RTX_CUDA_GRAPHS";
    public const string TensorRtRtxMaxWorkspaceMb = "TRACKDUB_TRT_RTX_MAX_WORKSPACE_MB";
    public const string TensorRtRtxPersistentContextMemory = "TRACKDUB_TRT_RTX_PERSISTENT_CONTEXT_MEMORY";
    public const string TensorRtRtxWeightStreaming = "TRACKDUB_TRT_RTX_WEIGHT_STREAMING";
    public const string MadladSegmentLog = "TRACKDUB_MADLAD_SEGMENT_LOG";
    /// <summary>Internal rollout selector for hardware scheduling diagnostics and policy.</summary>
    public const string HardwareScheduler = "TRACKDUB_HARDWARE_SCHEDULER";

    /// <summary>Every classified variable, in name order.</summary>
    public static IReadOnlyList<TrackdubEnvironmentVariable> All { get; } =
    [
        new("TRACKDUB_ACCEPT_NVIDIA_TENSORRT_RTX_LICENSE", EnvironmentVariableExposure.EnvironmentOnly),
        new("TRACKDUB_ACTIVATION_URL", EnvironmentVariableExposure.EnvironmentOnly),
        new("TRACKDUB_AFX_ALLOW_EARLY_ACCESS", EnvironmentVariableExposure.EnvironmentOnly),
        new("TRACKDUB_AFX_IN_PROCESS", EnvironmentVariableExposure.EnvironmentOnly),
        new("TRACKDUB_AFX_WORKER_PATH", EnvironmentVariableExposure.EnvironmentOnly),
        new("TRACKDUB_AFX_WORKER_TIMEOUT_SECONDS", EnvironmentVariableExposure.EnvironmentOnly),
        new("TRACKDUB_AGENT_HEIGHT", EnvironmentVariableExposure.EnvironmentOnly),
        new("TRACKDUB_AGENT_PROJECT", EnvironmentVariableExposure.EnvironmentOnly),
        new("TRACKDUB_AGENT_READY_FILE", EnvironmentVariableExposure.EnvironmentOnly),
        new("TRACKDUB_AGENT_SESSION", EnvironmentVariableExposure.EnvironmentOnly),
        new("TRACKDUB_AGENT_THEME", EnvironmentVariableExposure.EnvironmentOnly),
        new("TRACKDUB_AGENT_WIDTH", EnvironmentVariableExposure.EnvironmentOnly),
        new("TRACKDUB_AGENT_WORKSPACE", EnvironmentVariableExposure.EnvironmentOnly),
        new("TRACKDUB_ALLOW_OPENVINO_OVERRIDE", EnvironmentVariableExposure.EnvironmentOnly),
        new("TRACKDUB_ATTEMPT_ID", EnvironmentVariableExposure.EnvironmentOnly),
        new("TRACKDUB_AUDIOCPP_DEVICE", EnvironmentVariableExposure.EnvironmentOnly),
        new("TRACKDUB_AUDIOCPP_DIR", EnvironmentVariableExposure.EnvironmentOnly),
        new("TRACKDUB_AUTO_IMPORT", EnvironmentVariableExposure.EnvironmentOnly),
        new("TRACKDUB_BDN_COSYVOICE_MODEL_ROOT", EnvironmentVariableExposure.EnvironmentOnly),
        new("TRACKDUB_BDN_GENAI_DECODE_TOKENS", EnvironmentVariableExposure.EnvironmentOnly),
        new("TRACKDUB_APPLE_WORKER_PATH", EnvironmentVariableExposure.EnvironmentOnly),
        new("TRACKDUB_OPENVINO_DEVICE", EnvironmentVariableExposure.EnvironmentOnly),
        new("TRACKDUB_OPENVINO_WORKER_PATH", EnvironmentVariableExposure.EnvironmentOnly),
        new("TRACKDUB_BDN_GENAI_EP", EnvironmentVariableExposure.EnvironmentOnly),
        new("TRACKDUB_BDN_GENAI_MODEL", EnvironmentVariableExposure.EnvironmentOnly),
        new("TRACKDUB_BDN_GENAI_PROMPT", EnvironmentVariableExposure.EnvironmentOnly),
        new("TRACKDUB_BDN_KOKORO_MODEL_ROOT", EnvironmentVariableExposure.EnvironmentOnly),
        new("TRACKDUB_BDN_ONNX_INPUT_NAME", EnvironmentVariableExposure.EnvironmentOnly),
        new("TRACKDUB_BDN_ONNX_INPUT_SHAPE", EnvironmentVariableExposure.EnvironmentOnly),
        new("TRACKDUB_BDN_ONNX_MODEL", EnvironmentVariableExposure.EnvironmentOnly),
        new("TRACKDUB_BDN_WORKER_IPC_ECHO", EnvironmentVariableExposure.EnvironmentOnly),
        new("TRACKDUB_BENCHMARK_DEFAULTS_PATH", EnvironmentVariableExposure.EnvironmentOnly),
        new("TRACKDUB_BENCHMARK_HOST_ID", EnvironmentVariableExposure.EnvironmentOnly),
        new("TRACKDUB_BENCHMARK_RUN_ID", EnvironmentVariableExposure.EnvironmentOnly),
        new("TRACKDUB_BUILD_DATE", EnvironmentVariableExposure.EnvironmentOnly),
        new("TRACKDUB_BUILD_NUMBER", EnvironmentVariableExposure.EnvironmentOnly),
        new("TRACKDUB_CACHE_ROOT", EnvironmentVariableExposure.EnvironmentOnly),
        new("TRACKDUB_CLOUD_BUCKET", EnvironmentVariableExposure.EnvironmentOnly),
        new("TRACKDUB_CLOUD_EGRESS_CONSENT", EnvironmentVariableExposure.SettingsControl,
            nameof(StudioSettings.CloudEgressConsents)),
        new("TRACKDUB_CLOUD_EGRESS_CONSENTS", EnvironmentVariableExposure.SettingsControl,
            nameof(StudioSettings.CloudEgressConsents)),
        new("TRACKDUB_CLOUD_TABLE", EnvironmentVariableExposure.EnvironmentOnly),
        new("TRACKDUB_COMPOSITION_SWAPCHAIN", EnvironmentVariableExposure.EnvironmentOnly),
        new(CoreMlComputeUnits, EnvironmentVariableExposure.EnvironmentOnly),
        new(CpuInferenceMaxConcurrency, EnvironmentVariableExposure.SettingsControl,
            nameof(StudioSettings.CpuInferenceMaxConcurrency)),
        new("TRACKDUB_CUDA_BIN_DIR", EnvironmentVariableExposure.EnvironmentOnly),
        new("TRACKDUB_CUDA_EP_CUDA_GRAPHS", EnvironmentVariableExposure.EnvironmentOnly),
        new("TRACKDUB_DATA_ROOT", EnvironmentVariableExposure.EnvironmentOnly),
        new("TRACKDUB_DEEPL_API_KEY", EnvironmentVariableExposure.EnvironmentOnly),
        new("TRACKDUB_DEVTOOLS_APP_NAME", EnvironmentVariableExposure.EnvironmentOnly),
        new("TRACKDUB_DEVTOOLS_CONNECT_ON_STARTUP", EnvironmentVariableExposure.EnvironmentOnly),
        new("TRACKDUB_DEVTOOLS_GESTURE", EnvironmentVariableExposure.EnvironmentOnly),
        new("TRACKDUB_DEVTOOLS_HOST", EnvironmentVariableExposure.EnvironmentOnly),
        new("TRACKDUB_DEVTOOLS_LOG_LEVEL", EnvironmentVariableExposure.EnvironmentOnly),
        new("TRACKDUB_DEVTOOLS_PORT", EnvironmentVariableExposure.EnvironmentOnly),
        new("TRACKDUB_DEVTOOLS_PREVIEWER_ATTACH", EnvironmentVariableExposure.EnvironmentOnly),
        new("TRACKDUB_DEVTOOLS_URI", EnvironmentVariableExposure.EnvironmentOnly),
        new(DisableCpuMemoryArena, EnvironmentVariableExposure.SettingsControl,
            nameof(StudioSettings.EnableCpuMemoryArena)),
        new("TRACKDUB_DISABLE_MODEL_MIRRORS", EnvironmentVariableExposure.EnvironmentOnly),
        new("TRACKDUB_DISABLE_TRT_RTX_BOUND_RUN", EnvironmentVariableExposure.EnvironmentOnly),
        new("TRACKDUB_DISPATCH_ID", EnvironmentVariableExposure.EnvironmentOnly),
        new(EcoQos, EnvironmentVariableExposure.SettingsControl, nameof(StudioSettings.UseEcoQos)),
        new("TRACKDUB_EJECT_IDLE_MODELS_BETWEEN_STAGES", EnvironmentVariableExposure.EnvironmentOnly),
        new("TRACKDUB_ELEVENLABS_API_KEY", EnvironmentVariableExposure.EnvironmentOnly),
        new(EngineAutoWarm, EnvironmentVariableExposure.SettingsControl,
            nameof(StudioSettings.WarmEnginesAfterModelInstall)),
        new("TRACKDUB_ENGINE_CACHE_ROOT", EnvironmentVariableExposure.EnvironmentOnly),
        new("TRACKDUB_ESPEAK_NG_PATH", EnvironmentVariableExposure.EnvironmentOnly),
        new("TRACKDUB_EXECUTION_ID", EnvironmentVariableExposure.EnvironmentOnly),
        new("TRACKDUB_FFMPEG_PATH", EnvironmentVariableExposure.EnvironmentOnly),
        new("TRACKDUB_FFPROBE_PATH", EnvironmentVariableExposure.EnvironmentOnly),
        new("TRACKDUB_GEMINI_API_KEY", EnvironmentVariableExposure.EnvironmentOnly),
        new("TRACKDUB_GEMINI_ASR_MODEL", EnvironmentVariableExposure.EnvironmentOnly),
        new("TRACKDUB_GEMINI_REFINEMENT_MODEL", EnvironmentVariableExposure.EnvironmentOnly),
        new("TRACKDUB_GEMINI_TRANSLATION_MODEL", EnvironmentVariableExposure.EnvironmentOnly),
        new("TRACKDUB_GEMINI_TTS_MODEL", EnvironmentVariableExposure.EnvironmentOnly),
        new("TRACKDUB_GENAI_POOL_MAX_ENTRIES", EnvironmentVariableExposure.EnvironmentOnly),
        new("TRACKDUB_GOOGLE_API_KEY", EnvironmentVariableExposure.EnvironmentOnly),
        new("TRACKDUB_GPU_PROFILE", EnvironmentVariableExposure.EnvironmentOnly),
        new(HardwareScheduler, EnvironmentVariableExposure.EnvironmentOnly),
        new("TRACKDUB_HF_CHUNK_SIZE_MB", EnvironmentVariableExposure.EnvironmentOnly),
        new("TRACKDUB_HF_CLI_TRANSFER", EnvironmentVariableExposure.EnvironmentOnly),
        new("TRACKDUB_HF_DISABLE_XET", EnvironmentVariableExposure.EnvironmentOnly),
        new("TRACKDUB_HF_MAX_CONNECTIONS", EnvironmentVariableExposure.EnvironmentOnly),
        new("TRACKDUB_HF_PARALLEL_DOWNLOADS", EnvironmentVariableExposure.EnvironmentOnly),
        new("TRACKDUB_HF_USE_CLI", EnvironmentVariableExposure.EnvironmentOnly),
        new("TRACKDUB_INFERENCE_WORKER_PATH", EnvironmentVariableExposure.EnvironmentOnly),
        new("TRACKDUB_JOB_ID", EnvironmentVariableExposure.EnvironmentOnly),
        new("TRACKDUB_LIBMPV_PATH", EnvironmentVariableExposure.EnvironmentOnly),
        new(MadladSegmentLog, EnvironmentVariableExposure.EnvironmentOnly),
        new("TRACKDUB_MAXINE_ARSDK_ROOT", EnvironmentVariableExposure.SettingsControl,
            nameof(StudioSettings.MaxineLipSyncArSdkRoot)),
        new("TRACKDUB_MAXINE_LIPSYNC_HOST", EnvironmentVariableExposure.SettingsControl,
            nameof(StudioSettings.MaxineLipSyncHostPath)),
        new("TRACKDUB_MAXINE_LIPSYNC_LANGUAGE", EnvironmentVariableExposure.SettingsControl,
            nameof(StudioSettings.MaxineLipSyncLanguage)),
        new("TRACKDUB_MODEL_CACHE", EnvironmentVariableExposure.EnvironmentOnly),
        new("TRACKDUB_MODEL_MIRROR_BASE_URL", EnvironmentVariableExposure.EnvironmentOnly),
        new("TRACKDUB_MODEL_MIRROR_LAYOUT", EnvironmentVariableExposure.EnvironmentOnly),
        new("TRACKDUB_NVIDIA_AFX_RUNTIME_ROOT", EnvironmentVariableExposure.SettingsControl,
            nameof(StudioSettings.NvidiaAfxRuntimeDirectory)),
        new("TRACKDUB_NVIDIA_GPU_NAME", EnvironmentVariableExposure.EnvironmentOnly),
        new("TRACKDUB_NVIDIA_SM", EnvironmentVariableExposure.EnvironmentOnly),
        new("TRACKDUB_NVTX", EnvironmentVariableExposure.EnvironmentOnly),
        new("TRACKDUB_OLIVE_RECIPES_ROOT", EnvironmentVariableExposure.EnvironmentOnly),
        new("TRACKDUB_OPENAI_API_KEY", EnvironmentVariableExposure.EnvironmentOnly),
        new("TRACKDUB_OPENVINO_DOWNLOAD_URL", EnvironmentVariableExposure.EnvironmentOnly),
        new("TRACKDUB_OPENVINO_FILE_SIZE_BYTES", EnvironmentVariableExposure.EnvironmentOnly),
        new("TRACKDUB_OPENVINO_SHA256", EnvironmentVariableExposure.EnvironmentOnly),
        new("TRACKDUB_PORTABLE", EnvironmentVariableExposure.EnvironmentOnly),
        new("TRACKDUB_PORTABLE_DATA_ROOT", EnvironmentVariableExposure.EnvironmentOnly),
        new("TRACKDUB_PROBE_KOKORO_ENTRY", EnvironmentVariableExposure.EnvironmentOnly),
        new("TRACKDUB_PROBE_KOKORO_PROVIDER", EnvironmentVariableExposure.EnvironmentOnly),
        new("TRACKDUB_RESIDENT_WARMUP", EnvironmentVariableExposure.EnvironmentOnly),
        new("TRACKDUB_SEPFORMER_ONNX_PATH", EnvironmentVariableExposure.EnvironmentOnly),
        new("TRACKDUB_SESSION_ADMISSION", EnvironmentVariableExposure.EnvironmentOnly),
        new("TRACKDUB_SESSION_MAX_SESSIONS", EnvironmentVariableExposure.EnvironmentOnly),
        new("TRACKDUB_SESSION_PROCESS_GPU_ADMISSION", EnvironmentVariableExposure.EnvironmentOnly),
        new("TRACKDUB_SESSION_RAM_BUDGET_MB", EnvironmentVariableExposure.EnvironmentOnly),
        new("TRACKDUB_SESSION_VRAM_BUDGET_MB", EnvironmentVariableExposure.EnvironmentOnly),
        new("TRACKDUB_SHARED_ASSET_ROOT", EnvironmentVariableExposure.EnvironmentOnly),
        new("TRACKDUB_SPLEETER_ONNX_PATH", EnvironmentVariableExposure.EnvironmentOnly),
        new("TRACKDUB_TOOL_CACHE_ROOT", EnvironmentVariableExposure.EnvironmentOnly),
        new(TensorRtRtxCudaGraphs, EnvironmentVariableExposure.SettingsControl,
            nameof(StudioSettings.EnableTensorRtRtxCudaGraphs)),
        new("TRACKDUB_TRT_RTX_CUDA_VARIANT", EnvironmentVariableExposure.EnvironmentOnly),
        new("TRACKDUB_TRT_RTX_EP_DIR", EnvironmentVariableExposure.SettingsControl,
            nameof(StudioSettings.TensorRtRtxPluginDirectory)),
        new(TensorRtRtxMaxWorkspaceMb, EnvironmentVariableExposure.EnvironmentOnly),
        new(TensorRtRtxPersistentContextMemory, EnvironmentVariableExposure.EnvironmentOnly),
        new(TensorRtRtxWeightStreaming, EnvironmentVariableExposure.EnvironmentOnly),
        new("TRACKDUB_WHISPERCPP_DEVICE", EnvironmentVariableExposure.EnvironmentOnly),
        new("TRACKDUB_WHISPERCPP_DIR", EnvironmentVariableExposure.EnvironmentOnly),
    ];

    /// <summary>Every classified variable name.</summary>
    public static IReadOnlySet<string> AllNames { get; } =
        All.Select(variable => variable.Name).ToHashSet(StringComparer.Ordinal);

    /// <summary>
    /// True when a kill-switch variable holds "0" or "false". Shared by the engine auto-warm
    /// and resident warm-up switches so both accept the same values.
    /// </summary>
    public static bool IsDisabledValue(string? value) =>
        value is not null
        && (value.Trim() == "0"
            || value.Trim().Equals("false", StringComparison.OrdinalIgnoreCase));
}
