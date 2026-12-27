using Trackdub.Domain;

namespace Trackdub.Contracts;

/// <summary>
/// Identity of a model/provider/environment tuple whose provider smoke test has been proven.
/// Any component change yields a different key, so a stale verdict can never be served after a
/// model re-download, GPU swap, driver update, or TRT RTX EP bump — the same triggers that make
/// compiled engine cache entries unusable.
/// </summary>
public sealed record SmokeVerdictKey(
    string? ModelSha256,
    ExecutionProviderKind ExecutionProvider,
    NvidiaGpuArchitectureBucket GpuArchitecture,
    string? DriverVersion,
    string? TrtRtxEpVersion,
    string? OrtRuntimeVersion = null,
    string? BackendId = null,
    string? BackendVersion = null,
    RuntimeAccelerationKind? VerifiedAcceleration = null,
    string? ExecutionVerificationLevel = null)
{
    private bool UsesLegacyOnnxFormat =>
        RuntimeBackendIds.IsOnnx(BackendId) &&
        string.IsNullOrWhiteSpace(BackendVersion) &&
        VerifiedAcceleration is null &&
        string.IsNullOrWhiteSpace(ExecutionVerificationLevel);

    /// <summary>GPU arch + driver + TRT RTX EP version + ORT runtime version: the machine state shared by every verdict regardless of backend or provider configuration.</summary>
    public string MachineFingerprint =>
        $"{GpuArchitecture}|{Normalize(DriverVersion)}|{Normalize(TrtRtxEpVersion)}|{Normalize(OrtRuntimeVersion)}";

    /// <summary>The machine fingerprint (plus backend version for non-legacy verdicts); shared by every verdict on one machine state and backend configuration.</summary>
    public string EnvironmentFingerprint => UsesLegacyOnnxFormat
        ? MachineFingerprint
        : $"{MachineFingerprint}|{Normalize(BackendVersion)}";

    /// <summary>True when <paramref name="stableString"/> (from <see cref="ToStableString"/>) was recorded on this machine state, whatever its backend configuration.</summary>
    public bool IsRecordedOnSameMachine(string stableString) =>
        stableString.EndsWith(MachineFingerprint, StringComparison.Ordinal) ||
        stableString.Contains(MachineFingerprint + "|", StringComparison.Ordinal);

    /// <summary>Model identity + execution provider (plus orthogonal backend identity and per-verdict verification evidence for non-legacy verdicts).</summary>
    public string EntryId => UsesLegacyOnnxFormat
        ? $"{Normalize(ModelSha256).ToLowerInvariant()}|{ExecutionProvider}"
        : $"{RuntimeBackendIds.Normalize(BackendId)}|{(string.IsNullOrWhiteSpace(ModelSha256) ? "os-asset" : ModelSha256.Trim().ToLowerInvariant())}|{ExecutionProvider}|{VerifiedAcceleration?.ToString().ToLowerInvariant() ?? "unverified"}|{Normalize(ExecutionVerificationLevel)}";

    public string ToStableString() => $"{EntryId}|{EnvironmentFingerprint}";

    private static string Normalize(string? value) =>
        string.IsNullOrWhiteSpace(value) ? "unknown" : value.Trim();
}

/// <summary>
/// Persists provider smoke-test verdicts across processes so a model/provider pair proven on a
/// previous launch can skip the expensive compile-and-run smoke on the next one. Cheap file and
/// manifest checks still gate plan creation before any verdict is consulted.
/// </summary>
public interface ISmokeVerdictStore
{
    bool IsVerified(SmokeVerdictKey key);

    void RecordVerified(SmokeVerdictKey key);

    void Clear();
}

/// <summary>No-op store: every plan re-runs smoke. Default when no persistence is wired.</summary>
public sealed class NullSmokeVerdictStore : ISmokeVerdictStore
{
    public static NullSmokeVerdictStore Instance { get; } = new();

    public bool IsVerified(SmokeVerdictKey key) => false;

    public void RecordVerified(SmokeVerdictKey key)
    {
    }

    public void Clear()
    {
    }
}
