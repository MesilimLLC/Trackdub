using System.Buffers.Binary;
using System.Text.Json;
using System.Text.Json.Serialization;
using Trackdub.Contracts.Pipeline;
using Trackdub.Domain;
using Trackdub.Inference.Runtime.Planning;

namespace Trackdub.Inference.Onnx.Worker;

/// <summary>
/// Wire format between the application and the stock-ORT inference worker (ADR-0017): each
/// message is a 4-byte little-endian JSON length followed by that many bytes of UTF-8 JSON. When
/// the JSON message declares <see cref="WorkerMessage.BinaryPayloadLength"/>, exactly that many
/// binary bytes immediately follow. Large values such as TTS audio travel as attachments rather
/// than base64 JSON.
/// </summary>
public static class InferenceWorkerProtocol
{
    public const int Version = 7;
    public const int MaxMessageBytes = 256 * 1024 * 1024;

    public const string Hello = "hello";
    public const string TtsSynthesize = "tts.synthesize";
    public const string TtsWarm = "tts.warm";
    public const string Translation = "translation.run";
    public const string Separation = "separation.run";
    public const string SeparationSmoke = "separation.smoke";
    public const string SpeechAnalysis = "speech-analysis.run";
    public const string SpeechAnalysisSmoke = "speech-analysis.smoke";
    public const string LatentSyncRepair = "latentsync.repair";

    /// <summary>Worker to application, zero or more times before the <see cref="Result"/> with the same id.</summary>
    public const string Progress = "progress";
    public const string Cancel = "cancel";
    public const string Shutdown = "shutdown";
    public const string Result = "result";
    public const string Error = "error";

    public static JsonSerializerOptions JsonOptions { get; } = new(JsonSerializerDefaults.Web)
    {
        Converters = { new JsonStringEnumConverter() },
    };

    /// <summary>Identifies the exact build; the worker must match the application.</summary>
    public static string BuildStamp { get; } = ComputeBuildStamp(typeof(InferenceWorkerProtocol).Assembly);

    internal const string SourceRevisionMetadataKey = "TrackdubSourceRevision";

    // The worker compiles this assembly separately (TrackdubOrtHost=Stock), so module IDs never
    // match across the two compilations. Both carry the source revision the build stamped
    // (StampTrackdubSourceRevision). A build without source control has no revision to compare;
    // both compilations then fall back to the assembly version, which they also share, so a
    // packaged worker still pairs with its application.
    internal static string ComputeBuildStamp(System.Reflection.Assembly assembly)
    {
        string? revision = assembly
            .GetCustomAttributes(typeof(System.Reflection.AssemblyMetadataAttribute), inherit: false)
            .Cast<System.Reflection.AssemblyMetadataAttribute>()
            .FirstOrDefault(attribute => attribute.Key == SourceRevisionMetadataKey)?.Value;
        return string.IsNullOrWhiteSpace(revision)
            ? "unrevised:" + assembly.GetName().Version
            : "revision:" + revision;
    }

    public static async Task WriteAsync(Stream stream, WorkerMessage message, CancellationToken cancellationToken)
    {
        byte[]? binaryPayload = message.BinaryPayload;
        int binaryLength = binaryPayload?.Length ?? 0;
        if (binaryLength > MaxMessageBytes)
        {
            throw new InvalidDataException($"Inference worker binary payload length {binaryLength} is out of range.");
        }

        // The outer JSON frame keeps its original shape so control messages, including hello, remain
        // readable across frame-format versions. The attachment length is declared in the small JSON
        // message; the bytes themselves follow the JSON frame and are written without a second copy.
        WorkerMessage wireMessage = message with
        {
            BinaryPayloadLength = binaryPayload is null ? null : binaryLength,
        };
        using var frame = new MemoryStream();
        frame.Write(stackalloc byte[4]);
        JsonSerializer.Serialize(frame, wireMessage, JsonOptions);
        int jsonLength = checked((int)frame.Length - 4);
        if ((long)jsonLength + binaryLength > MaxMessageBytes)
        {
            throw new InvalidDataException($"Inference worker message length {(long)jsonLength + binaryLength} is out of range.");
        }

        byte[] buffer = frame.GetBuffer();
        int frameLength = checked((int)frame.Length);
        BinaryPrimitives.WriteInt32LittleEndian(buffer, jsonLength);

        // Cancellation that interrupts either write leaves the pipe in an unknown state; callers
        // must then retire the stream rather than send another frame.
        await stream.WriteAsync(buffer.AsMemory(0, frameLength), cancellationToken).ConfigureAwait(false);
        if (binaryPayload is not null)
        {
            await stream.WriteAsync(binaryPayload, cancellationToken).ConfigureAwait(false);
        }

        await stream.FlushAsync(cancellationToken).ConfigureAwait(false);
    }

    /// <summary>Reads one message, or null when the peer closed the stream.</summary>
    public static async Task<WorkerMessage?> ReadAsync(Stream stream, CancellationToken cancellationToken)
    {
        byte[] header = new byte[4];
        if (!await ReadExactlyOrEndAsync(stream, header, cancellationToken).ConfigureAwait(false))
        {
            return null;
        }

        int jsonLength = BinaryPrimitives.ReadInt32LittleEndian(header);
        ValidateJsonLength(jsonLength);
        byte[] json = new byte[jsonLength];
        if (!await ReadExactlyOrEndAsync(stream, json, cancellationToken).ConfigureAwait(false))
        {
            throw new EndOfStreamException("Inference worker stream ended inside a message.");
        }

        WorkerMessage message = JsonSerializer.Deserialize<WorkerMessage>(json, JsonOptions)
            ?? throw new InvalidDataException("Inference worker sent an empty message.");
        byte[]? binaryPayload = message.BinaryPayloadLength is { } binaryLength
            ? await ReadBinaryPayloadAsync(stream, jsonLength, binaryLength, cancellationToken).ConfigureAwait(false)
            : null;
        return message with { BinaryPayload = binaryPayload };
    }

    private static void ValidateJsonLength(int jsonLength)
    {
        if (jsonLength <= 0 || jsonLength > MaxMessageBytes)
        {
            throw new InvalidDataException($"Inference worker message length {jsonLength} is out of range.");
        }
    }

    private static async Task<byte[]> ReadBinaryPayloadAsync(
        Stream stream,
        int jsonLength,
        int binaryLength,
        CancellationToken cancellationToken)
    {
        if (binaryLength < 0 || (long)jsonLength + binaryLength > MaxMessageBytes)
        {
            throw new InvalidDataException(
                $"Inference worker message lengths json={jsonLength}, binary={binaryLength} are out of range.");
        }

        byte[] binaryPayload = binaryLength == 0 ? [] : new byte[binaryLength];
        if (binaryLength > 0 &&
            !await ReadExactlyOrEndAsync(stream, binaryPayload, cancellationToken).ConfigureAwait(false))
        {
            throw new EndOfStreamException("Inference worker stream ended inside a binary payload.");
        }

        return binaryPayload;
    }

    public static JsonElement ToPayload<T>(T value) => JsonSerializer.SerializeToElement(value, JsonOptions);

    public static T FromPayload<T>(JsonElement? payload) =>
        payload is { } element
            ? element.Deserialize<T>(JsonOptions) ?? throw new InvalidDataException($"Inference worker payload is not a {typeof(T).Name}.")
            : throw new InvalidDataException($"Inference worker message has no {typeof(T).Name} payload.");

    private static async Task<bool> ReadExactlyOrEndAsync(Stream stream, byte[] buffer, CancellationToken cancellationToken)
    {
        int read = 0;
        while (read < buffer.Length)
        {
            int n = await stream.ReadAsync(buffer.AsMemory(read), cancellationToken).ConfigureAwait(false);
            if (n == 0)
            {
                if (read == 0)
                {
                    return false;
                }

                throw new EndOfStreamException("Inference worker stream ended inside a message.");
            }

            read += n;
        }

        return true;
    }
}

/// <summary>One request, response or control message. Responses reuse the request id.</summary>
public sealed record WorkerMessage
{
    public WorkerMessage(long id, string kind, JsonElement? payload = null)
    {
        Id = id;
        Kind = kind;
        Payload = payload;
    }

    public long Id { get; init; }

    public string Kind { get; init; }

    public JsonElement? Payload { get; init; }

    public string? Error { get; init; }

    public string? ErrorType { get; init; }

    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public int? BinaryPayloadLength { get; init; }

    [JsonIgnore]
    public byte[]? BinaryPayload { get; init; }
}

public sealed record WorkerHelloResult(
    int ProtocolVersion,
    string BuildStamp,
    string OnnxRuntimeVersion,
    bool CudaAvailable,
    string CudaDetail);

/// <summary>
/// The runtime plan the application's planner selected, including the model paths that
/// <see cref="StageRuntimePlan"/> keeps out of JSON.
/// </summary>
public sealed record WorkerPlan(
    RuntimeStage Stage,
    string? ModelId,
    string? ModelAlias,
    string? EngineFamily,
    string? Variant,
    ExecutionProviderKind ExecutionProvider,
    bool RequirePreferredExecutionProvider,
    string? ModelEntryPath,
    string? ModelRootPath,
    string? ModelEntryRelativePath,
    string? ModelRevisionHash,
    int? DeviceIndex,
    DeviceKind? PlannedDeviceKind = null,
    uint? HardwareVendorId = null,
    uint? HardwareDeviceId = null,
    string? HardwareBindingKey = null,
    long? AdapterLuid = null,
    bool HasExplicitProviderPreference = false,
    RuntimeModelIntegrityStatus ModelIntegrityStatus = RuntimeModelIntegrityStatus.Unknown)
{
    public static WorkerPlan From(StageRuntimePlan plan) =>
        new(
            plan.Stage,
            plan.ModelId,
            plan.ModelAlias,
            plan.EngineFamily,
            plan.Variant,
            plan.ExecutionProvider ?? throw new InvalidOperationException("A worker plan needs an execution provider."),
            plan.RequirePreferredExecutionProvider,
            plan.ModelEntryPath,
            plan.ModelRootPath,
            plan.ModelEntryRelativePath,
            plan.ModelRevisionHash,
            plan.DeviceIndex,
            plan.PlannedDeviceKind,
            plan.HardwareVendorId,
            plan.HardwareDeviceId,
            plan.HardwareBindingKey,
            plan.AdapterLuid,
            plan.HasExplicitProviderPreference,
            plan.ModelIntegrityStatus);

    public StageRuntimePlan ToStageRuntimePlan() =>
        new()
        {
            Stage = Stage,
            Status = StageRuntimePlanStatus.Ready,
            ModelId = ModelId,
            ModelAlias = ModelAlias,
            EngineFamily = EngineFamily,
            Variant = Variant,
            ExecutionProvider = ExecutionProvider,
            RequirePreferredExecutionProvider = RequirePreferredExecutionProvider,
            ModelEntryPath = ModelEntryPath,
            ModelRootPath = ModelRootPath,
            ModelEntryRelativePath = ModelEntryRelativePath,
            ModelRevisionHash = ModelRevisionHash,
            DeviceIndex = DeviceIndex,
            PlannedDeviceKind = PlannedDeviceKind,
            HardwareVendorId = HardwareVendorId,
            HardwareDeviceId = HardwareDeviceId,
            HardwareBindingKey = HardwareBindingKey,
            AdapterLuid = AdapterLuid,
            HasExplicitProviderPreference = HasExplicitProviderPreference,
            ModelIntegrityStatus = ModelIntegrityStatus,
        };
}

public sealed record WorkerTtsRequest(
    string Text,
    string LanguageCode,
    VoiceCatalogEntry Voice,
    float Speed,
    string? PhonemeOverride,
    double? TargetDurationSeconds,
    WorkerPlan Plan,
    VoiceCloneReference? AuthorizedVoiceCloneReference = null);

public sealed record WorkerTtsResult(
    int DurationSamples,
    int SampleRate,
    string ModelId,
    string VoiceId,
    string Provider,
    StageRuntimeExecutionSummary? ExecutionSummary);

/// <param name="NonEvictingWarmup">
/// Set for optimization-only warmups: the worker must lease the model without evicting a resident
/// one, and answer with <see cref="WorkerTranslationResult.NotAttempted"/> when it cannot.
/// </param>
public sealed record WorkerTranslationRequest(TranslationRequest Request, WorkerPlan Plan, bool NonEvictingWarmup = false);

/// <param name="NotAttempted">
/// True when a non-evicting warmup was declined because loading the model would have evicted a
/// resident one. <paramref name="Segments"/> is then empty and nothing was proven about the model.
/// </param>
public sealed record WorkerTranslationResult(
    IReadOnlyList<TranslatedTextSegment> Segments,
    StageRuntimeExecutionSummary? ExecutionSummary,
    bool NotAttempted = false,
    string? Detail = null,
    TranslationExecutionMetadata? TranslationMetadata = null);

/// <summary>
/// Warm request: construct the worker's Kokoro engine and create its real pooled session
/// for the supplied plan, without synthesizing. A warm success therefore means a real
/// session exists; a warm failure reports its reason and leaves the lazy inline
/// construction on the next <see cref="InferenceWorkerProtocol.TtsSynthesize"/> intact.
/// </summary>
public sealed record WorkerWarmRequest(WorkerPlan Plan);

/// <summary>
/// Separation request. The worker reads the source and writes the stems itself, at the full paths named here, so audio
/// never crosses the pipe.
/// </summary>
public sealed record WorkerSeparationRequest(StemSeparationRequest Request, WorkerPlan Plan);

public sealed record WorkerSeparationResult(StemSeparationResult Result, StageRuntimeExecutionSummary? ExecutionSummary);

public sealed record WorkerSeparationSmokeRequest(WorkerPlan Plan);

public sealed record WorkerSeparationSmokeResult(bool Passed, string? Detail);

public sealed record WorkerSpeechAnalysisRequest<T>(T Request, WorkerPlan Plan);

public sealed record WorkerSpeechAnalysisResult<T>(T Result, StageRuntimeExecutionSummary? ExecutionSummary);

public sealed record WorkerWarmResult(
    string? ModelId,
    string Provider,
    string? Detail = null);

/// <summary>Paths are application-owned scratch assets. Worker validates the model plan,
/// tracks the complete turn, and writes repaired raw frames into new staging only.</summary>
public sealed record WorkerLatentSyncRequest(FrameExtractionResult Frames, string AudioPath,
    string StagedFramesDirectory, WorkerPlan Plan, LipSynthesisFaceAnchor? ApprovedFaceAnchor = null,
    LipSynthesisOptions? Options = null);

public sealed record WorkerLatentSyncResult(bool Completed, int Frames, string? SkipReason,
    string? Detail, StageRuntimeExecutionSummary? ExecutionSummary);
