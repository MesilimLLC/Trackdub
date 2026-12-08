using System.Buffers;
using System.Net.WebSockets;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using Trackdub.Contracts;
using Trackdub.Contracts.Cloud;
using Trackdub.Contracts.Pipeline;
using Trackdub.Domain.StageRuns;

namespace Trackdub.Infrastructure.Translation;

/// <summary>
/// Speech-to-speech translation through the Gemini Live API (Live Translate model).
/// Opens one WebSocket session per request: setup, 100 ms PCM chunks, end of audio,
/// then collects translated audio and transcripts until the turn completes or the
/// stream goes quiet.
/// </summary>
public sealed class GeminiLiveTranslateEngine(
    ICloudApiKeyProvider apiKeyProvider,
    ICloudEgressConsentService? consentService = null,
    Func<Uri, CancellationToken, Task<WebSocket>>? connect = null,
    GeminiLiveTranslateOptions? options = null)
    : ISpeechTranslationEngine
{
    public const string ApiKeyProviderKey = "gemini";
    public const string ProviderName = "gemini-live";
    public const string ConsentKey = CloudEgressConsentKeys.AudioGemini;
    public const string DefaultModel = "gemini-4-live-translate";
    public const string ModelEnvironmentVariable = "TRACKDUB_GEMINI_LIVE_TRANSLATE_MODEL";

    internal const int InputSampleRate = 16_000;
    internal const int ChunkBytes = InputSampleRate * 2 / 10; // 100 ms of 16-bit mono

    private const string Endpoint =
        "wss://generativelanguage.googleapis.com/ws/google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContent";

    private readonly ICloudApiKeyProvider apiKeyProvider = apiKeyProvider ?? throw new ArgumentNullException(nameof(apiKeyProvider));
    private readonly Func<Uri, CancellationToken, Task<WebSocket>> connect = connect ?? ConnectClientWebSocketAsync;
    private readonly GeminiLiveTranslateOptions options = options ?? new GeminiLiveTranslateOptions();

    public async Task<StageReadiness> EvaluateReadinessAsync(CancellationToken cancellationToken = default)
    {
        if (consentService is not null && !await consentService.HasConsentAsync(ConsentKey, cancellationToken).ConfigureAwait(false))
        {
            return new StageReadiness(
                StageName: StageNames.Translation,
                Status: ReadinessState.CloudEgressConsentRequired,
                Detail: $"Cloud egress to {ProviderName} ({ConsentKey}) requires user consent",
                ModelId: ResolveModel(),
                ModelAlias: null,
                ResolveAction: "grant-egress-consent");
        }

        string? apiKey = await apiKeyProvider.GetApiKeyAsync(ApiKeyProviderKey, cancellationToken).ConfigureAwait(false);
        if (string.IsNullOrWhiteSpace(apiKey))
        {
            return new StageReadiness(
                StageName: StageNames.Translation,
                Status: ReadinessState.CloudKeyMissing,
                Detail: $"{ApiKeyProviderKey} API key is not configured",
                ModelId: ResolveModel(),
                ModelAlias: null,
                ResolveAction: "set-api-key");
        }

        return new StageReadiness(
            StageName: StageNames.Translation,
            Status: ReadinessState.Ready,
            Detail: null,
            ModelId: ResolveModel(),
            ModelAlias: null,
            ResolveAction: null);
    }

    public async Task<SpeechTranslationResult> TranslateSpeechAsync(
        SpeechTranslationRequest request,
        CancellationToken cancellationToken)
    {
        ArgumentNullException.ThrowIfNull(request);
        ArgumentException.ThrowIfNullOrWhiteSpace(request.TargetLanguageCode);
        if (request.Pcm16kMono.Length % 2 != 0)
        {
            throw new ArgumentException("PCM input must be 16-bit samples (even byte count).", nameof(request));
        }

        if (consentService is not null && !await consentService.HasConsentAsync(ConsentKey, cancellationToken).ConfigureAwait(false))
        {
            throw new CloudEgressConsentException(ConsentKey, ProviderName);
        }

        string? apiKey = await apiKeyProvider.GetApiKeyAsync(ApiKeyProviderKey, cancellationToken).ConfigureAwait(false);
        if (string.IsNullOrWhiteSpace(apiKey))
        {
            throw new InvalidOperationException($"{ApiKeyProviderKey} API key is not configured.");
        }

        string model = ResolveModel();
        using var timeout = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken);
        timeout.CancelAfter(options.SessionTimeout);
        CancellationToken ct = timeout.Token;

        var uri = new Uri($"{Endpoint}?key={Uri.EscapeDataString(apiKey)}");
        using WebSocket socket = await connect(uri, ct).ConfigureAwait(false);

        await SendJsonAsync(socket, BuildSetupMessage(model, request), ct).ConfigureAwait(false);
        await WaitForSetupCompleteAsync(socket, ct).ConfigureAwait(false);

        var collector = new LiveTranslateCollector();
        var audioSent = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        Task receive = ReceiveUntilDoneAsync(socket, collector, audioSent.Task, ct);

        for (int offset = 0; offset < request.Pcm16kMono.Length; offset += ChunkBytes)
        {
            int length = Math.Min(ChunkBytes, request.Pcm16kMono.Length - offset);
            await SendJsonAsync(socket, BuildAudioMessage(request.Pcm16kMono.Slice(offset, length).Span), ct).ConfigureAwait(false);
        }

        await SendJsonAsync(socket, BuildAudioStreamEndMessage(), ct).ConfigureAwait(false);
        audioSent.SetResult();
        await receive.ConfigureAwait(false);

        if (socket.State == WebSocketState.Open)
        {
            await socket.CloseAsync(WebSocketCloseStatus.NormalClosure, "done", CancellationToken.None).ConfigureAwait(false);
        }

        return new SpeechTranslationResult(
            TranslatedText: collector.OutputText.ToString().Trim(),
            SourceTranscript: collector.InputText.Length == 0 ? null : collector.InputText.ToString().Trim(),
            Pcm24kMono: collector.Audio.ToArray(),
            DetectedSourceLanguage: collector.InputLanguage,
            ProviderName: ProviderName,
            ModelId: model);
    }

    internal static string ResolveModel()
    {
        string? env = Environment.GetEnvironmentVariable(ModelEnvironmentVariable);
        return string.IsNullOrWhiteSpace(env) ? DefaultModel : env.Trim();
    }

    internal static JsonObject BuildSetupMessage(string model, SpeechTranslationRequest request)
    {
        var generationConfig = new JsonObject
        {
            ["responseModalities"] = new JsonArray("AUDIO"),
            ["inputAudioTranscription"] = new JsonObject(),
            ["outputAudioTranscription"] = new JsonObject(),
            ["translationConfig"] = new JsonObject
            {
                ["targetLanguageCode"] = request.TargetLanguageCode,
                ["echoTargetLanguage"] = false,
            },
        };

        if (request.VoiceMode == SpeechTranslationVoiceMode.Preset)
        {
            ArgumentException.ThrowIfNullOrWhiteSpace(request.PresetVoiceName);
            generationConfig["speechConfig"] = new JsonObject
            {
                ["voiceConfig"] = new JsonObject
                {
                    ["prebuiltVoiceConfig"] = new JsonObject { ["voiceName"] = request.PresetVoiceName },
                },
            };
        }

        var setup = new JsonObject
        {
            ["model"] = $"models/{model}",
            ["generationConfig"] = generationConfig,
        };

        if (!string.IsNullOrWhiteSpace(request.Glossary))
        {
            setup["systemInstruction"] = new JsonObject
            {
                ["parts"] = new JsonArray(new JsonObject { ["text"] = request.Glossary }),
            };
        }

        return new JsonObject { ["setup"] = setup };
    }

    internal static JsonObject BuildAudioMessage(ReadOnlySpan<byte> pcm) => new()
    {
        ["realtimeInput"] = new JsonObject
        {
            ["audio"] = new JsonObject
            {
                ["mimeType"] = "audio/pcm;rate=16000",
                ["data"] = Convert.ToBase64String(pcm),
            },
        },
    };

    internal static JsonObject BuildAudioStreamEndMessage() => new()
    {
        ["realtimeInput"] = new JsonObject { ["audioStreamEnd"] = true },
    };

    private static async Task<WebSocket> ConnectClientWebSocketAsync(Uri uri, CancellationToken ct)
    {
        var socket = new ClientWebSocket();
        try
        {
            await socket.ConnectAsync(uri, ct).ConfigureAwait(false);
            return socket;
        }
        catch
        {
            socket.Dispose();
            throw;
        }
    }

    private async Task WaitForSetupCompleteAsync(WebSocket socket, CancellationToken ct)
    {
        while (true)
        {
            JsonNode? message = await ReceiveJsonAsync(socket, ct).ConfigureAwait(false)
                ?? throw new InvalidOperationException("Gemini Live closed the session before setup completed.");
            ThrowIfError(message);
            if (message["setupComplete"] is not null)
            {
                return;
            }
        }
    }

    private async Task ReceiveUntilDoneAsync(
        WebSocket socket,
        LiveTranslateCollector collector,
        Task audioSent,
        CancellationToken ct)
    {
        while (true)
        {
            // Once all audio is sent, a quiet stream also ends the turn: the translate model
            // may not send turnComplete for streamed input.
            // The idle timer starts when the audio finishes sending, even if this receive
            // is already waiting at that moment.
            using var idle = CancellationTokenSource.CreateLinkedTokenSource(ct);
            StartIdleTimerWhenSent(audioSent, idle, options.IdleAfterAudioEnd);

            JsonNode? message;
            try
            {
                message = await ReceiveJsonAsync(socket, idle.Token).ConfigureAwait(false);
            }
            catch (OperationCanceledException) when (!ct.IsCancellationRequested)
            {
                return;
            }

            if (message is null)
            {
                return;
            }

            ThrowIfError(message);
            if (collector.Apply(message))
            {
                return;
            }
        }
    }

    private static void StartIdleTimerWhenSent(Task audioSent, CancellationTokenSource idle, TimeSpan idleAfter)
    {
        if (audioSent.IsCompleted)
        {
            idle.CancelAfter(idleAfter);
            return;
        }

        _ = audioSent.ContinueWith(
            _ =>
            {
                try
                {
                    idle.CancelAfter(idleAfter);
                }
                catch (ObjectDisposedException)
                {
                    // That receive already finished; the next one arms its own timer.
                }
            },
            CancellationToken.None,
            TaskContinuationOptions.ExecuteSynchronously,
            TaskScheduler.Default);
    }

    private static void ThrowIfError(JsonNode message)
    {
        if (message["error"] is JsonNode error)
        {
            throw new InvalidOperationException($"Gemini Live error: {error.ToJsonString()}");
        }
    }

    private static async Task SendJsonAsync(WebSocket socket, JsonNode message, CancellationToken ct)
    {
        byte[] bytes = Encoding.UTF8.GetBytes(message.ToJsonString());
        await socket.SendAsync(bytes, WebSocketMessageType.Text, endOfMessage: true, ct).ConfigureAwait(false);
    }

    private static async Task<JsonNode?> ReceiveJsonAsync(WebSocket socket, CancellationToken ct)
    {
        var buffer = new ArrayBufferWriter<byte>();
        while (true)
        {
            Memory<byte> memory = buffer.GetMemory(16 * 1024);
            ValueWebSocketReceiveResult result = await socket.ReceiveAsync(memory, ct).ConfigureAwait(false);
            if (result.MessageType == WebSocketMessageType.Close)
            {
                return null;
            }

            buffer.Advance(result.Count);
            if (result.EndOfMessage)
            {
                // The Live API sends JSON as text or binary frames; both carry UTF-8 JSON.
                return JsonNode.Parse(buffer.WrittenSpan);
            }
        }
    }
}

public sealed record GeminiLiveTranslateOptions
{
    /// <summary>Upper bound for one segment's whole session.</summary>
    public TimeSpan SessionTimeout { get; init; } = TimeSpan.FromMinutes(2);

    /// <summary>After the audio is sent, end the turn when nothing arrives for this long.</summary>
    public TimeSpan IdleAfterAudioEnd { get; init; } = TimeSpan.FromSeconds(3);
}

/// <summary>Accumulates server messages into text, audio and language.</summary>
internal sealed class LiveTranslateCollector
{
    public StringBuilder OutputText { get; } = new();

    public StringBuilder InputText { get; } = new();

    public MemoryStream Audio { get; } = new();

    public string? InputLanguage { get; private set; }

    /// <summary>Applies one server message. Returns true when the turn is complete.</summary>
    public bool Apply(JsonNode message)
    {
        if (message["serverContent"] is not JsonObject content)
        {
            return false;
        }

        if (content["inputTranscription"] is JsonObject input)
        {
            InputText.Append(input["text"]?.GetValue<string>());
            InputLanguage ??= input["languageCode"]?.GetValue<string>();
        }

        if (content["outputTranscription"] is JsonObject output)
        {
            OutputText.Append(output["text"]?.GetValue<string>());
        }

        if (content["modelTurn"]?["parts"] is JsonArray parts)
        {
            foreach (JsonNode? part in parts)
            {
                if (part?["inlineData"]?["data"]?.GetValue<string>() is { Length: > 0 } data)
                {
                    byte[] pcm = Convert.FromBase64String(data);
                    Audio.Write(pcm, 0, pcm.Length);
                }
            }
        }

        return content["turnComplete"]?.GetValue<bool>() == true;
    }
}
