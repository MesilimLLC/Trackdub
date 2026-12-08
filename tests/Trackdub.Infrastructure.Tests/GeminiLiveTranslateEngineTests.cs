using System.Net.WebSockets;
using System.Text;
using System.Text.Json.Nodes;
using System.Threading.Channels;
using Trackdub.Contracts.Cloud;
using Trackdub.Contracts.Pipeline;
using Trackdub.Infrastructure.Translation;

namespace Trackdub.Infrastructure.Tests;

public sealed class GeminiLiveTranslateEngineTests
{
    private static readonly GeminiLiveTranslateOptions FastOptions = new()
    {
        SessionTimeout = TimeSpan.FromSeconds(10),
        IdleAfterAudioEnd = TimeSpan.FromMilliseconds(200),
    };

    [Fact]
    public async Task TranslateSpeechAsync_sends_setup_audio_and_end_then_collects_turn()
    {
        byte[] outputPcm = [1, 2, 3, 4, 5, 6];
        var socket = new ScriptedWebSocket(
            """{"setupComplete":{}}""",
            """{"serverContent":{"inputTranscription":{"text":"Hello ","languageCode":"en"}}}""",
            """{"serverContent":{"inputTranscription":{"text":"world"}}}""",
            AudioPart(outputPcm[..4], transcript: null),
            AudioPart(outputPcm[4..], transcript: "Hola "),
            """{"serverContent":{"outputTranscription":{"text":"mundo"},"turnComplete":true}}""");
        Uri? connectedUri = null;
        var engine = new GeminiLiveTranslateEngine(
            new StaticCloudApiKeyProvider("test-key"),
            new StaticCloudEgressConsentService(true),
            (uri, _) => { connectedUri = uri; return Task.FromResult<WebSocket>(socket); },
            FastOptions);

        // 250 ms of audio -> three chunks (100, 100, 50 ms).
        byte[] input = new byte[GeminiLiveTranslateEngine.ChunkBytes * 5 / 2];
        SpeechTranslationResult result = await engine.TranslateSpeechAsync(
            new SpeechTranslationRequest(input, "es"),
            TestContext.Current.CancellationToken);

        Assert.Equal("Hola mundo", result.TranslatedText);
        Assert.Equal("Hello world", result.SourceTranscript);
        Assert.Equal("en", result.DetectedSourceLanguage);
        Assert.Equal(outputPcm, result.Pcm24kMono.ToArray());
        Assert.Equal(GeminiLiveTranslateEngine.ProviderName, result.ProviderName);
        Assert.NotNull(connectedUri);
        Assert.Contains("key=test-key", connectedUri.Query);

        JsonNode setup = socket.Sent[0];
        Assert.Equal("models/gemini-4-live-translate", setup["setup"]!["model"]!.GetValue<string>());
        Assert.Equal("es", setup["setup"]!["generationConfig"]!["translationConfig"]!["targetLanguageCode"]!.GetValue<string>());

        JsonNode[] audio = socket.Sent.Skip(1).Where(m => m["realtimeInput"]?["audio"] is not null).ToArray();
        Assert.Equal(3, audio.Length);
        Assert.Equal("audio/pcm;rate=16000", audio[0]["realtimeInput"]!["audio"]!["mimeType"]!.GetValue<string>());
        Assert.True(socket.Sent[^1]["realtimeInput"]!["audioStreamEnd"]!.GetValue<bool>());
    }

    [Fact]
    public async Task TranslateSpeechAsync_ends_on_idle_when_no_turn_complete_arrives()
    {
        var socket = new ScriptedWebSocket(
            """{"setupComplete":{}}""",
            """{"serverContent":{"outputTranscription":{"text":"Bonjour"}}}""");
        var engine = new GeminiLiveTranslateEngine(
            new StaticCloudApiKeyProvider("test-key"),
            new StaticCloudEgressConsentService(true),
            (_, _) => Task.FromResult<WebSocket>(socket),
            FastOptions);

        SpeechTranslationResult result = await engine.TranslateSpeechAsync(
            new SpeechTranslationRequest(new byte[GeminiLiveTranslateEngine.ChunkBytes], "fr"),
            TestContext.Current.CancellationToken);

        Assert.Equal("Bonjour", result.TranslatedText);
        Assert.Equal(0, result.Pcm24kMono.Length);
    }

    [Fact]
    public async Task TranslateSpeechAsync_requires_audio_egress_consent()
    {
        var engine = new GeminiLiveTranslateEngine(
            new StaticCloudApiKeyProvider("test-key"),
            new StaticCloudEgressConsentService(false),
            (_, _) => throw new InvalidOperationException("must not connect"),
            FastOptions);

        await Assert.ThrowsAsync<CloudEgressConsentException>(() => engine.TranslateSpeechAsync(
            new SpeechTranslationRequest(new byte[2], "es"),
            TestContext.Current.CancellationToken));
    }

    [Fact]
    public async Task TranslateSpeechAsync_surfaces_server_errors()
    {
        var socket = new ScriptedWebSocket("""{"error":{"code":400,"message":"bad model"}}""");
        var engine = new GeminiLiveTranslateEngine(
            new StaticCloudApiKeyProvider("test-key"),
            new StaticCloudEgressConsentService(true),
            (_, _) => Task.FromResult<WebSocket>(socket),
            FastOptions);

        var ex = await Assert.ThrowsAsync<InvalidOperationException>(() => engine.TranslateSpeechAsync(
            new SpeechTranslationRequest(new byte[2], "es"),
            TestContext.Current.CancellationToken));
        Assert.Contains("bad model", ex.Message);
    }

    [Fact]
    public async Task EvaluateReadinessAsync_reports_missing_consent_then_missing_key()
    {
        var noConsent = new GeminiLiveTranslateEngine(
            new StaticCloudApiKeyProvider("k"), new StaticCloudEgressConsentService(false));
        var noKey = new GeminiLiveTranslateEngine(
            new StaticCloudApiKeyProvider(null), new StaticCloudEgressConsentService(true));
        var ready = new GeminiLiveTranslateEngine(
            new StaticCloudApiKeyProvider("k"), new StaticCloudEgressConsentService(true));

        CancellationToken ct = TestContext.Current.CancellationToken;
        Assert.Equal(ReadinessState.CloudEgressConsentRequired, (await noConsent.EvaluateReadinessAsync(ct)).Status);
        Assert.Equal(ReadinessState.CloudKeyMissing, (await noKey.EvaluateReadinessAsync(ct)).Status);
        Assert.Equal(ReadinessState.Ready, (await ready.EvaluateReadinessAsync(ct)).Status);
    }

    [Fact]
    public void BuildSetupMessage_adds_preset_voice_and_glossary_when_requested()
    {
        JsonObject setup = GeminiLiveTranslateEngine.BuildSetupMessage(
            "gemini-4-live-translate",
            new SpeechTranslationRequest(
                ReadOnlyMemory<byte>.Empty,
                "ja",
                VoiceMode: SpeechTranslationVoiceMode.Preset,
                PresetVoiceName: "Kore",
                Glossary: "Keep the product name Trackdub in Latin script."));

        JsonNode s = setup["setup"]!;
        Assert.Equal("Kore", s["generationConfig"]!["speechConfig"]!["voiceConfig"]!["prebuiltVoiceConfig"]!["voiceName"]!.GetValue<string>());
        Assert.Contains("Trackdub", s["systemInstruction"]!["parts"]![0]!["text"]!.GetValue<string>());
    }

    private static string AudioPart(byte[] pcm, string? transcript)
    {
        var content = new JsonObject
        {
            ["modelTurn"] = new JsonObject
            {
                ["parts"] = new JsonArray(new JsonObject
                {
                    ["inlineData"] = new JsonObject
                    {
                        ["mimeType"] = "audio/pcm;rate=24000",
                        ["data"] = Convert.ToBase64String(pcm),
                    },
                }),
            },
        };
        if (transcript is not null)
        {
            content["outputTranscription"] = new JsonObject { ["text"] = transcript };
        }

        return new JsonObject { ["serverContent"] = content }.ToJsonString();
    }

    /// <summary>
    /// In-memory WebSocket: hands out scripted server messages in order, records client
    /// messages, and blocks (until cancelled) once the script runs out, like a quiet server.
    /// </summary>
    private sealed class ScriptedWebSocket(params string[] serverMessages) : WebSocket
    {
        private readonly Queue<byte[]> script = new(serverMessages.Select(Encoding.UTF8.GetBytes));
        private readonly Channel<bool> never = Channel.CreateUnbounded<bool>();
        private WebSocketState state = WebSocketState.Open;

        public List<JsonNode> Sent { get; } = [];

        public override WebSocketCloseStatus? CloseStatus => state == WebSocketState.Closed ? WebSocketCloseStatus.NormalClosure : null;

        public override string? CloseStatusDescription => null;

        public override WebSocketState State => state;

        public override string? SubProtocol => null;

        public override void Abort() => state = WebSocketState.Aborted;

        public override Task CloseAsync(WebSocketCloseStatus closeStatus, string? statusDescription, CancellationToken cancellationToken)
        {
            state = WebSocketState.Closed;
            return Task.CompletedTask;
        }

        public override Task CloseOutputAsync(WebSocketCloseStatus closeStatus, string? statusDescription, CancellationToken cancellationToken)
            => CloseAsync(closeStatus, statusDescription, cancellationToken);

        public override void Dispose() => state = WebSocketState.Closed;

        public override async Task<WebSocketReceiveResult> ReceiveAsync(ArraySegment<byte> buffer, CancellationToken cancellationToken)
        {
            if (script.Count == 0)
            {
                await never.Reader.ReadAsync(cancellationToken).ConfigureAwait(false);
            }

            byte[] next = script.Dequeue();
            next.CopyTo(buffer.Array!, buffer.Offset);
            return new WebSocketReceiveResult(next.Length, WebSocketMessageType.Text, endOfMessage: true);
        }

        public override Task SendAsync(ArraySegment<byte> buffer, WebSocketMessageType messageType, bool endOfMessage, CancellationToken cancellationToken)
        {
            Sent.Add(JsonNode.Parse(buffer.AsSpan())!);
            return Task.CompletedTask;
        }
    }

    private sealed class StaticCloudEgressConsentService(bool consented) : ICloudEgressConsentService
    {
        public Task<bool> HasConsentAsync(string consentKey, CancellationToken ct = default) => Task.FromResult(consented);

        public IReadOnlyList<string> GetRequiredConsentKeys(string stageName, string? modelAlias) => [];

        public Task SetConsentAsync(string consentKey, bool consented, CancellationToken ct = default) => Task.CompletedTask;
    }

    private sealed class StaticCloudApiKeyProvider(string? apiKey) : ICloudApiKeyProvider
    {
        public Task<string?> GetApiKeyAsync(string providerKey, CancellationToken cancellationToken) => Task.FromResult(apiKey);
    }
}
