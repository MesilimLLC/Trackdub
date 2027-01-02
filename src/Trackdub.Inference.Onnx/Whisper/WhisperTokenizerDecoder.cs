using System.Text;
using System.Text.Json;

namespace Trackdub.Inference.Onnx.Whisper;

internal sealed class WhisperTokenizerDecoder
{
    private readonly IReadOnlyDictionary<int, string> tokenTextById;
    private readonly IReadOnlySet<int> suppressedTokens;
    private readonly IReadOnlySet<int> firstStepSuppressedTokens;
    private readonly IReadOnlySet<int> languageTokenIds;
    private readonly IReadOnlyDictionary<char, byte> byteDecoder;
    private readonly int decoderStartToken;
    private readonly int endOfTranscriptToken;
    private readonly int? transcribeToken;
    private readonly int? noTimestampsToken;
    private readonly int timestampBeginToken;

    private WhisperTokenizerDecoder(
        IReadOnlyDictionary<int, string> tokenTextById,
        WhisperModelConfig config,
        IReadOnlySet<int> languageTokenIds,
        IReadOnlyDictionary<char, byte> byteDecoder,
        int? transcribeToken,
        int? noTimestampsToken,
        int timestampBeginToken)
    {
        this.tokenTextById = tokenTextById;
        suppressedTokens = new HashSet<int>(config.SuppressTokens);
        var firstStep = new HashSet<int>(suppressedTokens);
        firstStep.UnionWith(config.BeginSuppressTokens);
        firstStepSuppressedTokens = firstStep;
        this.languageTokenIds = languageTokenIds;
        this.byteDecoder = byteDecoder;
        decoderStartToken = config.DecoderStartTokenId;
        endOfTranscriptToken = config.EndOfTranscriptTokenId;
        this.transcribeToken = transcribeToken;
        this.noTimestampsToken = noTimestampsToken;
        this.timestampBeginToken = timestampBeginToken;
    }

    public int DecoderStartToken => decoderStartToken;

    public int EndOfTranscriptToken => endOfTranscriptToken;

    public int TimestampBeginToken => timestampBeginToken;

    public IReadOnlySet<int> GetSuppressedTokens(bool isFirstOutputToken) =>
        isFirstOutputToken ? firstStepSuppressedTokens : suppressedTokens;

    public IReadOnlySet<int> LanguageTokenIds => languageTokenIds;

    public static async Task<WhisperTokenizerDecoder> LoadAsync(string modelRootPath)
    {
        string tokenizerConfigPath = Path.Join(modelRootPath, "tokenizer_config.json");
        string vocabPath = Path.Join(modelRootPath, "vocab.json");
        string configPath = Path.Join(modelRootPath, "config.json");

        if (!File.Exists(vocabPath))
        {
            throw new FileNotFoundException("Whisper vocabulary was not found.", vocabPath);
        }

        Dictionary<int, string> tokenTextById = await LoadTokenTextsAsync(vocabPath).ConfigureAwait(false);
        WhisperModelConfig config = await LoadConfigAsync(modelRootPath, configPath).ConfigureAwait(false);

        if (File.Exists(tokenizerConfigPath))
        {
            string tokenizerConfigText = await File.ReadAllTextAsync(tokenizerConfigPath).ConfigureAwait(false);
            using JsonDocument tokenizerConfig = JsonDocument.Parse(tokenizerConfigText);
            if (tokenizerConfig.RootElement.TryGetProperty("added_tokens_decoder", out JsonElement decoderElement))
            {
                foreach (JsonProperty property in decoderElement.EnumerateObject())
                {
                    if (!int.TryParse(property.Name, out int tokenId))
                    {
                        continue;
                    }

                    if (property.Value.TryGetProperty("content", out JsonElement contentElement))
                    {
                        tokenTextById[tokenId] = contentElement.GetString() ?? string.Empty;
                    }
                }
            }
        }

        string addedTokensPath = Path.Join(modelRootPath, "added_tokens.json");
        if (File.Exists(addedTokensPath))
        {
            string addedTokensText = await File.ReadAllTextAsync(addedTokensPath).ConfigureAwait(false);
            using JsonDocument addedTokensDoc = JsonDocument.Parse(addedTokensText);
            if (addedTokensDoc.RootElement.ValueKind is JsonValueKind.Object)
            {
                foreach (JsonProperty property in addedTokensDoc.RootElement.EnumerateObject())
                {
                    if (property.Value.TryGetInt32(out int tokenId) && !tokenTextById.ContainsKey(tokenId))
                    {
                        tokenTextById[tokenId] = property.Name;
                    }
                }
            }
        }

        // Resolve <|0.00|> after added_tokens_decoder is merged: large-v3 places <|0.00|> at 50365 (not 50364).
        int timestampBeginToken = tokenTextById
            .Where(static pair => pair.Value.Equals("<|0.00|>", StringComparison.Ordinal))
            .Select(static pair => pair.Key)
            .DefaultIfEmpty(50364)
            .First();

        HashSet<int> languageTokenIds = tokenTextById
            .Where(static pair => IsLanguageTokenText(pair.Value))
            .Select(static pair => pair.Key)
            .ToHashSet();

        int? transcribeToken = FindTokenId(tokenTextById, "<|transcribe|>");
        int? noTimestampsToken = FindTokenId(tokenTextById, "<|notimestamps|>");

        return new WhisperTokenizerDecoder(
            tokenTextById,
            config,
            languageTokenIds,
            BuildByteDecoder(),
            transcribeToken,
            noTimestampsToken,
            timestampBeginToken);
    }

    public IReadOnlyList<int> BuildTranscriptionPrompt(int? languageTokenId)
    {
        var promptTokens = new List<int>(capacity: 4)
        {
            decoderStartToken
        };

        if (languageTokenId is int languageToken &&
            languageTokenIds.Contains(languageToken))
        {
            promptTokens.Add(languageToken);
        }

        if (transcribeToken is int taskToken)
        {
            promptTokens.Add(taskToken);
        }

        if (noTimestampsToken is int timestampsToken)
        {
            promptTokens.Add(timestampsToken);
        }

        return promptTokens;
    }

    public string? TryGetLanguageCode(int? languageTokenId)
    {
        if (languageTokenId is not int tokenId ||
            !languageTokenIds.Contains(tokenId) ||
            !tokenTextById.TryGetValue(tokenId, out string? tokenText) ||
            !IsLanguageTokenText(tokenText))
        {
            return null;
        }

        return tokenText[2..^2];
    }

    public int? TryGetLanguageTokenId(string? languageCode)
    {
        if (string.IsNullOrWhiteSpace(languageCode))
        {
            return null;
        }

        string tokenText = $"<|{languageCode.Trim().ToLowerInvariant()}|>";
        return FindTokenId(tokenTextById, tokenText);
    }

    public string DecodeText(IEnumerable<int> tokenIds)
    {
        var bytes = new List<byte>();
        foreach (int tokenId in tokenIds)
        {
            if (tokenId >= timestampBeginToken || tokenId == endOfTranscriptToken)
            {
                continue;
            }

            if (!tokenTextById.TryGetValue(tokenId, out string? tokenText))
            {
                continue;
            }

            if (tokenText.StartsWith("<|", StringComparison.Ordinal) &&
                tokenText.EndsWith("|>", StringComparison.Ordinal))
            {
                continue;
            }

            foreach (char ch in tokenText)
            {
                if (byteDecoder.TryGetValue(ch, out byte decodedByte))
                {
                    bytes.Add(decodedByte);
                }
            }
        }

        return Encoding.UTF8.GetString(bytes.ToArray()).Trim();
    }

    private static async Task<Dictionary<int, string>> LoadTokenTextsAsync(string vocabPath)
    {
        string vocabText = await File.ReadAllTextAsync(vocabPath).ConfigureAwait(false);
        using JsonDocument vocabDocument = JsonDocument.Parse(vocabText);
        var tokenTextById = new Dictionary<int, string>();
        foreach (JsonProperty property in vocabDocument.RootElement.EnumerateObject())
        {
            int tokenId = property.Value.GetInt32();
            tokenTextById[tokenId] = property.Name;
        }

        return tokenTextById;
    }

    private static async Task<WhisperModelConfig> LoadConfigAsync(string modelRootPath, string configPath)
    {
        int decoderStartTokenId = 0;
        int endOfTranscriptTokenId = 0;
        List<int> suppressTokens = [];
        List<int> beginSuppressTokens = [];
        bool loadedAny = false;

        if (File.Exists(configPath))
        {
            string configText = await File.ReadAllTextAsync(configPath).ConfigureAwait(false);
            using JsonDocument document = JsonDocument.Parse(configText);
            JsonElement root = document.RootElement;

            decoderStartTokenId = root.GetProperty("decoder_start_token_id").GetInt32();
            endOfTranscriptTokenId = root.GetProperty("eos_token_id").GetInt32();
            suppressTokens = ReadIntArray(root, "suppress_tokens");
            beginSuppressTokens = ReadIntArray(root, "begin_suppress_tokens");
            loadedAny = true;
        }

        // Hugging Face Whisper large-v3 exports store authoritative decoder_start_token_id,
        // eos_token_id, and suppress lists in generation_config.json (config.json often retains
        // stale base IDs such as 50257/50256 instead of 50258/50257, and DIN Deploy exports omit config.json).
        string genConfigPath = Path.Join(modelRootPath, "generation_config.json");
        if (File.Exists(genConfigPath))
        {
            loadedAny = true;
            string genConfigText = await File.ReadAllTextAsync(genConfigPath).ConfigureAwait(false);
            using JsonDocument genDoc = JsonDocument.Parse(genConfigText);
            JsonElement genRoot = genDoc.RootElement;
            if (genRoot.TryGetProperty("decoder_start_token_id", out JsonElement genStart) &&
                genStart.ValueKind is JsonValueKind.Number &&
                genStart.TryGetInt32(out int genStartId))
            {
                decoderStartTokenId = genStartId;
            }
            if (genRoot.TryGetProperty("eos_token_id", out JsonElement genEos) &&
                genEos.ValueKind is JsonValueKind.Number &&
                genEos.TryGetInt32(out int genEosId))
            {
                endOfTranscriptTokenId = genEosId;
            }
            List<int> genSuppress = ReadIntArray(genRoot, "suppress_tokens");
            if (genSuppress.Count > 0)
            {
                suppressTokens = genSuppress;
            }
            List<int> genBeginSuppress = ReadIntArray(genRoot, "begin_suppress_tokens");
            if (genBeginSuppress.Count > 0)
            {
                beginSuppressTokens = genBeginSuppress;
            }
        }

        if (!loadedAny)
        {
            throw new FileNotFoundException("Neither config.json nor generation_config.json was found.", configPath);
        }

        return new WhisperModelConfig(
            decoderStartTokenId,
            endOfTranscriptTokenId,
            suppressTokens,
            beginSuppressTokens);
    }

    private static List<int> ReadIntArray(JsonElement root, string propertyName) =>
        root.TryGetProperty(propertyName, out JsonElement element) && element.ValueKind is JsonValueKind.Array
            ? element.EnumerateArray().Select(static item => item.GetInt32()).ToList()
            : [];

    private static int? FindTokenId(IReadOnlyDictionary<int, string> tokenTextById, string tokenText)
    {
        foreach ((int tokenId, string value) in tokenTextById)
        {
            if (value.Equals(tokenText, StringComparison.Ordinal))
            {
                return tokenId;
            }
        }

        return null;
    }

    private static bool IsLanguageTokenText(string tokenText)
    {
        if (!tokenText.StartsWith("<|", StringComparison.Ordinal) ||
            !tokenText.EndsWith("|>", StringComparison.Ordinal))
        {
            return false;
        }

        string inner = tokenText[2..^2];
        return inner.Length is >= 2 and <= 5 &&
               inner.All(static ch => ch is >= 'a' and <= 'z');
    }

    private static IReadOnlyDictionary<char, byte> BuildByteDecoder()
    {
        List<int> byteValues =
        [
            .. Enumerable.Range(33, 94),
            .. Enumerable.Range(161, 12),
            .. Enumerable.Range(174, 82)
        ];

        List<int> unicodeValues = [.. byteValues];
        int extra = 0;
        for (int byteValue = 0; byteValue < 256; byteValue++)
        {
            if (byteValues.Contains(byteValue))
            {
                continue;
            }

            byteValues.Add(byteValue);
            unicodeValues.Add(256 + extra);
            extra++;
        }

        var decoder = new Dictionary<char, byte>(byteValues.Count);
        for (int index = 0; index < byteValues.Count; index++)
        {
            decoder[(char)unicodeValues[index]] = (byte)byteValues[index];
        }

        return decoder;
    }

    private sealed record WhisperModelConfig(
        int DecoderStartTokenId,
        int EndOfTranscriptTokenId,
        IReadOnlyList<int> SuppressTokens,
        IReadOnlyList<int> BeginSuppressTokens);
}
