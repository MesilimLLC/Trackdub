using BenchmarkDotNet.Attributes;
using Microsoft.ML.OnnxRuntimeGenAI;

namespace Trackdub.Benchmarks.Micro;

/// <summary>
/// Opt-in ONNX Runtime GenAI benchmark for an instruct-model directory (contains genai_config.json),
/// e.g. an Aion 1.0 Instruct ONNX export. Set TRACKDUB_BDN_GENAI_MODEL to the model directory;
/// optionally TRACKDUB_BDN_GENAI_EP (cpu default; any GenAI provider name such as cuda, which
/// needs the matching GenAI native runtime deployed), TRACKDUB_BDN_GENAI_PROMPT (used verbatim;
/// pass a chat-formatted prompt for instruct models) and TRACKDUB_BDN_GENAI_DECODE_TOKENS.
/// Measures time to first token (prefill + first decode step) and steady-state decode of a fixed
/// token count. Model, tokenizer and prompt encoding stay outside the measured methods;
/// the per-iteration Generator is created in IterationSetup because each TTFT sample needs a
/// fresh sequence. GenAI completes prefill eagerly inside AppendTokenSequences, so the TTFT
/// method measures append + first GenerateNextToken. The decode benchmark floors min_length so
/// EOS cannot stop generation early and fails loudly if the model still stops before the fixed
/// token count. Non-CPU providers need the matching GenAI native pair deployed: this project
/// flows both the CPU and CUDA GenAI packages transitively, and NuGet deploys one same-named
/// onnxruntime.dll/onnxruntime-genai.dll pair (the CPU flavor), so e.g. cuda fails in
/// GlobalSetup with "CUDA execution provider is not enabled in this build" until the CUDA
/// pair is swapped in (production uses GenAiNativeRuntimeSelection for this). Intentionally
/// not part of the default local or pull-request filter; CI opts in per class like
/// OnnxModelBenchmarks.
/// </summary>
[BenchmarkCategory("Onnx")]
[MemoryDiagnoser]
public class GenAiModelBenchmarks
{
    private const string ModelDirectoryEnvVar = "TRACKDUB_BDN_GENAI_MODEL";
    private const string EpEnvVar = "TRACKDUB_BDN_GENAI_EP";
    private const string PromptEnvVar = "TRACKDUB_BDN_GENAI_PROMPT";
    private const string DecodeTokensEnvVar = "TRACKDUB_BDN_GENAI_DECODE_TOKENS";
    private const int DefaultDecodeTokens = 64;
    private const double RepetitionPenalty = 1.1; // matches PhiGenAiTranslationEngine

    private const string DefaultPrompt =
        "Condense the following dubbing script line so it can be spoken in about 3 seconds (roughly 8 words). " +
        "Keep the meaning. Line: 'I think what we need to do here is to carefully consider all of the available " +
        "options before we make any final decisions.' Output only the condensed line.";

    private Model model = null!;
    private Tokenizer tokenizer = null!;
    private string prompt = null!;
    private int promptTokenCount;
    private int decodeTokens;

    private Sequences? iterationSequences;
    private GeneratorParams? iterationParams;
    private Generator? iterationGenerator;

    [GlobalSetup]
    public void Setup()
    {
        string modelDirectory = RequireEnvironmentVariable(ModelDirectoryEnvVar);
        if (!File.Exists(Path.Join(modelDirectory, "genai_config.json")))
        {
            throw new FileNotFoundException(
                "The opt-in GenAI benchmark model directory has no genai_config.json.", modelDirectory);
        }

        string ep = (Environment.GetEnvironmentVariable(EpEnvVar) ?? "cpu").Trim().ToLowerInvariant();
        model = ep == "cpu" ? new Model(modelDirectory) : CreateModelWithProvider(modelDirectory, ep);
        tokenizer = new Tokenizer(model);
        prompt = Environment.GetEnvironmentVariable(PromptEnvVar) ?? DefaultPrompt;
        decodeTokens = ParsePositiveIntEnvVar(DecodeTokensEnvVar, DefaultDecodeTokens);

        using Sequences sequences = tokenizer.Encode(prompt);
        if (sequences.NumSequences == 0)
        {
            throw new InvalidOperationException("The opt-in GenAI benchmark prompt encoded to zero sequences.");
        }
        promptTokenCount = sequences[0].Length;
    }

    [GlobalCleanup]
    public void Cleanup()
    {
        iterationGenerator?.Dispose();
        iterationParams?.Dispose();
        iterationSequences?.Dispose();
        tokenizer.Dispose();
        model.Dispose();
    }

    [IterationSetup(Target = nameof(TimeToFirstToken))]
    public void TimeToFirstTokenSetup() => PrepareIteration(promptTokenCount + 1, appendInSetup: false, minLength: 0);

    [IterationCleanup(Target = nameof(TimeToFirstToken))]
    public void TimeToFirstTokenCleanup() => CleanupIteration();

    [Benchmark(Description = "TTFT: prompt append (prefill) + first token, incl. generator setup")]
    public int TimeToFirstToken()
    {
        iterationGenerator!.AppendTokenSequences(iterationSequences!);
        iterationGenerator.GenerateNextToken();
        return iterationGenerator.GetSequence(0).Length;
    }

    [IterationSetup(Target = nameof(Decode))]
    public void DecodeSetup() => PrepareIteration(
        promptTokenCount + decodeTokens + 1, appendInSetup: true, minLength: promptTokenCount + decodeTokens + 1);

    [IterationCleanup(Target = nameof(Decode))]
    public void DecodeCleanup() => CleanupIteration();

    [Benchmark(Description = "Steady-state decode of a fixed token count (prefill excluded)")]
    public int Decode()
    {
        int generated = 0;
        while (generated < decodeTokens && !iterationGenerator!.IsDone())
        {
            iterationGenerator.GenerateNextToken();
            generated++;
        }
        if (generated < decodeTokens)
        {
            // Fail loudly rather than measure fewer tokens: the prompt must generate at
            // least decodeTokens tokens (min_length is set to enforce this; if the model
            // still stops early, raise TRACKDUB_BDN_GENAI_DECODE_TOKENS handling or use a
            // longer-form prompt via TRACKDUB_BDN_GENAI_PROMPT).
            throw new InvalidOperationException(
                $"Generator stopped after {generated} of {decodeTokens} decode tokens.");
        }
        return iterationGenerator!.GetSequence(0).Length;
    }

    /// <summary>
    /// Creates the per-iteration generator state. With <paramref name="appendInSetup"/> false
    /// (TTFT) the append happens inside the measured method; with it true (decode) the setup
    /// appends and generates the first token so the measured loop is steady-state decode only.
    /// <paramref name="minLength"/> floors the total sequence length so EOS cannot stop the
    /// decode benchmark early (0 leaves the model default).
    /// </summary>
    private void PrepareIteration(int maxLength, bool appendInSetup, int minLength)
    {
        iterationSequences = tokenizer.Encode(prompt);
        iterationParams = new GeneratorParams(model);
        iterationParams.SetSearchOption("max_length", (double)maxLength);
        if (minLength > 0)
        {
            iterationParams.SetSearchOption("min_length", (double)minLength);
        }
        iterationParams.SetSearchOption("repetition_penalty", RepetitionPenalty);
        iterationGenerator = new Generator(model, iterationParams);
        if (appendInSetup)
        {
            iterationGenerator.AppendTokenSequences(iterationSequences);
            iterationGenerator.GenerateNextToken();
        }
    }

    private void CleanupIteration()
    {
        iterationGenerator?.Dispose();
        iterationParams?.Dispose();
        iterationSequences?.Dispose();
        iterationGenerator = null;
        iterationParams = null;
        iterationSequences = null;
    }

    private static Model CreateModelWithProvider(string modelDirectory, string ep)
    {
        // Mirrors GenAiModelPool: ClearProviders + AppendProvider with the GenAI provider
        // names (GenAiExecutionProviderNames: cpu, cuda, dml, ...).
        using var config = new Config(modelDirectory);
        config.ClearProviders();
        config.AppendProvider(ep);
        return new Model(config);
    }

    private static string RequireEnvironmentVariable(string variableName)
    {
        string? value = Environment.GetEnvironmentVariable(variableName);
        return string.IsNullOrWhiteSpace(value)
            ? throw new InvalidOperationException(
                $"Set {variableName} to run the opt-in GenAI model benchmark.")
            : value;
    }

    private static int ParsePositiveIntEnvVar(string variableName, int defaultValue)
    {
        string? value = Environment.GetEnvironmentVariable(variableName);
        if (string.IsNullOrWhiteSpace(value))
        {
            return defaultValue;
        }
        if (!int.TryParse(value, System.Globalization.NumberStyles.Integer,
                System.Globalization.CultureInfo.InvariantCulture, out int result) || result < 1)
        {
            throw new InvalidOperationException(
                $"Invalid {variableName} '{value}'; expected a positive integer.");
        }
        return result;
    }
}
