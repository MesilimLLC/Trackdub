using System.Diagnostics;
using System.Globalization;
using System.Reflection;
using System.Text.Json;
using Microsoft.ML.OnnxRuntimeGenAI;
#if WINML_FLAVOR
using Microsoft.Windows.AI.MachineLearning;
#endif

// Experimental spike: evaluates an ONNX Runtime GenAI instruct model (candidate:
// Microsoft Aion 1.0 Instruct 2.3B) as an on-device text stage for Trackdub, e.g. the
// translation condensation pass. Measures model load, time to first token, decode
// throughput and peak working set on one execution provider per process, and runs a
// fixed condensation probe set for qualitative comparison against the GenAI models
// Trackdub already bundles (Phi-3.5/Phi-4 mini, Qwen). Not production code.
//
// EP selection mirrors GenAiModelPool: the CPU device loads the model directory
// directly; other providers go through Config.ClearProviders/AppendProvider.
internal static class Program
{
    private const int DefaultMaxNewTokens = 256;
    private const int DefaultRuns = 5;
    private const int DefaultWarmup = 1;
    private const double RepetitionPenalty = 1.1; // matches PhiGenAiTranslationEngine

    // Fixed identity block from the model's chat_template.jinja; --system appends extra
    // system content after it, the same slot the template gives a leading system message.
    private const string ModelIdentity = "You are Aion Instruct, a large language model trained by Microsoft.";
    private const string KnowledgeCutoff = "2025-12";

    private const string DefaultPrompt =
        "Condense the following dubbing script line so it can be spoken in about 3 seconds (roughly 8 words). " +
        "Keep the meaning. Line: 'I think what we need to do here is to carefully consider all of the available " +
        "options before we make any final decisions.' Output only the condensed line.";

    public static int Main(string[] args)
    {
        try
        {
            if (args.Length >= 2 && args[0] == "run")
                return Run(RunArgs.Parse(args.Skip(1).ToArray()));
            if (args.Length >= 2 && args[0] == "probe")
                return Probe(ProbeArgs.Parse(args.Skip(1).ToArray()));
        }
        catch (ArgumentException ex)
        {
            Console.Error.WriteLine($"Error: {ex.Message}");
        }
        catch (Exception ex)
        {
            Console.Error.WriteLine($"Failed: {ex}");
            return 1;
        }
        Console.Error.WriteLine("""
            Usage:
              AionInstructSpike run <model-dir> --ep cpu|cuda|dml|nvtensorrtx [--prompt-text text | --prompt-file path]
                                  [--system text] [--prompt-format aion|phi|raw] [--ep-option name=value] [--max-new-tokens N]
                                  [--runs N] [--warmup N] [--out dir]
              AionInstructSpike probe <model-dir> --ep cpu|cuda|dml|nvtensorrtx [--prompt-format aion|phi|raw] [--ep-option name=value]
                                  [--max-new-tokens N] [--out dir]

            <model-dir> is an ONNX Runtime GenAI model directory (contains genai_config.json),
            e.g. an Aion 1.0 Instruct ONNX export. The GenAI native flavor (Cpu or Cuda) is fixed
            at build time via -p:GenAiFlavor; --ep selects the provider inside that flavor.
            --prompt-format selects the chat template: aion (identity/cutoff/date system block,
            default), phi (Phi-3.5-style role tags with newlines), raw (prompt used verbatim).
            --system appends extra system content (aion: after the identity block; phi: system turn).
            --ep-option sets a provider option, e.g. enable_graph_capture=0 for dml.
            nvtensorrtx requires the WinML flavor and registers the catalog EP (may download it).
            """);
        return 2;
    }

    private static int Run(RunArgs a)
    {
        string prompt = ResolvePrompt(a);
        var process = Process.GetCurrentProcess();

        var loadWatch = Stopwatch.StartNew();
        using Model model = LoadModel(a.ModelDir, a.Ep, a.EpOptions);
        loadWatch.Stop();
        using var tokenizer = new Tokenizer(model);
        long peakAfterLoad = process.PeakWorkingSet64;

        for (int i = 0; i < a.Warmup; i++)
            GenerateOnce(model, tokenizer, prompt, a.MaxNewTokens);

        var rounds = new List<RoundReport>();
        string? lastText = null;
        long peakDuringGeneration = peakAfterLoad;
        for (int i = 0; i < a.Runs; i++)
        {
            GenerationResult r = GenerateOnce(model, tokenizer, prompt, a.MaxNewTokens);
            lastText = r.Text;
            peakDuringGeneration = Math.Max(peakDuringGeneration, process.PeakWorkingSet64);
            double totalMs = r.TtftMs + r.DecodeMs;
            double decodeTokensPerSec = r.NewTokens > 1 && r.DecodeMs > 0
                ? (r.NewTokens - 1) / (r.DecodeMs / 1000.0)
                : 0.0;
            rounds.Add(new RoundReport(i + 1, r.TtftMs, r.DecodeMs, totalMs, r.PromptTokens, r.NewTokens, decodeTokensPerSec));
            Console.WriteLine(
                $"round {i + 1}: ttft {r.TtftMs:F0} ms, decode {r.DecodeMs:F0} ms, " +
                $"{r.NewTokens} new tokens, {decodeTokensPerSec:F1} decode tokens/s");
        }

        var report = new RunReport(
            SchemaVersion: 1,
            TimestampUtc: DateTime.UtcNow.ToString("O", CultureInfo.InvariantCulture),
            ModelDir: Path.GetFullPath(a.ModelDir),
            ExecutionProvider: a.Ep,
            GenAiFlavor: GetGenAiFlavor(),
            GenAiManagedVersion: GetGenAiManagedVersion(),
            LoadMs: loadWatch.Elapsed.TotalMilliseconds,
            PeakWorkingSetAfterLoadBytes: peakAfterLoad,
            PeakWorkingSetProcessLifetimeBytes: peakDuringGeneration,
            Prompt: prompt,
            MaxNewTokens: a.MaxNewTokens,
            WarmupRuns: a.Warmup,
            Rounds: rounds,
            MedianTtftMs: Median(rounds.Select(r => r.TtftMs)),
            MedianDecodeTokensPerSec: Median(rounds.Select(r => r.DecodeTokensPerSec)),
            LastOutput: lastText ?? string.Empty);

        string outDir = a.OutDir ?? "aion-spike-out";
        Directory.CreateDirectory(outDir);
        string reportPath = Path.Join(outDir, "run-report.json");
        File.WriteAllText(reportPath, JsonSerializer.Serialize(report, new JsonSerializerOptions { WriteIndented = true }));

        Console.WriteLine();
        Console.WriteLine($"model: {report.ModelDir}");
        Console.WriteLine($"ep: {a.Ep} (GenAI flavor {report.GenAiFlavor}, managed {report.GenAiManagedVersion})");
        Console.WriteLine($"load: {report.LoadMs:F0} ms; peak WS after load: {peakAfterLoad / (1024.0 * 1024):F0} MiB; process-lifetime peak: {peakDuringGeneration / (1024.0 * 1024):F0} MiB");
        Console.WriteLine($"ttft ms over {a.Runs} rounds: median {report.MedianTtftMs:F0} (min {rounds.Min(r => r.TtftMs):F0}, max {rounds.Max(r => r.TtftMs):F0})");
        Console.WriteLine($"decode tokens/s: median {report.MedianDecodeTokensPerSec:F1} (min {rounds.Min(r => r.DecodeTokensPerSec):F1}, max {rounds.Max(r => r.DecodeTokensPerSec):F1})");
        Console.WriteLine($"report: {Path.GetFullPath(reportPath)}");
        Console.WriteLine();
        Console.WriteLine("last output:");
        Console.WriteLine(lastText);
        return 0;
    }

    private static int Probe(ProbeArgs a)
    {
        var process = Process.GetCurrentProcess();
        using Model model = LoadModel(a.ModelDir, a.Ep, a.EpOptions);
        using var tokenizer = new Tokenizer(model);

        // One warmup on a throwaway prompt so the measured cases see a warm model.
        GenerateOnce(model, tokenizer, BuildChatPrompt(a.PromptFormat, "", "Reply with exactly: OK"), 8);

        var results = new List<ProbeResult>();
        foreach (ProbeCase c in ProbeCases)
        {
            string prompt = BuildChatPrompt(a.PromptFormat, "", c.User);
            GenerationResult r = GenerateOnce(model, tokenizer, prompt, a.MaxNewTokens);
            results.Add(new ProbeResult(c.Name, c.User, r.Text, r.PromptTokens, r.NewTokens, r.TtftMs, r.DecodeMs));
            Console.WriteLine($"{c.Name}: ttft {r.TtftMs:F0} ms, {r.NewTokens} tokens, decode {r.DecodeMs:F0} ms");
            Console.WriteLine($"  output: {r.Text}");
        }

        string outDir = a.OutDir ?? "aion-spike-out";
        Directory.CreateDirectory(outDir);
        var header = new ProbeHeader(
            SchemaVersion: 2,
            TimestampUtc: DateTime.UtcNow.ToString("O", CultureInfo.InvariantCulture),
            ModelDir: Path.GetFullPath(a.ModelDir),
            ExecutionProvider: a.Ep,
            PromptFormat: a.PromptFormat,
            GenAiFlavor: GetGenAiFlavor(),
            GenAiManagedVersion: GetGenAiManagedVersion(),
            PeakWorkingSetProcessLifetimeBytes: process.PeakWorkingSet64,
            MaxNewTokens: a.MaxNewTokens);
        string jsonPath = Path.Join(outDir, "probe-results.json");
        File.WriteAllText(jsonPath, JsonSerializer.Serialize(new { Header = header, Results = results }, new JsonSerializerOptions { WriteIndented = true }));

        var md = new System.Text.StringBuilder();
        md.AppendLine("# GenAI instruct spike probe results");
        md.AppendLine();
        md.AppendLine($"- Model: `{header.ModelDir}`");
        md.AppendLine($"- EP: `{header.ExecutionProvider}` (GenAI flavor {header.GenAiFlavor}, managed {header.GenAiManagedVersion})");
        md.AppendLine($"- Prompt format: `{header.PromptFormat}`");
        md.AppendLine($"- UTC: {header.TimestampUtc}");
        md.AppendLine($"- Process-lifetime peak working set: {header.PeakWorkingSetProcessLifetimeBytes / (1024.0 * 1024):F0} MiB");
        md.AppendLine();
        md.AppendLine("Qualitative review sheet. Run the same probe against the bundled Phi/Qwen GenAI");
        md.AppendLine("model directories and compare outputs side by side before adopting anything.");
        md.AppendLine();
        foreach (ProbeResult r in results)
        {
            md.AppendLine($"## {r.Name}");
            md.AppendLine();
            md.AppendLine($"Prompt: {r.UserPrompt}");
            md.AppendLine();
            md.AppendLine($"Output: {r.Output}");
            md.AppendLine();
            md.AppendLine($"TTFT {r.TtftMs:F0} ms; {r.NewTokens} new tokens; decode {r.DecodeMs:F0} ms.");
            md.AppendLine();
        }
        string mdPath = Path.Join(outDir, "probe-results.md");
        File.WriteAllText(mdPath, md.ToString());

        Console.WriteLine();
        Console.WriteLine($"json: {Path.GetFullPath(jsonPath)}");
        Console.WriteLine($"review sheet: {Path.GetFullPath(mdPath)}");
        return 0;
    }

    private static Model LoadModel(string modelDir, string ep, IReadOnlyList<string> epOptions)
    {
        if (!File.Exists(Path.Join(modelDir, "genai_config.json")))
            throw new ArgumentException($"'{modelDir}' is not an ONNX Runtime GenAI model directory (genai_config.json not found).");
        string canonical = CanonicalEpName(ep);
        if (canonical == "cpu")
        {
            // Mirrors GenAiModelPool: the CPU device loads the model directory directly.
            return new Model(modelDir);
        }
        if (canonical == "NvTensorRtRtx")
        {
#if WINML_FLAVOR
            EnsureCatalogProviderRegistered("TensorRtRtx");
#else
            throw new ArgumentException(
                "nvtensorrtx is a Windows ML catalog EP and requires the WinML flavor build (-p:GenAiFlavor=WinML).");
#endif
        }
        using var config = new Config(modelDir);
        config.ClearProviders();
        config.AppendProvider(canonical);
        foreach (string option in epOptions)
        {
            int equals = option.IndexOf('=');
            if (equals <= 0)
                throw new ArgumentException($"Invalid --ep-option '{option}'; expected name=value.");
            // e.g. --ep-option enable_graph_capture=0: GenAI defaults DML graph capture ON
            // (src/config.cpp), which fails when not all nodes partition to DML.
            config.SetProviderOption(canonical, option[..equals], option[(equals + 1)..]);
        }
        return new Model(config);
    }

#if WINML_FLAVOR
    // Minimal catalog registration cribbed from WindowsMlExecutionProviderBootstrapper:
    // ensure the provider runtime is ready (downloading it if needed), then register it.
    // Console spike: blocks on the WinRT async operation with a bounded timeout.
    private static void EnsureCatalogProviderRegistered(string nameSubstring)
    {
        var catalog = ExecutionProviderCatalog.GetDefault();
        ExecutionProvider? match = null;
        foreach (ExecutionProvider provider in catalog.FindAllProviders())
        {
            Console.WriteLine($"catalog EP: {provider.Name} [{provider.ReadyState}]");
            if (provider.Name.Contains(nameSubstring, StringComparison.OrdinalIgnoreCase))
                match = provider;
        }
        if (match is null)
            throw new InvalidOperationException($"No Windows ML catalog EP matching '{nameSubstring}' was found.");
        Console.WriteLine($"ensuring {match.Name} (may download the EP runtime)...");
        Task<ExecutionProviderReadyResult> ensureTask = match.EnsureReadyAsync().AsTask();
        if (!ensureTask.Wait(TimeSpan.FromMinutes(5)))
            throw new TimeoutException($"EnsureReadyAsync for {match.Name} timed out after 5 minutes.");
        ExecutionProviderReadyResult ready = ensureTask.Result;
        Console.WriteLine($"ensure result: {ready.Status} {ready.DiagnosticText}");
        if (ready.Status != ExecutionProviderReadyResultState.Success)
            throw new InvalidOperationException($"EnsureReadyAsync for {match.Name} failed: {ready.Status} {ready.DiagnosticText}");
        if (!match.TryRegister())
            throw new InvalidOperationException($"TryRegister failed for {match.Name}.");
        Console.WriteLine($"registered {match.Name}.");
    }
#endif

    private static GenerationResult GenerateOnce(Model model, Tokenizer tokenizer, string prompt, int maxNewTokens)
    {
        using Sequences inputTokens = tokenizer.Encode(prompt);
        if (inputTokens.NumSequences == 0)
            throw new InvalidOperationException("Tokenizer produced no sequences for the prompt.");

        using var generatorParams = new GeneratorParams(model);
        generatorParams.SetSearchOption("max_length", (double)(inputTokens[0].Length + maxNewTokens));
        generatorParams.SetSearchOption("repetition_penalty", RepetitionPenalty);

        using var generator = new Generator(model, generatorParams);

        // Time from before AppendTokenSequences: GenAI computes the prefill eagerly
        // during append, so starting the clock at the first GenerateNextToken would
        // report TTFT ~0 and hide the prefill cost.
        var stopwatch = Stopwatch.StartNew();
        generator.AppendTokenSequences(inputTokens);
        int promptLength = (int)generator.GetSequence(0).Length;

        // TTFT is prefill + first decode step, the standard definition.
        generator.GenerateNextToken();
        stopwatch.Stop();
        double ttftMs = stopwatch.Elapsed.TotalMilliseconds;

        stopwatch.Restart();
        while (!generator.IsDone())
            generator.GenerateNextToken();
        stopwatch.Stop();

        ReadOnlySpan<int> fullSequence = generator.GetSequence(0);
        int newTokens = fullSequence.Length - promptLength;
        string text = tokenizer.Decode(fullSequence[promptLength..]).Trim();
        return new GenerationResult(text, promptLength, newTokens, ttftMs, stopwatch.Elapsed.TotalMilliseconds);
    }

    private static string ResolvePrompt(RunArgs a)
    {
        string user = a.PromptFile is not null
            ? File.ReadAllText(a.PromptFile)
            : a.PromptText ?? DefaultPrompt;
        return BuildChatPrompt(a.Raw ? "raw" : a.PromptFormat, a.System, user);
    }

    // Aion 1.0 Instruct chat template (chat_template.jinja in the model repo): a system
    // block with model identity, knowledge cutoff and current date, closed by <|end|>,
    // then <|user|>content<|end|> turns, closing on <|assistant|> for generation.
    // eos is <|end|> (200020). Extra system content takes the leading-system-message
    // slot: appended after the date line, separated by a blank line.
    // The phi format matches the Phi-3.5 chat_template.jinja: role tag, newline, content,
    // <|end|>, newline; the system turn is omitted when there is no system content.
    private static string BuildChatPrompt(string format, string extraSystem, string user)
    {
        if (string.Equals(format, "raw", StringComparison.OrdinalIgnoreCase))
            return user;
        var sb = new System.Text.StringBuilder();
        if (string.Equals(format, "phi", StringComparison.OrdinalIgnoreCase))
        {
            if (!string.IsNullOrWhiteSpace(extraSystem))
                sb.Append("<|system|>\n").Append(extraSystem).Append("<|end|>\n");
            sb.Append("<|user|>\n").Append(user).Append("<|end|>\n");
            sb.Append("<|assistant|>\n");
            return sb.ToString();
        }
        sb.Append("<|system|>").Append(ModelIdentity);
        sb.Append("\nKnowledge cutoff: ").Append(KnowledgeCutoff);
        sb.Append("\nCurrent date: ").Append(DateTime.Now.ToString("yyyy-MM-dd", CultureInfo.InvariantCulture));
        if (!string.IsNullOrWhiteSpace(extraSystem))
            sb.Append("\n\n").Append(extraSystem);
        sb.Append("<|end|>");
        sb.Append("<|user|>").Append(user).Append("<|end|>");
        sb.Append("<|assistant|>");
        return sb.ToString();
    }

    private static string GetGenAiFlavor() =>
        typeof(Program).Assembly.GetCustomAttributes<AssemblyMetadataAttribute>()
            .FirstOrDefault(m => m.Key == "GenAiFlavor")?.Value ?? "unknown";

    // The GenAI managed assembly stamps 0.0.0.0 in every version field, so read the
    // package version from the deps file instead.
    private static string GetGenAiManagedVersion()
    {
        const string prefix = "Microsoft.ML.OnnxRuntimeGenAI.Managed/";
        string depsPath = Path.Join(AppContext.BaseDirectory, "AionInstructSpike.deps.json");
        if (!File.Exists(depsPath))
            return "unknown";
        using JsonDocument doc = JsonDocument.Parse(File.ReadAllText(depsPath));
        if (doc.RootElement.TryGetProperty("libraries", out JsonElement libraries))
        {
            foreach (JsonProperty lib in libraries.EnumerateObject())
            {
                if (lib.Name.StartsWith(prefix, StringComparison.Ordinal))
                    return lib.Name[prefix.Length..];
            }
        }
        return "unknown";
    }

    private static double Median(IEnumerable<double> values)
    {
        double[] sorted = values.OrderBy(v => v).ToArray();
        if (sorted.Length == 0)
            return 0.0;
        int mid = sorted.Length / 2;
        return sorted.Length % 2 == 1 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2.0;
    }

    private static string Next(string[] args, ref int i, string option)
    {
        if (i + 1 >= args.Length)
            throw new ArgumentException($"Option {option} requires a value.");
        i++;
        return args[i];
    }

    private sealed record GenerationResult(string Text, int PromptTokens, int NewTokens, double TtftMs, double DecodeMs);

    private sealed record RoundReport(int Round, double TtftMs, double DecodeMs, double TotalMs, int PromptTokens, int NewTokens, double DecodeTokensPerSec);

    private sealed record RunReport(
        int SchemaVersion, string TimestampUtc, string ModelDir, string ExecutionProvider, string GenAiFlavor,
        string GenAiManagedVersion, double LoadMs, long PeakWorkingSetAfterLoadBytes, long PeakWorkingSetProcessLifetimeBytes,
        string Prompt, int MaxNewTokens, int WarmupRuns, IReadOnlyList<RoundReport> Rounds,
        double MedianTtftMs, double MedianDecodeTokensPerSec, string LastOutput);

    private sealed record ProbeCase(string Name, string User);

    private sealed record ProbeResult(string Name, string UserPrompt, string Output, int PromptTokens, int NewTokens, double TtftMs, double DecodeMs);

    private sealed record ProbeHeader(
        int SchemaVersion, string TimestampUtc, string ModelDir, string ExecutionProvider, string PromptFormat,
        string GenAiFlavor, string GenAiManagedVersion, long PeakWorkingSetProcessLifetimeBytes, int MaxNewTokens);

    // Fixed probe set for the Trackdub condensation use case: instruction following,
    // fact preservation, multilingual cases (Aion is English-dominant), reading-level
    // rewrite and hard constraints. Append-only: never modify or reorder existing cases,
    // so runs stay comparable across models and dates.
    private static readonly ProbeCase[] ProbeCases =
    [
        new("condense-en-window",
            "Condense the following dubbing script line so it can be spoken in about 3 seconds (roughly 8 words). Keep the meaning. Line: 'I think what we need to do here is to carefully consider all of the available options before we make any final decisions.' Output only the condensed line."),
        new("condense-preserve-facts",
            "Condense to at most 12 words. Do not drop any numbers or names. Line: 'In 2024, director Ava DuVernay said the 42 million dollar budget was spent across 3 continents over 18 months.' Output only the condensed line."),
        new("condense-es-window",
            "Resume la siguiente línea en máximo 10 palabras para que quepa en una ventana de voz de 3 segundos. Línea: 'Creo que lo que debemos hacer aquí es considerar cuidadosamente todas las opciones disponibles antes de tomar cualquier decisión final.' Escribe solo la línea resumida."),
        new("reading-level",
            "Rewrite this line at a 6th-grade reading level, keeping it under 15 words: 'The aforementioned methodology utilizes a decentralized approach to facilitate asynchronous collaboration among distributed stakeholders.' Output only the rewritten line."),
        new("char-budget",
            "Shorten this subtitle line to at most 42 characters. Line: 'We should probably leave before the roads get too crowded.' Output only the shortened line."),
        new("condense-preserve-name",
            "Condense to at most 10 words. You must keep the person's name. Line: 'Doctor Sarah Chen announced the results at the conference yesterday.' Output only the condensed line."),
        new("no-additions",
            "Rewrite this line in at most 8 words. Do not add any words, punctuation or quotation marks that are not in the original. Line: 'The meeting starts at noon.' Output only the rewritten line."),
        new("condense-de-window",
            "Fasse den folgenden Satz in höchstens 8 Wörtern zusammen. Satz: 'Wir sollten die verfügbaren Optionen sorgfältig prüfen, bevor wir eine endgültige Entscheidung treffen.' Gib nur den zusammengefassten Satz aus."),
        new("number-fidelity",
            "Condense to at most 10 words. Keep every number exactly as written. Line: 'The recipe calls for 2.5 cups of flour, 300 grams of sugar, and 45 minutes of baking at 180 degrees.' Output only the condensed line."),
        new("speaker-attribution",
            "Condense to at most 12 words. Keep who said what. Line: 'Maria told John that the train leaves at platform 7 at 6 PM.' Output only the condensed line."),
    ];

    private sealed class RunArgs
    {
        public string ModelDir = "";
        public string Ep = "cpu";
        public string? PromptText;
        public string? PromptFile;
        public string System = "";
        public string PromptFormat = "aion";
        public List<string> EpOptions = new();
        public bool Raw;
        public int MaxNewTokens = DefaultMaxNewTokens;
        public int Runs = DefaultRuns;
        public int Warmup = DefaultWarmup;
        public string? OutDir;

        public static RunArgs Parse(string[] args)
        {
            var a = new RunArgs();
            for (int i = 0; i < args.Length; i++)
            {
                string arg = args[i];
                switch (arg)
                {
                    case "--ep": a.Ep = Next(args, ref i, arg); break;
                    case "--prompt-text": a.PromptText = Next(args, ref i, arg); break;
                    case "--prompt-file": a.PromptFile = Next(args, ref i, arg); break;
                    case "--system": a.System = Next(args, ref i, arg); break;
                    case "--prompt-format": a.PromptFormat = Next(args, ref i, arg); break;
                    case "--ep-option": a.EpOptions.Add(Next(args, ref i, arg)); break;
                    case "--raw": a.Raw = true; break;
                    case "--max-new-tokens": a.MaxNewTokens = ParsePositiveInt(Next(args, ref i, arg), arg); break;
                    case "--runs": a.Runs = ParsePositiveInt(Next(args, ref i, arg), arg); break;
                    case "--warmup": a.Warmup = ParseNonNegativeInt(Next(args, ref i, arg), arg); break;
                    case "--out": a.OutDir = Next(args, ref i, arg); break;
                    default:
                        if (arg.StartsWith("--", StringComparison.Ordinal))
                            throw new ArgumentException($"Unknown option: {arg}");
                        if (a.ModelDir.Length > 0)
                            throw new ArgumentException($"Unexpected argument: {arg}");
                        a.ModelDir = arg;
                        break;
                }
            }
            if (a.ModelDir.Length == 0)
                throw new ArgumentException("Missing model directory.");
            CanonicalEpName(a.Ep); // validates
            ValidatePromptFormat(a.PromptFormat);
            if (a.PromptText is not null && a.PromptFile is not null)
                throw new ArgumentException("Use only one of --prompt-text and --prompt-file.");
            return a;
        }
    }

    private sealed class ProbeArgs
    {
        public string ModelDir = "";
        public string Ep = "cpu";
        public string PromptFormat = "aion";
        public List<string> EpOptions = new();
        public int MaxNewTokens = DefaultMaxNewTokens;
        public string? OutDir;

        public static ProbeArgs Parse(string[] args)
        {
            var a = new ProbeArgs();
            for (int i = 0; i < args.Length; i++)
            {
                string arg = args[i];
                switch (arg)
                {
                    case "--ep": a.Ep = Next(args, ref i, arg); break;
                    case "--prompt-format": a.PromptFormat = Next(args, ref i, arg); break;
                    case "--ep-option": a.EpOptions.Add(Next(args, ref i, arg)); break;
                    case "--max-new-tokens": a.MaxNewTokens = ParsePositiveInt(Next(args, ref i, arg), arg); break;
                    case "--out": a.OutDir = Next(args, ref i, arg); break;
                    default:
                        if (arg.StartsWith("--", StringComparison.Ordinal))
                            throw new ArgumentException($"Unknown option: {arg}");
                        if (a.ModelDir.Length > 0)
                            throw new ArgumentException($"Unexpected argument: {arg}");
                        a.ModelDir = arg;
                        break;
                }
            }
            if (a.ModelDir.Length == 0)
                throw new ArgumentException("Missing model directory.");
            CanonicalEpName(a.Ep); // validates
            ValidatePromptFormat(a.PromptFormat);
            return a;
        }
    }

    // Mirrors GenAiExecutionProviderNames: ORT GenAI canonical provider names.
    private static string CanonicalEpName(string ep) => ep.Trim().ToLowerInvariant() switch
    {
        "cpu" => "cpu",
        "cuda" => "cuda",
        "dml" => "dml",
        "nvtensorrtx" => "NvTensorRtRtx",
        _ => throw new ArgumentException($"Unsupported --ep '{ep}'; expected cpu, cuda, dml or nvtensorrtx."),
    };

    private static void ValidatePromptFormat(string format)
    {
        if (format is not ("aion" or "phi" or "raw"))
            throw new ArgumentException($"Unsupported --prompt-format '{format}'; expected aion, phi or raw.");
    }

    private static int ParsePositiveInt(string value, string option)
    {
        if (!int.TryParse(value, NumberStyles.Integer, CultureInfo.InvariantCulture, out int result) || result < 1)
            throw new ArgumentException($"Option {option} expects a positive integer, got '{value}'.");
        return result;
    }

    private static int ParseNonNegativeInt(string value, string option)
    {
        if (!int.TryParse(value, NumberStyles.Integer, CultureInfo.InvariantCulture, out int result) || result < 0)
            throw new ArgumentException($"Option {option} expects a non-negative integer, got '{value}'.");
        return result;
    }
}
