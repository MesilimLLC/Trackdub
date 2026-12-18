using System.Diagnostics;
using System.Globalization;
using System.Text.Json;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;

// Experimental spike: compares the Windows ML CG EP (2.9 experimental) with CPU and DirectML
// on an arbitrary ONNX model, using seeded synthetic inputs. Not production code.
internal static class Program
{
    private const string CgEpName = "WinMLCGExecutionProvider";
    private const string CgEpLibrary = "WinMLCGEp.dll";

    public static int Main(string[] args)
    {
        try
        {
            if (args.Length >= 1 && args[0] == "compare" && args.Length == 3)
                return Compare(args[1], args[2]);
            if (args.Length >= 1 && args[0] == "devices")
                return ListDevices();
            if (args.Length >= 2 && args[0] == "run")
                return Run(RunArgs.Parse(args.Skip(1).ToArray()));
        }
        catch (ArgumentException ex)
        {
            Console.Error.WriteLine($"Error: {ex.Message}");
        }
        Console.Error.WriteLine("""
            Usage:
              CgEpSpike devices
              CgEpSpike run <model.onnx> --ep CPU|DML|CG [--dim name=value]... [--runs N] [--warmup N]
                            [--opt all|basic|none] [--no-cpu-fallback] [--seed N] [--out dir] [--fill intInput=value]... [--epctx-dump out.onnx]
              CgEpSpike compare <outDirA> <outDirB>
            """);
        return 2;
    }

    private static int ListDevices()
    {
        var env = OrtEnv.Instance();
        TryRegisterCg(env, out string? registerError);
        if (registerError is not null)
            Console.WriteLine($"CG EP registration failed: {registerError}");
        foreach (var d in env.GetEpDevices())
            Console.WriteLine($"{d.EpName} | {d.EpVendor} | {d.HardwareDevice.Type} | vendor 0x{d.HardwareDevice.VendorId:X4} device 0x{d.HardwareDevice.DeviceId:X4}");
        return 0;
    }

    private static bool TryRegisterCg(OrtEnv env, out string? error)
    {
        error = null;
        string path = Path.Join(AppContext.BaseDirectory, CgEpLibrary);
        if (!File.Exists(path))
        {
            error = $"{path} was not deployed";
            return false;
        }
        try
        {
            env.RegisterExecutionProviderLibrary(CgEpName, path);
            return true;
        }
        catch (OnnxRuntimeException ex)
        {
            error = ex.Message;
            return false;
        }
    }

    private static int Run(RunArgs a)
    {
        if (!File.Exists(a.ModelPath))
            throw new ArgumentException($"Model not found: {a.ModelPath}");

        var env = OrtEnv.Instance();
        bool registeredCg = false;
        var report = new Dictionary<string, object?>
        {
            ["model"] = Path.GetFullPath(a.ModelPath),
            ["ep"] = a.Ep,
            ["opt"] = a.Opt,
            ["noCpuFallback"] = a.NoCpuFallback,
            ["dims"] = a.Dims,
            ["seed"] = a.Seed,
        };
        try
        {
            using var options = new SessionOptions
            {
                GraphOptimizationLevel = a.Opt switch
                {
                    "none" => GraphOptimizationLevel.ORT_DISABLE_ALL,
                    "basic" => GraphOptimizationLevel.ORT_ENABLE_BASIC,
                    _ => GraphOptimizationLevel.ORT_ENABLE_ALL,
                },
            };
            // CGC lowering requires static shapes; positional input:index overrides only shape the inputs.
            foreach (var (symbol, value) in a.Dims.Where(d => !d.Key.Contains(':')))
                options.AddFreeDimensionOverrideByName(symbol, value);
            if (a.EpContextDumpPath is not null)
            {
                options.AddSessionConfigEntry("ep.context_enable", "1");
                options.AddSessionConfigEntry("ep.context_file_path", a.EpContextDumpPath);
                options.AddSessionConfigEntry("ep.context_embed_mode", "0");
            }
            if (a.NoCpuFallback)
                options.AddSessionConfigEntry("session.disable_cpu_ep_fallback", "1");

            string? epName = a.Ep switch
            {
                "CPU" => null,
                "DML" => "DmlExecutionProvider",
                "CG" => CgEpName,
                _ => throw new ArgumentException($"Unknown --ep {a.Ep}"),
            };
            if (epName == CgEpName)
            {
                if (!TryRegisterCg(env, out string? error))
                {
                    Console.Error.WriteLine($"CG EP registration failed: {error}");
                    return 3;
                }
                registeredCg = true;
            }
            if (epName is not null)
            {
                var devices = env.GetEpDevices()
                    .Where(d => string.Equals(d.EpName, epName, StringComparison.OrdinalIgnoreCase)
                        && d.HardwareDevice.Type == OrtHardwareDeviceType.GPU)
                    .ToList();
                if (devices.Count == 0)
                {
                    Console.Error.WriteLine($"No GPU device for {epName}. No provider substitution was made.");
                    return 3;
                }
                Console.WriteLine($"Selected {devices[0].EpName} on vendor 0x{devices[0].HardwareDevice.VendorId:X4} device 0x{devices[0].HardwareDevice.DeviceId:X4}");
                options.AppendExecutionProvider(env, new[] { devices[0] }, new Dictionary<string, string>());
                report["device"] = $"0x{devices[0].HardwareDevice.VendorId:X4}:0x{devices[0].HardwareDevice.DeviceId:X4}";
            }

            long t0 = Stopwatch.GetTimestamp();
            InferenceSession session;
            try
            {
                session = new InferenceSession(a.ModelPath, options);
            }
            catch (OnnxRuntimeException ex)
            {
                report["sessionCreateError"] = ex.Message;
                Console.Error.WriteLine($"Session creation failed after {Stopwatch.GetElapsedTime(t0).TotalMilliseconds:F0} ms: {ex.Message}");
                WriteReport(a.OutDir, report);
                return 5;
            }
            double createMs = Stopwatch.GetElapsedTime(t0).TotalMilliseconds;
            report["sessionCreateMs"] = createMs;
            Console.WriteLine($"Session created in {createMs:F0} ms");

            using (session)
            {
                var rng = new Random(a.Seed);
                var inputs = new Dictionary<string, OrtValue>();
                try
                {
                    var inputShapes = new Dictionary<string, long[]>();
                    foreach (var (name, meta) in session.InputMetadata)
                    {
                        long[] shape = ResolveShape(name, meta, a.Dims);
                        inputShapes[name] = shape;
                        inputs[name] = CreateInput(meta, shape, rng, a.Fills.TryGetValue(name, out long fill) ? fill : 0);
                        Console.WriteLine($"Input  {name}: {meta.ElementDataType} [{string.Join(",", shape)}]");
                    }
                    report["inputShapes"] = inputShapes;
                    using var runOptions = new RunOptions();

                    long r0 = Stopwatch.GetTimestamp();
                    using (var first = session.Run(runOptions, inputs, session.OutputNames))
                    {
                        report["firstRunMs"] = Stopwatch.GetElapsedTime(r0).TotalMilliseconds;
                        if (a.OutDir is not null)
                            DumpOutputs(a.OutDir, session.OutputNames, first);
                        for (int i = 0; i < first.Count; i++)
                        {
                            var info = first[i].GetTensorTypeAndShape();
                            Console.WriteLine($"Output {session.OutputNames[i]}: {info.ElementDataType} [{string.Join(",", info.Shape)}]");
                        }
                    }
                    Console.WriteLine($"First run {report["firstRunMs"]:F1} ms");

                    for (int i = 0; i < a.Warmup; i++)
                    {
                        using var w = session.Run(runOptions, inputs, session.OutputNames);
                    }
                    var samples = new List<double>(a.Runs);
                    for (int i = 0; i < a.Runs; i++)
                    {
                        long s = Stopwatch.GetTimestamp();
                        using var r = session.Run(runOptions, inputs, session.OutputNames);
                        samples.Add(Stopwatch.GetElapsedTime(s).TotalMilliseconds);
                    }
                    samples.Sort();
                    if (samples.Count > 0)
                    {
                        double median = samples[samples.Count / 2];
                        double p90 = samples[Math.Min(samples.Count - 1, (int)Math.Ceiling(samples.Count * 0.9) - 1)];
                        report["medianMs"] = median;
                        report["p90Ms"] = p90;
                        report["minMs"] = samples[0];
                        Console.WriteLine($"Steady state over {samples.Count} runs: median {median:F2} ms, p90 {p90:F2} ms, min {samples[0]:F2} ms");
                    }
                }
                catch (OnnxRuntimeException ex)
                {
                    report["runError"] = ex.Message;
                    Console.Error.WriteLine($"Run failed: {ex.Message}");
                    WriteReport(a.OutDir, report);
                    return 6;
                }
                finally
                {
                    foreach (var v in inputs.Values)
                        v.Dispose();
                }
            }
            WriteReport(a.OutDir, report);
            return 0;
        }
        finally
        {
            if (registeredCg)
                env.UnregisterExecutionProviderLibrary(CgEpName);
        }
    }

    private static long[] ResolveShape(string inputName, NodeMetadata meta, Dictionary<string, long> dims)
    {
        var shape = new long[meta.Dimensions.Length];
        for (int i = 0; i < shape.Length; i++)
        {
            long d = meta.Dimensions[i];
            if (d > 0)
            {
                shape[i] = d;
                continue;
            }
            string symbol = i < meta.SymbolicDimensions.Length ? meta.SymbolicDimensions[i] : "";
            if (dims.TryGetValue($"{inputName}:{i}", out long byPosition))
                shape[i] = byPosition;
            else if (!string.IsNullOrEmpty(symbol) && dims.TryGetValue(symbol, out long bySymbol))
                shape[i] = bySymbol;
            else
                shape[i] = 1;
        }
        return shape;
    }

    private static OrtValue CreateInput(NodeMetadata meta, long[] shape, Random rng, long intFill)
    {
        var type = meta.ElementDataType;
        var value = OrtValue.CreateAllocatedTensorValue(OrtAllocator.DefaultInstance, type, shape);
        switch (type)
        {
            case TensorElementType.Float:
                foreach (ref float f in value.GetTensorMutableDataAsSpan<float>())
                    f = (float)((rng.NextDouble() * 2) - 1);
                break;
            case TensorElementType.Float16:
                foreach (ref Float16 h in value.GetTensorMutableDataAsSpan<Float16>())
                    h = (Float16)(float)((rng.NextDouble() * 2) - 1);
                break;
            case TensorElementType.Int64:
                value.GetTensorMutableDataAsSpan<long>().Fill(intFill);
                break;
            case TensorElementType.Int32:
                value.GetTensorMutableDataAsSpan<int>().Fill((int)intFill);
                break;
            case TensorElementType.Bool:
                value.GetTensorMutableDataAsSpan<bool>().Clear();
                break;
            default:
                value.Dispose();
                throw new ArgumentException($"Unsupported input element type {type}");
        }
        return value;
    }

    private static void DumpOutputs(string dir, IReadOnlyList<string> names, IDisposableReadOnlyCollection<OrtValue> outputs)
    {
        Directory.CreateDirectory(dir);
        var index = new List<object>();
        for (int i = 0; i < outputs.Count; i++)
        {
            var info = outputs[i].GetTensorTypeAndShape();
            float[] data = info.ElementDataType switch
            {
                TensorElementType.Float => outputs[i].GetTensorDataAsSpan<float>().ToArray(),
                TensorElementType.Float16 => outputs[i].GetTensorDataAsSpan<Float16>().ToArray().Select(h => (float)h).ToArray(),
                _ => [],
            };
            string file = $"out{i}.bin";
            using (var fs = File.Create(Path.Join(dir, file)))
                fs.Write(System.Runtime.InteropServices.MemoryMarshal.AsBytes(data.AsSpan()));
            index.Add(new { name = names[i], type = info.ElementDataType.ToString(), shape = info.Shape, file, count = data.Length });
        }
        File.WriteAllText(Path.Join(dir, "outputs.json"), JsonSerializer.Serialize(index, new JsonSerializerOptions { WriteIndented = true }));
    }

    private static void WriteReport(string? dir, Dictionary<string, object?> report)
    {
        if (dir is null)
            return;
        Directory.CreateDirectory(dir);
        File.WriteAllText(Path.Join(dir, "report.json"), JsonSerializer.Serialize(report, new JsonSerializerOptions { WriteIndented = true }));
    }

    private static int Compare(string dirA, string dirB)
    {
        using var a = JsonDocument.Parse(File.ReadAllText(Path.Join(dirA, "outputs.json")));
        using var b = JsonDocument.Parse(File.ReadAllText(Path.Join(dirB, "outputs.json")));
        var bByName = b.RootElement.EnumerateArray().ToDictionary(e => e.GetProperty("name").GetString()!);
        int worst = 0;
        foreach (var ea in a.RootElement.EnumerateArray())
        {
            string name = ea.GetProperty("name").GetString()!;
            if (!bByName.TryGetValue(name, out var eb))
            {
                Console.WriteLine($"{name}: missing in B");
                worst = 1;
                continue;
            }
            float[] va = ReadFloats(Path.Join(dirA, ea.GetProperty("file").GetString()!));
            float[] vb = ReadFloats(Path.Join(dirB, eb.GetProperty("file").GetString()!));
            if (va.Length != vb.Length)
            {
                Console.WriteLine($"{name}: element count differs ({va.Length} vs {vb.Length})");
                worst = 1;
                continue;
            }
            double maxAbs = 0, sumAbs = 0, dot = 0, na = 0, nb = 0;
            int nonFinite = 0;
            for (int i = 0; i < va.Length; i++)
            {
                if (!float.IsFinite(va[i]) || !float.IsFinite(vb[i]))
                {
                    nonFinite++;
                    continue;
                }
                double d = Math.Abs(va[i] - vb[i]);
                maxAbs = Math.Max(maxAbs, d);
                sumAbs += d;
                dot += (double)va[i] * vb[i];
                na += (double)va[i] * va[i];
                nb += (double)vb[i] * vb[i];
            }
            double cosine = na == 0 || nb == 0 ? double.NaN : dot / Math.Sqrt(na * nb);
            Console.WriteLine(string.Create(CultureInfo.InvariantCulture,
                $"{name}: n={va.Length} maxAbs={maxAbs:G4} meanAbs={sumAbs / Math.Max(1, va.Length):G4} cosine={cosine:F6} nonFinite={nonFinite}"));
        }
        return worst;
    }

    private static float[] ReadFloats(string path)
    {
        byte[] bytes = File.ReadAllBytes(path);
        return System.Runtime.InteropServices.MemoryMarshal.Cast<byte, float>(bytes).ToArray();
    }

    private sealed record RunArgs(string ModelPath, string Ep, Dictionary<string, long> Dims, int Runs, int Warmup,
        string Opt, bool NoCpuFallback, int Seed, string? OutDir, Dictionary<string, long> Fills, string? EpContextDumpPath)
    {
        public static RunArgs Parse(string[] args)
        {
            string model = args[0];
            string ep = "CPU", opt = "all";
            string? outDir = null, epctx = null;
            int runs = 20, warmup = 3, seed = 1234;
            bool noFallback = false;
            var dims = new Dictionary<string, long>(StringComparer.Ordinal);
            var fills = new Dictionary<string, long>(StringComparer.Ordinal);
            for (int i = 1; i < args.Length; i++)
            {
                string Next() => i + 1 < args.Length ? args[++i] : throw new ArgumentException($"{args[i]} needs a value");
                switch (args[i])
                {
                    case "--ep": ep = Next().ToUpperInvariant(); break;
                    case "--opt": opt = Next().ToLowerInvariant(); break;
                    case "--runs": runs = int.Parse(Next(), CultureInfo.InvariantCulture); break;
                    case "--warmup": warmup = int.Parse(Next(), CultureInfo.InvariantCulture); break;
                    case "--seed": seed = int.Parse(Next(), CultureInfo.InvariantCulture); break;
                    case "--out": outDir = Next(); break;
                    case "--epctx-dump": epctx = Next(); break;
                    case "--no-cpu-fallback": noFallback = true; break;
                    case "--dim":
                        string[] kv = Next().Split('=', 2);
                        if (kv.Length != 2)
                            throw new ArgumentException("--dim expects name=value or input:index=value");
                        dims[kv[0]] = long.Parse(kv[1], CultureInfo.InvariantCulture);
                        break;
                    case "--fill":
                        string[] fv = Next().Split('=', 2);
                        if (fv.Length != 2)
                            throw new ArgumentException("--fill expects input=value");
                        fills[fv[0]] = long.Parse(fv[1], CultureInfo.InvariantCulture);
                        break;
                    default: throw new ArgumentException($"Unknown argument {args[i]}");
                }
            }
            return new RunArgs(model, ep, dims, runs, warmup, opt, noFallback, seed, outDir, fills, epctx);
        }
    }
}
