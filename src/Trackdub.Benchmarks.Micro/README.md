# Trackdub microbenchmarks

This project contains BenchmarkDotNet measurements for small, repeatable
Trackdub operations. It is intentionally separate from the existing
`Trackdub.Benchmarks` controlled pipeline runner, which remains the source of
truth for end-to-end media/model/provider evidence.

## Scope

- Audio resampling
- DeepFilterNet signal processing
- LatentSync tensor preprocessing
- Kokoro and CosyVoice tokenizer encoding
- Runtime Async compiler-mode comparison
- Inference-worker IPC serialization and process round-trip comparison
- WSOLA correlation search kernel comparison
- Opt-in raw single-input ONNX graph execution
- Opt-in ONNX Runtime GenAI instruct-model generation (TTFT + steady-state decode)

The project references only `Trackdub.Inference.Onnx` and BenchmarkDotNet plus
the ONNX Runtime managed package. Model/tokenizer setup belongs in
`GlobalSetup`; measured methods should contain only the operation under test.

## Run locally

```bash
dotnet run --project src/Trackdub.Benchmarks.Micro -c Release
```

With no arguments, the program runs the deterministic CPU subset. List all
benchmarks without running them:

```bash
dotnet run --project src/Trackdub.Benchmarks.Micro -c Release -- --list flat
```

Use `Release` for measurements. Generated BenchmarkDotNet output is written to
`BenchmarkDotNet.Artifacts/` unless `--artifacts <path>` is supplied.

## Runtime Async comparison

`RuntimeAsyncBenchmarks` is opt-in because the meaningful comparison is two separate compilation
modes, not two benchmark cases in one process. Build each mode into its own output directory, then
run the produced assembly directly:

```bash
dotnet build src/Trackdub.Benchmarks.Micro/Trackdub.Benchmarks.Micro.csproj -c Release \
  --no-incremental --output /tmp/trackdub-async-builds/baseline
dotnet /tmp/trackdub-async-builds/baseline/Trackdub.Benchmarks.Micro.dll \
  --filter "Trackdub.Benchmarks.Micro.RuntimeAsyncBenchmarks.*" \
  --inProcess --iterationTime 50 --warmupCount 3 --iterationCount 8 \
  --exporters fulljson --artifacts /tmp/trackdub-async-baseline

dotnet build src/Trackdub.Benchmarks.Micro/Trackdub.Benchmarks.Micro.csproj -c Release \
  --no-restore --no-incremental -p:Features=runtime-async=on \
  --output /tmp/trackdub-async-builds/runtime
dotnet /tmp/trackdub-async-builds/runtime/Trackdub.Benchmarks.Micro.dll \
  --filter "Trackdub.Benchmarks.Micro.RuntimeAsyncBenchmarks.*" \
  --inProcess --iterationTime 50 --warmupCount 3 --iterationCount 8 \
  --exporters fulljson --artifacts /tmp/trackdub-async-runtime
```

`--inProcess` is deliberate for this comparison. BenchmarkDotNet's generated out-of-process host
uses a project reference and does not propagate the compiler-only `Features` override, so it can
rebuild the benchmark assembly in the default mode and invalidate the comparison. The in-process
numbers are still compared like-for-like across two separate builds and processes.

Compare like-for-like benchmark names in the exported JSON. Keep these results separate from
`BenchmarkEvidenceReport`; they measure compiler/runtime async machinery, not end-to-end pipeline
readiness.

## Inference-worker IPC comparison

`WorkerIpcSerializationBenchmarks` isolates legacy base64 reference costs, raw binary floor costs,
and current framed protocol write/read costs. `WorkerIpcProcessBenchmarks` uses the production
`InferenceWorkerClient` against the benchmark assembly running as a deterministic echo worker. The
echo worker performs no inference; it answers the real protocol with a representative 256 KiB TTS
WAV binary attachment. This keeps process pipes, client read-loop correlation, metadata
serialization, and binary transfer costs in the measurement while excluding model execution and
cold-start noise.

Run it with the same two-output compiler-mode procedure as Runtime Async, changing only the filter:

```bash
dotnet /tmp/trackdub-async-builds/baseline/Trackdub.Benchmarks.Micro.dll \
  --filter "Trackdub.Benchmarks.Micro.WorkerIpc*" \
  --inProcess --iterationTime 100 --warmupCount 3 --iterationCount 8 \
  --exporters fulljson --artifacts /tmp/trackdub-worker-ipc-baseline

dotnet /tmp/trackdub-async-builds/runtime/Trackdub.Benchmarks.Micro.dll \
  --filter "Trackdub.Benchmarks.Micro.WorkerIpc*" \
  --inProcess --iterationTime 100 --warmupCount 3 --iterationCount 8 \
  --exporters fulljson --artifacts /tmp/trackdub-worker-ipc-runtime
```

The child echo worker is selected through `TRACKDUB_BDN_WORKER_IPC_ECHO=1`, which the benchmark
process sets only while starting its child worker.

## Inference-worker startup probe

`worker-startup-probe` is a non-BenchmarkDotNet mode for repeated fresh-process measurements. It
uses the production `InferenceWorkerClient`, starts each target round-robin, and reports handshake,
optional echo TTS, and shutdown times:

```bash
dotnet src/Trackdub.Benchmarks.Micro/bin/Release/net11.0/Trackdub.Benchmarks.Micro.dll \
  worker-startup-probe hello 12 2 \
  normal=/path/to/normal/Trackdub.InferenceWorker.exe \
  r2r=/path/to/r2r/Trackdub.InferenceWorker.exe
```

Use `echo-tts` instead of `hello` when every target is a copy of the benchmark assembly that should
run as the deterministic echo worker. Redirect standard output to preserve the evidence. The ReadyToRun
experiment and decision are documented in `docs/benchmarks/inference-worker-startup-r2r.md`.

## Model-backed benchmarks

Tokenizer and ONNX benchmarks are opt-in because they require cached assets:

```bash
TRACKDUB_BDN_KOKORO_MODEL_ROOT=/path/to/Kokoro \
TRACKDUB_BDN_COSYVOICE_MODEL_ROOT=/path/to/CosyVoice \
  dotnet run --project src/Trackdub.Benchmarks.Micro -c Release -- \
  --filter "Trackdub.Benchmarks.Micro.*TokenizerBenchmarks.*"
```

```bash
TRACKDUB_BDN_ONNX_MODEL=/path/to/model.onnx \
TRACKDUB_BDN_ONNX_INPUT_SHAPE=1x128x500 \
  dotnet run --project src/Trackdub.Benchmarks.Micro -c Release -- \
  --filter "Trackdub.Benchmarks.Micro.OnnxModelBenchmarks.*" \
  --job Short
```

The raw ONNX benchmark supports one float input. `TRACKDUB_BDN_ONNX_INPUT_NAME`
is optional for a one-input graph. Unsupported graph contracts fail clearly in
`GlobalSetup` rather than being measured with invalid input data.

```bash
TRACKDUB_BDN_GENAI_MODEL=/path/to/genai-model-dir \
TRACKDUB_BDN_GENAI_EP=cuda \
TRACKDUB_BDN_GENAI_PROMPT="$(cat chat-formatted-prompt.txt)" \
  dotnet run --project src/Trackdub.Benchmarks.Micro -c Release -- \
  --filter "Trackdub.Benchmarks.Micro.GenAiModelBenchmarks.*" \
  --job Short
```

The GenAI benchmark takes a model directory containing `genai_config.json` (e.g. an Aion 1.0
Instruct ONNX export). `TRACKDUB_BDN_GENAI_EP` defaults to `cpu` and accepts any GenAI provider
name. Non-CPU providers need the matching GenAI native pair deployed: this project flows both
the CPU and CUDA GenAI packages transitively and NuGet deploys one same-named
`onnxruntime.dll`/`onnxruntime-genai.dll` pair (the CPU flavor), so `cuda` fails clearly in
`GlobalSetup` with "CUDA execution provider is not enabled in this build" until the CUDA pair
is swapped into `runtimes/win-x64/native` (production solves this with
`GenAiNativeRuntimeSelection`). `TRACKDUB_BDN_GENAI_PROMPT` is
used verbatim — pass a chat-formatted prompt for instruct models — and
`TRACKDUB_BDN_GENAI_DECODE_TOKENS` sets the fixed decode count (default 64). It measures time to
first token (prompt append/prefill + first token, generator setup included) and steady-state
decode with prefill excluded; `min_length` is floored so EOS cannot stop the decode benchmark
early, and it fails loudly if the model still stops before the fixed token count.

## CI policy

BDN does not run on pull requests. The separate
`.github/workflows/benchmark-dotnet.yml` workflow supports:

- CPU benchmarks manually or on a gated nightly schedule
- Opt-in real-model ONNX benchmarks
- Opt-in comparison against a saved Git commit

For a saved-commit comparison, use
`scripts/ci/run_benchmarkdotnet_baseline.py` as documented in
`docs/benchmarks/benchmarkdotnet.md`. Do not merge BDN timings into
`BenchmarkEvidenceReport`; keep BDN artifacts and controlled pipeline evidence
separate.
