# Aion Instruct spike (ONNX Runtime GenAI 0.20.0)

Experimental, standalone harness for evaluating an ONNX Runtime GenAI instruct model — the
candidate is Microsoft **Aion 1.0 Instruct 2.3B** — as an on-device text stage for Trackdub
(for example the translation condensation pass). It measures model load time, time to first
token (TTFT), decode throughput and peak working set on one execution provider per process,
and runs a fixed condensation probe set for qualitative comparison against the GenAI models
Trackdub already bundles (Phi-3.5/Phi-4 mini, Qwen). It pins `Microsoft.ML.OnnxRuntimeGenAI`
/ `.Cuda` `0.20.0` locally (matching Trackdub's pins; ORT 1.32.0 comes in transitively) and
does not inherit Trackdub's build policy or central package pins. Not production code.

Aion 1.0 Instruct background: 2.3B parameters, 32K context, MIT license (passes Trackdub's
commercial-only model governance), Qwen3-family architecture with a custom chat template
(`chat_template.jinja` in the model repo): a `<|system|>` block carrying the model identity,
knowledge cutoff and current date, then `<|user|>…<|end|>` turns, closing on `<|assistant|>`;
eos is `<|end|>`. English-dominant (~6% multilingual training data). ONNX GenAI exports exist
on Hugging Face (official and community quantizations); which export/quantization works on
which EP is itself one of the things this spike records. The prompt builder in `Program.cs`
implements that template; `--system` appends extra system content in the leading-system-message
slot, after the identity/cutoff/date lines.

## Build

The CPU and CUDA GenAI packages deploy same-named native DLLs, so each flavor is built into
its own output directory (the same pattern as the RuntimeAsync comparison in
`src/Trackdub.Benchmarks.Micro`):

```powershell
dotnet build -c Release -p:GenAiFlavor=Cpu   -o out\cpu
dotnet build -c Release -p:GenAiFlavor=Cuda  -o out\cuda
dotnet build -c Release -p:GenAiFlavor=WinML -o out\winml
```

The WinML flavor targets `net11.0-windows10.0.19041.0` (the Windows ML projection needs a
windows TFM) and pins `Microsoft.Windows.AI.MachineLearning` 2.6.93 explicitly — the
GenAI.WinML nuspec only demands >= 2.1.1 and NuGet would resolve that minimum.

The build-time flavor is stamped into the assembly and recorded in every report.

## Use

```powershell
$cuda = '.\out\cuda\AionInstructSpike.exe'
& $cuda run <model-dir> --ep cuda --runs 5 --out results\aion-cuda
& $cuda probe <model-dir> --ep cuda --out results\aion-cuda-probe
& .\out\cpu\AionInstructSpike.exe run <model-dir> --ep cpu --out results\aion-cpu
```

`<model-dir>` is an ONNX Runtime GenAI model directory (contains `genai_config.json`), e.g. an
Aion 1.0 Instruct ONNX export downloaded from Hugging Face.

- `run` loads the model, does `--warmup` unmeasured generations (default 1), then `--runs`
  measured generations (default 5) of one prompt, and writes `run-report.json`.
- `--prompt-text` / `--prompt-file` override the built-in condensation prompt; `--system`
  appends extra system content after the identity block; `--raw` sends the prompt untemplated.
- `--max-new-tokens` caps generation (default 256). Search settings match
  `PhiGenAiTranslationEngine`: `max_length = prompt + max-new-tokens`, `repetition_penalty 1.1`.
- `probe` runs a fixed five-case probe set (below) after one warmup and writes
  `probe-results.json` plus a `probe-results.md` review sheet. Keep the probe set stable so
  runs stay comparable across models and dates; run it against the bundled Phi/Qwen GenAI
  model directories for a side-by-side.
- TTFT here is prefill + first decode step (the first `GenerateNextToken` call). Decode
  tokens/s excludes TTFT. Peak working set is process-lifetime
  (`Process.PeakWorkingSet64`), so treat it as an upper bound, not a per-round measurement.
- EP selection mirrors `GenAiModelPool`: `--ep cpu` loads the model directory directly;
  other EPs go through `Config.ClearProviders()` + `AppendProvider(ep)`. `--ep dml` requires
  the WinML flavor build. `--ep-option name=value` sets provider options (repeatable), e.g.
  `--ep-option enable_graph_capture=0` — GenAI defaults DML graph capture ON, which fails
  session creation when not all nodes partition to DML.

### Probe set

| Case | What it checks |
| --- | --- |
| `condense-en-window` | Instruction following: condense a dubbing line to a ~3 s speaking window |
| `condense-preserve-facts` | Faithfulness: condense without dropping numbers or names |
| `condense-es-window` | Multilingual: the same condensation task in Spanish (Aion is English-dominant) |
| `reading-level` | Rewrite at a 6th-grade reading level under a word cap |
| `char-budget` | Hard constraint: subtitle line under 42 characters |
| `condense-preserve-name` | Faithfulness: keep a person's name under a word cap |
| `no-additions` | Constraint: add no words or punctuation absent from the source |
| `condense-de-window` | Multilingual: condensation in German |
| `number-fidelity` | Faithfulness: keep every number exactly as written |
| `speaker-attribution` | Faithfulness: keep who said what under a word cap |

The set is append-only — never modify or reorder existing cases, so runs stay comparable
across models and dates. `--prompt-format aion|phi|raw` selects the chat template, so the
same cases can run against other GenAI instruct models (used for the Phi-3.5-mini
side-by-side below).

## Findings (2026-12-17 local)

Host: Windows 11 10.0.26300, NVIDIA GeForce RTX 5070 (driver 621.47, 12 GB), AMD Ryzen 7
5700X3D. Runtime: GenAI 0.20.0 / ORT 1.32.0 (Trackdub's pins). Load times varied 5.5–27 s
across identical runs, so the host was under variable load; treat load figures as ranges.

**Model identity (verified 2026-12-17).** The benchmarked model — downloaded from
`warlockzero/Aion-1.0-Instruct-2.3B-int4` — is **byte-identical to Microsoft's official
export** `microsoft/Aion-1.0-Instruct-2.3B-ONNX-WebGPU` (revision
`1677687f0a7ff7d635dbaf2d00e82f5fa5d42c7b`, 2026-11-18, MIT): `model.onnx.data` sha256
`685d5d02…` and `model.onnx` sha256 `3a3f5c67…` match the official repo's LFS oids exactly,
and `genai_config.json` is content-identical. The warlockzero repo is a mirror, not an
independent quantization (its README's QAT claims do not describe these bytes). The export is
labeled WebGPU, but its `genai_config.json` has empty `provider_options` and it runs on CPU
and CUDA as measured below. Earlier drafts of this README and observation O-30 called it a
community quantization — corrected here and in O-32.

Latency, condensation prompt (~90 prompt tokens, 8 new tokens, warm; 5 rounds after warmup):

| EP | Model load | TTFT median (range) | Decode tokens/s median (range) |
| --- | --- | --- | --- |
| CPU | 8–27 s | 1197 ms (1060–1319) | 10.9 (7.7–14.1) |
| CUDA | 1.8–2.2 s | 21 ms (21–23) | 71.8 (67.1–77.0) |

Long-form generation ("Explain the water cycle in about 200 words", ~230 new tokens, 3 rounds):

| EP | TTFT median | Decode tokens/s median (range) |
| --- | --- | --- |
| CPU | 561 ms | 13.9 (10.2–14.3) |
| CUDA | 21 ms | 82.3 (79.7–83.6) |

CUDA is ~6x CPU on decode throughput and ~27–57x on TTFT. First CUDA round in a fresh process
had a 34 s TTFT (CUDA context + kernel JIT); one warmup round absorbs it. Process peak working
set after load: 2450 MiB on CPU, 757 MiB on CUDA (VRAM is not in the working set; the ~1.3 GB
of int4 weights lives on the GPU there).

Correctness: CPU and CUDA produced byte-identical outputs on all probe cases and both run
prompts (greedy decoding), so the export is consistent across EPs.

### Side-by-side probe: Aion 2.3B vs bundled Phi-3.5-mini (10 cases, CUDA, 2026-12-17)

The probe set was expanded append-only from 5 to 10 cases (faithfulness-focused additions:
`condense-preserve-name`, `no-additions`, `condense-de-window`, `number-fidelity`,
`speaker-attribution`). Both models ran the same cases on CUDA with their own chat templates
(`--prompt-format aion` / `phi`). Phi-3.5-mini is the bundled `phi-genai` model
(`microsoft/Phi-3.5-mini-instruct-onnx`, gpu-int4-awq-block-128 variant, 2.29 GB).

| Case | Aion 2.3B | Phi-3.5-mini 3.8B |
| --- | --- | --- |
| `condense-en-window` | "Carefully evaluate all options before deciding." (7 words) | "Consider our choices, then decide wisely." (6 words) |
| `condense-preserve-facts` | Kept all numbers, dropped the name | **Dropped 2024, 3 continents and the name**; added quotes |
| `condense-es-window` | "Considerar opciones antes de decidir." | Added meta-commentary "(9 palabras)" despite "output only" |
| `reading-level` | 13 words, under cap, keeps jargon | 19 words — **over the 15-word cap** |
| `char-budget` | 34 chars, added quotes | 32 chars, clean |
| `condense-preserve-name` | Kept "Doctor Sarah Chen", 7 words | **Rambled: two outputs with an "Output:" prefix** (27 tokens) |
| `no-additions` | Substituted "begins" for "starts" | Substituted "begins"/"midday" |
| `condense-de-window` | "Prüfe Optionen vor der Entscheidung." (5 words) | German, 8 words, clean |
| `number-fidelity` | All numbers kept (2.5, 300g, 45, 180) | All numbers kept |
| `speaker-attribution` | Kept attribution, 6 PM, platform 7; 14 words (cap 12) | Kept attribution; added quotes |

Latency on CUDA (same host): Aion load 1.1–2.2 s, TTFT 21 ms, decode 72–82 tokens/s;
Phi-3.5-mini load 3.7 s, TTFT 44 ms, decode 76 tokens/s. **Speed is a wash; instruction
following is the differentiator** — Aion followed "output only" and word caps cleanly on all
10 cases while Phi-3.5-mini broke them on four (meta-commentary, double output, cap overruns,
fact drops). Full review sheets: `probe-results.md` next to each run's JSON.

GenAI behaviors observed while building this spike (GenAI 0.20.0):

- Prefill is computed eagerly during `Generator.AppendTokenSequences`; the first
  `GenerateNextToken` then returns in ~0 ms. TTFT measurement must start the clock before the
  append, or prefill cost is invisible.
- The GenAI managed assembly stamps `0.0.0.0` in every version field; the package version is
  only recoverable from the `.deps.json`.
- A MatMulNBits int4 (block 32) export runs on both the CPU and CUDA EPs with identical greedy
  outputs — no CPU fallback or op-support failure.

Cross-validation: the same model was also measured with the repo's BenchmarkDotNet micro
benchmark (`src/Trackdub.Benchmarks.Micro/GenAiModelBenchmarks`, `--job Short`, same formatted
prompt): TTFT 939.9 ms CPU / 22.6 ms CUDA, decode of 64 tokens 3850.6 ms (16.6 tokens/s) CPU /
899.8 ms (71.1 tokens/s) CUDA — consistent with the tables above. The BDN run also surfaced the
GenAI native-pair conflict in Benchmarks.Micro (CPU flavor wins the same-named DLL deployment;
see observation O-31).

## DirectML / AMD-Intel route (run 2026-12-17/18, WinML flavor)

Package ceiling first: the newest standalone `Microsoft.ML.OnnxRuntime.DirectML` is **1.24.4**
and `Microsoft.ML.OnnxRuntimeGenAI.DirectML` is **0.14.1** (NuGet flat-container, checked
2026-12-17); neither pairs with GenAI 0.20.0 (needs ORT 1.32.0). The testable route at
Trackdub's pins is the **WinML flavor** — `-p:GenAiFlavor=WinML` references
`Microsoft.ML.OnnxRuntimeGenAI.WinML` 0.20.0 + `Microsoft.Windows.AI.MachineLearning` 2.6.93
(Trackdub's pin; the GenAI.WinML nuspec only demands >= 2.1.1 and NuGet would resolve that
minimum). The WinML GenAI native carries no `onnxruntime.dll`; it uses Windows ML's (ORT
1.30.1). No catalog registration was needed for the built-in DirectML EP.

Results on the RTX 5070 host (DirectML runs on NVIDIA too, so this host exercises the DML
code path; AMD/Intel hardware was not tested):

| Model / EP | Outcome |
| --- | --- |
| Aion official export, `--ep dml` (graph capture default ON) | **Session creation fails**: "cannot use the graph capture feature … as all compute graph nodes have not been partitioned to the DmlExecutionProvider". GenAI defaults DML graph capture ON (src/config.cpp); not all nodes of this export partition to DML. |
| Aion official export, `--ep dml --ep-option enable_graph_capture=0` | Session creates and generates, but **output is garbage** ("I'm ** The ** … The ** The ** The") at ~1.2 decode tokens/s, load 23.8 s — wrong logits, a correctness failure, not just slowness. |
| Aion official export, `--ep cpu` on the same WinML flavor (ORT 1.30.1) | **Clean, correct output** identical to the CPU/CUDA flavors on ORT 1.32.0 — isolates the failure to DML, not the ORT version or the WinML flavor. |
| Phi-3.5-mini gpu-int4 (CUDA-targeted AWQ export), `--ep dml --ep-option enable_graph_capture=0` | **Hard failure**: GroupQueryAttention node throws 80070057 "The parameter is incorrect" in the DML provider during prefill. CUDA-targeted exports do not run on DML. |

**Conclusion for the AMD/Intel route:** neither tested export is viable on DirectML as
shipped. The Aion export needs a DML-targeted build (DML-supported ops/quantization — Microsoft
publishes DML-oriented variants for some Phi models) before the WinML/DML route means
anything, and the garbage-output result means DML runs must be output-validated, not just
latency-measured. The spike now supports this matrix: `-p:GenAiFlavor=WinML`,
`--ep cpu|cuda|dml`, `--ep-option name=value` (e.g. `enable_graph_capture=0`).

## NvTensorRtRtx (run 2026-12-18, WinML flavor, catalog registration approved)

`--ep nvtensorrtx` registers the catalog EP first (EnsureReadyAsync + TryRegister, bounded at
5 minutes; the runtime was NotReady and was acquired during the run — a system-level change
on this machine). The catalog on this host lists exactly two EPs: `NvTensorRTRTXExecutionProvider`
and `WebGpuExecutionProvider`.

Result for the Aion official export:

- TRT-RTX **cannot import the model**: node 0 `GatherBlockQuantized -> "embedding"` fails with
  "Plugin not found, are the plugin name, version, and namespace correct?" — the EP has no
  importer plugin for this export's block-quantized ops.
- `GetCapability` then reports **"No graph will run on TensorRT execution provider"** — zero
  nodes claimed — and the session silently falls back to CPU.
- The run **completes with correct output** ("Carefully evaluate all options before
  deciding.") at ~6.7 decode tokens/s, TTFT ~1.5 s, load 18.6 s, 2634 MiB peak WS — i.e. an
  ordinary CPU run with registration overhead, while the report records `ep: nvtensorrtx`.

### Wiring diagnosis (2026-12-18, via GitHits / NVIDIA / Microsoft Learn connectors)

Sources: `github:NVIDIA/TensorRT-RTX-EP-ABI@19b2293a` (EP source + docs), `github:microsoft/onnxruntime-genai@5c226093` (src/config.cpp), Microsoft Learn supported-execution-providers + Windows ML CLI pages, NVIDIA CUDA docs connector (no TRT-RTX-EP-specific content in that corpus).

- **Our wiring was correct.** GenAI `src/config.cpp` normalizes `nvtensorrtrtx` to the canonical `NvTensorRtRtx` (line 295-296); graph capture is OFF by default for this EP (`enable_cuda_graph=1` opts in, line 4270-4276) and `nv_multi_profile_enable=1` is a recognized option (line 4326-4331). Catalog EnsureReady + TryRegister + `AppendProvider("NvTensorRtRtx")` matches the documented flow. Microsoft Learn requirements (RTX 30XX+, driver >= 32.0.15.5585 + CUDA 12.5) are met by this host (driver 621.47 = 32.0.16.2147).
- **Version wiring constraint (from the EP README test matrix):** EP 0.5 — the latest, matching Trackdub's `trt-rtx-ep.manifest.json` ABI v0.5.0 — is compatible with host ORT **1.25.0–1.30.0 only** and TRT-RTX runtime **1.7.x**. The WinML flavor (Windows ML 2.6.93 = ORT 1.30.1) qualifies; the stock Cpu/Cuda flavors at ORT 1.32.0 do **not** — TRT-RTX cannot load there. MatMulNBits INT4 parser support additionally requires TRT-RTX >= 1.7 (EP 0.5). The catalog-acquired EP version was not recorded in the run log — a gap to close.
- **The actual blocker is op coverage, not wiring.** `GatherBlockQuantized` (the `com.microsoft` contrib op used for this export's quantized embedding gather) has **zero matches in the entire EP source repo** — TensorRT's ONNX parser (ModelImporter.cpp → onnxOpCheckers.cpp `checkFallbackPluginImporter`) has no importer for it, hence "Plugin not found" on node 0 and zero nodes claimed. `MatMulNBits` INT4 *is* parser-supported in TRT-RTX >= 1.7 (technical-notes.md: its INT8 reinterpret of the UINT8 initializer is treated as a refittable weight), but the EP's own docs state: **"Limited model coverage. Validated bit-exact on selected fp16 models… Other classes may fail… Validate on your target models."**
- **Custom op domains are for NVIDIA's own quant ops, not contrib ops.** The EP factory registers a `trt` custom op domain (TRT_FP4DynamicQuantize, TRT_FP8QuantizeLinear, …) at creation and throws if registration fails (tensorrt_rtx_provider_factory.cc:753-766, 1926-1936) — that wiring covers FP4/FP8 ops, not `com.microsoft` contrib ops like GatherBlockQuantized.
- **The sanctioned path for EP-specific models** (Microsoft Learn, Windows ML CLI): `winml build -m <org/model> -d auto` produces an EP-specific compiled artifact — "a portable ONNX graph and a compiled EP-specific artifact have different deployment constraints." I.e. TRT-RTX wants an EP-targeted build (fp16, which the EP is validated on, or a QDQ-lowered quant the EP lowers via its qdq_lowering.cc), not this portable contrib-op int4 export.

**Finding: EP registration is not acceleration.** The spike report records the *requested*
EP, not what actually executed — a requested-EP label can sit on top of a full CPU fallback.
Any adoption evidence for catalog EPs must verify placement (node partitioning / ETW CPU
fallback, the same class of check as the ResNetWalkthrough validation reports), not just
latency. For this export on this host: CPU and CUDA are the only EPs that actually accelerate
it; DML computes wrong logits; NvTensorRtRtx claims no nodes.

### Path forward executed (2026-12-18): EP-targeted artifact attempt

Executed the diagnosed path forward with the sanctioned toolchain and Trackdub's own manifest
route. Outcomes, in order:

1. **Toolchain**: `winml-cli` 0.5.0 installed via uv (Python 3.11 venv, per the Learn install
   guide). Its EP inventory (`winml sys --list-ep`) contains only WinMLCG/CPU/Dml — **no
   NvTensorRtRtx binding**, so `winml analyze|compile --ep nvtensorrtrtx` fails with "no
   supported local binding available on this system". The CLI cannot target TRT-RTX on this
   machine as installed.
2. **HF route blocked**: `winml config/inspect -m microsoft/Aion-1.0-Instruct-2.3B` requires
   `--trust-remote-code` (Aion ships custom modeling code), and the custom code then fails to
   import: `from transformers.configuration_utils import PreTrainedConfig` — the alias does not
   exist in the CLI-pinned transformers 4.57.6 (only `PretrainedConfig`). The HF export route
   is blocked on a transformers-version incompatibility in Microsoft's custom code.
3. **Manifest route executed**: downloaded `TensorRT-RTX-EP-ABI-v0.5.0-cu13.zip` per
   `runtime/trt-rtx-ep.manifest.json` — **sha256 verified against the manifest**
   (41469e0b…). Wired per NVIDIA's official integration guide
   (nvidia.github.io/TensorRT-RTX-EP-ABI): `register_execution_provider_library(
   "NvTensorRTRTXExecutionProvider", …)`, device enumeration, `add_provider_for_devices` with
   `enable_cuda_graph=1` + `nv_runtime_cache_path`. **The EP loads and enumerates 1 device on
   ORT 1.30.1** — the manifest wiring is mechanically proven.
4. **fp16 validated-class export tested on it** (onnx-community `model_fp16.onnx`, 4.6 GB,
   standard-op census: MatMul×197, Gather×4, If×28 attention subgraphs, no quant contrib ops;
   only 57 `com.microsoft` layer-norm contribs remain). Result: **zero nodes claimed again** —
   new root cause: the EP cannot serialize the attention `If` subgraphs because their RoPE
   cos/sin caches are external-data initializers ("Cannot load unknown initializer named
   'cos_cache_local'/'cos_cache_global'", 57 occurrences → `OrtGraphToProto failed; skipping
   subgraph`) → "No graph will run on TensorRT execution provider" → silent CPU fallback.
   **Proven by bit-identical logits vs the CPU EP (max abs diff 0.000000, top-5 identical)** —
   the TRT-labeled runs were CPU runs (0.6–0.8 s vs CPU 0.9–1.1 s per forward).

**Conclusion**: both export classes fail at TRT-RTX *graph ingestion* for distinct structural
reasons — int4: no parser importer for `GatherBlockQuantized`; fp16: subgraphs with
external-data RoPE cache initializers are not serializable by the EP. TRT-RTX for this model
family requires an export shaped the way NVIDIA validates (their samples/tests); neither
Microsoft's GenAI export nor the Optimum fp16 export is that shape. The remaining untried
route — `winml build` HF torch export — is blocked by the transformers incompatibility in (2)
and would need a compatible transformers pin plus re-validation of the exported graph shape.

### TRT-RTX future option (decision 2026-12-18, O-39): Olive re-export documented, not pursued

A pasted how-to claimed Aion runs on TRT-RTX via "ORT GenAI + TRT-RTX EP" or "Windows ML
automatic routing", and recommended re-exporting from base weights via Microsoft Olive or the
genai model builder. Rebuttal mapped to evidence: both named execution paths were already
executed and failed (above); Windows ML routing is catalog-download + explicit registration,
not automatic; the measured fallback is full CPU, not CUDA partitioning. The paste's own
architecture description (21 sliding-window + 7 full-attention layers with YaRN) suggests a
hypothesis: the hybrid attention is what generates the If-subgraphs with external-data RoPE
initializers the EP cannot serialize, so a differently-tooled export of the same architecture
might reproduce the failure. Only one fp16 export was tested, so this is not confirmed.

**Decision (user, 2026-12-18)**: do not spend effort on the Olive re-export now. Record it as
the documented future option: if an EP-targeted export of this architecture ever becomes
available (NVIDIA-validated graph shape, or an EP release that serializes hybrid-attention
subgraphs), re-test with the placement-verification rule (profiling/partitioning evidence, not
registration or latency). Re-test entry point: the manifest-route wiring in "Path forward
executed" above plus the O-36 bit-identical-logits CPU-fallback check.

### WinMLCG (experimental CG EP) — assessed and tested (2026-12-18)

- **GenAI cannot drive the CG EP at all**: zero `WinMLCG` matches in the entire
  `microsoft/onnxruntime-genai` source (GitHits) — no provider-name mapping exists, so the
  GenAI loop that any Aion text stage would use cannot select CG. CG is raw-ORT/WinML-CLI
  territory only (the earlier CgEpSpike used raw `RegisterExecutionProviderLibrary`).
- **CLI static analysis inconclusive**: `winml analyze --ep winmlcg` reports "Op check
  skipped — no rule data, no patterns" (exit 1) — the CLI ships the CG binding
  (WinMLCGEp.dll 0.4.0 in the windowsml 2.9.36a0 package) but no static support rules.
- **CGIR build of the fp16 export fails at load**: `winml build --backend cgc` aborts in the
  Optimize stage — "No Op registered for SimplifiedLayerNormalization with domain_version of
  21" — the CLI's build-path ORT cannot load the export's 57 `com.microsoft`
  layer-normalization contrib nodes.
- **Prior evidence (O-29, CgEpSpike)**: CG EP failed session creation on a GenAI-builder
  whisper export (contrib `Attention`, EP claims the node with no CPU fallback); ran an
  opus-mt encoder only with pinned static dims; 42–58 s compile per process, 19 s EPContext
  reload, no measurable latency win over DirectML under host load. Status then: "experimental
  evaluation only; not adopted." Microsoft documents the CG EP as experimental and not
  supported for production or Store apps.

**Conclusion**: WinMLCG is a dead end for the Aion/GenAI text-stage question on every axis —
GenAI cannot name the provider, the CLI cannot load the export for a CGIR build, static
analysis has no rule data, prior runtime evidence showed no win, and Microsoft positions it as
experimental/non-production. The EP matrix for this model family is now complete: **CUDA is
the only viable GPU path**; DML computes wrong logits; NvTensorRtRtx claims zero nodes (two
structural causes); WinMLCG is unloadable and GenAI-incompatible.

### WinMLCG raw-ORT retest (O-38, 2026-12-18) — plumbing works, EP still claims zero nodes

A pasted how-to claimed the CG blocker was only NuGet plumbing (install
`Microsoft.Windows.AI.MachineLearning` 2.9.42-experimental, register `WinMLCGEp.dll`, done).
Tested decisively with a scratch raw-ORT console app (`D:/Dev/Trackdub_Workspace/aion-cg-rawtest`,
not committed):

- **Plumbing claims verified**: the package deploys `WinMLCGEp.dll`, native `onnxruntime.dll`
  **1.30.1**, the managed `Microsoft.ML.OnnxRuntime.dll`, and `D3D12\D3D12Core.dll` beside the
  app; `RegisterExecutionProviderLibrary("WinMLCGExecutionProvider", …)` succeeds;
  `GetEpDevices()` enumerates the EP on the NVIDIA GPU (`backend=winmlcg, version=0.4.0`); the
  fp16 export **loads** in ~0.5 s — so O-37's CLI load failure was CLI-specific, not model
  incompatibility.
- **Paste's C# sample is not genuine Microsoft code**: it does not compile against the real
  bundled API (`Vendor`→`EpVendor`, `OrtHardwareDeviceType.Gpu`→`GPU`, `Metadata`→`EpMetadata`,
  `MemoryInfo`→`GetMemoryInfo(type)`); both cited Learn pages contain no C# at all (C++ sample
  only). Flow right, code hallucinated.
- **Placement verification (profiling JSON, per-node provider attribution)**: the CG session
  ran **100% of nodes on CPUExecutionProvider — zero nodes claimed by WinMLCGExecutionProvider**
  — in both configurations: `ORT_DISABLE_ALL` (1014/1014 nodes CPU, 4477 ms vs 432 ms CPU
  baseline) and `ORT_ENABLE_ALL` (786/786 nodes CPU, 837 ms vs 422 ms, logits bit-identical,
  maxAbsDiff=0). Silent full CPU fallback — the same O-34 failure mode as NvTensorRtRtx, now
  confirmed for a third EP. The earlier logits "divergence" (maxAbsDiff 0.028) was an artifact
  of comparing optimized vs unoptimized CPU graphs, not GPU compute.

**Updated conclusion**: even with correct raw-ORT wiring, WinMLCG claims zero nodes for this
export family (likely the same structural causes as O-36: contrib layer-norms and If-subgraphs
with external-data RoPE initializers). Combined with GenAI-incompatibility (O-37) and
Microsoft's experimental/non-production positioning, WinMLCG stays ruled out. The standing
rule is reinforced: **EP evidence must verify placement (profiling/partitioning), not
registration or latency** — registration ≠ acceleration, three EPs now.

## Verified export / manifest readiness (assessed 2026-12-17)

The benchmarked files are Microsoft's official export (see Model identity above), so no
re-export pipeline run is needed for governance — only pinning. Verified facts for a
`bundled-models.manifest.json` entry:

- source: `microsoft/Aion-1.0-Instruct-2.3B-ONNX-WebGPU`, revision
  `1677687f0a7ff7d635dbaf2d00e82f5fa5d42c7b` (2026-11-18), license MIT (cardData + tags)
- `model.onnx.data` sha256 `685d5d028f951401…` (1,291,678,720 bytes), `model.onnx` sha256
  `3a3f5c67c1bcc70d…` (1,092,291 bytes) — both match the repo's LFS oids
- runs on CPU and CUDA despite the WebGPU label (measured above); DirectML untested (above)

A manifest entry is deliberately **not** added here: the candidate engine family
(`aion-genai`) has no engine wiring yet, and AGENTS.md forbids faking readiness — the entry
should land together with the engine path and a new `GenAiTranslationPromptFormat` case for
the Aion chat template.

## What this means for Trackdub

- Aion runs within Trackdub's existing GenAI pins (0.20.0 / ORT 1.32.0) on CPU and CUDA with
  no new runtime dependency, and the repo's `Config.ClearProviders()`/`AppendProvider`
  selection works unchanged.
- On an RTX 5070, 72–82 decode tokens/s makes on-device condensation of dubbing segments
  effectively instant; CPU at ~14–17 tokens/s is usable for short outputs only.
- Against the bundled Phi-3.5-mini on the same 10-case probe, Aion is the better
  instruction-follower for condensation-shaped work (clean "output only" adherence, word caps
  respected) at comparable speed — while Phi-3.5-mini broke constraints on four cases. The
  remaining Aion weaknesses are small but real: occasional word substitution under
  "no additions" instructions, added quotation marks once, one 2-word cap overrun, and one
  earlier name drop under a keep-names instruction. A larger eval on real segment data is
  still the gate before trusting it for fact-preserving condensation.
- Spanish and German condensation both worked; the English-dominant training mix still argues
  against replacing the multilingual translation models — Aion remains a candidate *addition*
  for instruction-shaped text stages.
- Adoption path: engine family alongside `phi-genai`/`qwen-genai`, a new prompt-format case
  for the Aion chat template, and a manifest entry pinned to the official export revision and
  hashes above — landing together, per the readiness rule.
