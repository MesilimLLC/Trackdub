# CG EP spike (Windows ML 2.9 experimental)

Experimental, standalone harness for the Windows ML CG EP (`WinMLCGExecutionProvider`). It runs any ONNX model with seeded synthetic inputs on CPU, DirectML or the CG EP, dumps outputs, and compares two runs numerically. It pins `Microsoft.Windows.AI.MachineLearning` `2.9.42-experimental` locally and does not inherit Trackdub's build policy or central package pins. Trackdub itself stays on the stable pin. The CG EP is not supported for production or Store apps. ([Windows ML CG EP](https://learn.microsoft.com/windows/ai/new-windows-ml/supported-execution-providers#windows-ml-cg-ep-experimental), [CGC backend](https://learn.microsoft.com/windows/ai/new-windows-ml/runtime/model-compilation-execution))

## Use

```powershell
dotnet build -c Release
$exe = '.\bin\Release\net8.0-windows10.0.18362.0\win-x64\CgEpSpike.exe'
& $exe devices
& $exe run <model.onnx> --ep CG --dim batch_size=1 --dim encoder_sequence_length=64 --fill attention_mask=1 --runs 50 --out out\cg
& $exe run <model.onnx> --ep CPU --dim batch_size=1 --dim encoder_sequence_length=64 --fill attention_mask=1 --out out\cpu
& $exe compare out\cpu out\cg
```

- `--dim symbol=value` pins a free dimension, both in the generated input and in the session (`AddFreeDimensionOverrideByName`). CGC lowering requires static shapes. `--dim input:index=value` shapes only the input.
- `--fill input=value` sets an integer input's constant value; float inputs are seeded uniform [-1, 1].
- `--epctx-dump out.onnx` writes an EPContext model; run it again with `--ep CG` to reuse the compiled program.
- `--opt none|basic|all` sets the ORT graph optimization level; `--no-cpu-fallback` sets `session.disable_cpu_ep_fallback`.

## Findings (2026-12-17)

Host: Windows 11 Pro 10.0.26300, NVIDIA GeForce RTX 5070, driver 621.47 (the CGC-recommended driver), Windows ML 2.9.42-experimental. Not a Trackdub production path. The host CPU was at 100% load from unrelated processes throughout, so steady-state latencies are noisy. Treat them as ranges, not a ranking.

| Model | Result on CG EP |
| --- | --- |
| whisper-tiny **GenAI-builder** export, `encoder.onnx` | Session creation fails. CGC can't lower the packed-QKV `com.microsoft:Attention` contrib op, and the EP claims the node anyway, so there's no CPU partition or fallback. The failure repeats with `--opt none`, so the contrib op is in the source graph and wasn't added by ORT fusion. This doesn't contradict Microsoft's validated `whisper-encoder`/`whisper-decoder` list: that list names standard-op exports, which were not tested here. Next test: an Optimum (standard-op) Whisper export. |
| opus-mt-en-es, `encoder_model.onnx` (Optimum export, standard ops), dynamic dims | Fails: "input must have a static shape". |
| Same, dims pinned with `--dim` | Runs. Output matches CPU to maxAbs ~2e-6 (cosine 1.000000), the same agreement as DirectML. |
| opus-mt-en-es, `decoder_model_merged.onnx` | Inconclusive. ORT shape inference rejected the synthetic empty-past inputs before CG compiled anything. |

Latency (opus-mt encoder, ms; each figure from a separate process):

| Shape | EP | Session create | Steady-state median (range over rounds) | Min (range over rounds) |
| --- | --- | --- | --- | --- |
| 1×64 | CG | 42–52 s | 6–36 | 3.0–4.1 |
| 1×64 | DML | 10–22 s | 3–26 | 1.3–8.2 |
| 1×64 | CPU | 1–4 s | 18–34 | 12.9–16.1 |
| 4×256 | CG | 42–45 s | 27–49 | 6.4–22.6 |
| 4×256 | DML | 6–9 s | 22–57 | 4.2–9.7 |
| 4×256 | CPU | 1 s | 256–509 | 183–208 |

Min latency is the figure least affected by host contention. It doesn't favour CG: DML had the lower min in most rounds. Round 1's 6.4 ms CG vs 26 ms DML medians were noise, not a CG win.

- The compile cost is paid in every process, with no cache across processes by default.
- EPContext works: `--epctx-dump` wrote a 1 KB stub `.onnx` plus a 418 MB `.mlir` side file (source ONNX is 210 MB). Reloading it cut session creation to 19 s, and the outputs were identical.
- Under this load, CG and DirectML land in the same range on this model, with no measurable CG win. Both are about 10× faster than CPU at 4×256.

## What this means for Trackdub

- The GenAI exports Trackdub ships (contrib `Attention`/`GroupQueryAttention`, dynamic KV) won't run on the CG EP as-is. A CG path would need standard-op, static-shape exports (fixed-capacity KV cache for decoders), which means separate artifacts.
- The CG EP fails session creation on unsupported ops instead of partitioning, so any use needs an explicit fallback to another provider.
- A 40–50 s first compile, and still 19 s from an EPContext artifact, is far worse than the CPU and DML session creation measured here.
- Re-measure on an idle host, and on AMD and Intel GPUs, before concluding anything about speed. The interesting case is a DirectML replacement on non-NVIDIA hardware.
