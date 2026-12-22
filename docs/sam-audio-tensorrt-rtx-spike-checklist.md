# SAM Audio on TensorRT RTX: one-day spike checklist

Can the four SAM Audio ONNX graphs run on WinML's `NvTensorRtRtxExecutionProvider` well enough to become Trackdub's native Windows NVIDIA lane, instead of the several-GB CUDA runtime pack?

Trackdub (local-first AI dubbing workstation, C#/.NET) · Prepared 22 December 2026 · Status: spike plan. No TensorRT RTX results for these graphs exist yet. Every threshold is a **[Threshold]** proposal for Michael to ratify or move.

> **Hypothesis, to be falsified in one day:** the DiT ODE-step graph and the DACVAE decoder (the hot graphs: 32 DiT evaluations plus one decode per clip) place fully on TensorRT RTX at fp16 or mixed precision, at parity with the CUDA EP reference, fast enough warm and cheap enough cold that Trackdub can drop the CUDA pack for SAM Audio on Windows RTX machines.

> **Evidence rule for the whole spike: "it ran" is no evidence.** Trackdub on Windows (main 07c7e86) plans SAM Audio as [Cuda, Cpu] but actually runs it on CPU: the isolated CUDA worker does not execute it and WinML's ORT build lacks `CUDAExecutionProvider`. Implicit CPU fallback can hide inside a session reporting tensorrt-rtx, so every claim here needs node-placement evidence from ORT profiling, never the session provider label. Microsoft's own WinML docs warn that graph partitioning and fallback depend on provider, model, and session settings, and an EP's presence does not guarantee support for every operator, dtype, or shape [3].

### Starting assets (fixed for the spike)

- `tonythethompson/sam-audio-small-onnx`: four fp32 opset-21 graphs, about 2.9 GB total: DACVAE codec encoder, T5-base text encoder, single DiT ODE-step graph, DACVAE codec decoder.
- Fixed "speech" prompt vector in that package; text prompting only. No visual prompting, span prediction, or reranking. Scope parity with the GGUF lane, not with official Python.
- Decoder exported via TorchScript tracer because `torch.export` cannot trace its LSTM. That LSTM is a named risk, not a detail.
- DiT inputs: noisy `[B,T,256]`, features `[B,T,128]`, text `[B,L,768]`, time `[B]`. Latent rate 25 frames/sec (48 kHz / 1920 hop), so T = 125 / 250 / 750 for 5 / 10 / 30 s clips.
- Inference: 16 midpoint ODE steps = 32 DiT evaluations, host-side loop; per-call overhead counts 32 times.

### Kill order: cheapest falsification first

| Phase | Question | Time-box | Kill outcome |
| --- | --- | --- | --- |
| 0-1 | Pins + op census: do risky ops exist before anything runs? | 45 min | Unsupported op in DiT/decoder with no rewrite |
| 2 | Per-graph placement: are DiT and decoder fully on TRT RTX? | 2 h | Hot-graph CPU fallback |
| 3 | Precision + parity vs CUDA EP reference | 2 h | No precision setting is both fast and clean |
| 4-6 | Timing, dynamic T, failure modes | 2 h | Warm RTF or cold build unshippable |
| 7-8 | Decision gate + results table | 30 min | Verdict recorded either way |

**Stop rule:** a kill at any phase ends the spike; write the verdict from the results table (page 6). TensorRT RTX EP supports Ampere and later RTX GPUs (RTX 30xx+) [1]; older cards stay on CUDA or CPU regardless.

## Phase 0: Preflight pins — 15 min

No result counts without its pin sheet. A placement or timing number without versions is exactly the stale-evidence problem this spike exists to fix.

- [ ] GPU model, VRAM, compute capability; confirm Ampere or later (RTX 30xx+) [1]. Record whether it is the floor card or ceiling card for the claim.
- [ ] Driver version and driver model: TensorRT RTX on Windows supports only the WDDM driver, not TCC [2].
- [ ] Windows build; WinML runtime version; ORT version; TensorRT RTX EP version and how it was obtained (WinML on-demand EP download vs standalone EP ABI plugin). Note: the built-in ORT TensorRT RTX EP is deprecated in favor of the standalone EP ABI plugin [1]; record which one Trackdub would actually ship through.
- [ ] TensorRT RTX runtime version specifically. This decides known limitations: BF16 depthwise convolution/deconvolution was unsupported through 1.4 and enabled in 1.5 [2]. Do not assume; pin it.
- [ ] SHA-256 of all four .onnx files plus external-data files; opset; file sizes. Any graph edit during the spike gets a new hash and a note.
- [ ] Exact clip set frozen: 5 s, 10 s, 30 s rights-clean clips (dialogue over music/ambience), fixed seed, fixed "speech" prompt vector, target and residual both saved for every run.
- [ ] CUDA EP reference outputs generated first (or confirmed on disk) for the same clips, seed, and prompt. Parity without a reference is opinion.
- [ ] Engine/runtime cache directories emptied and their paths recorded, so cold-build timing in Phase 4 is actually cold.

## Phase 1: Graph inventory, before running anything — 30 min

Static analysis only. The goal is a list of predicted failures to check in Phase 2, written down before results can rationalize them.

- [ ] Op census per graph: every op type with counts, dtypes, and dynamic axes. Save as a table; it becomes the denominator for placement percentages.
- [ ] Flag known-unsupported ops: `NonZero`, `NonMaxSuppression`, `Multinomial` are unsupported in TensorRT RTX [2]. Any occurrence in DiT or decoder is a predicted kill or rewrite.
- [ ] Flag custom/domain ops and contrib ops. Custom operators are not supported [2]; each one is a fallback or failure candidate.
- [ ] Decoder: locate the LSTM node(s), their dtype and sequence-length dependence. Confirm how the TorchScript tracer represented it (single `LSTM` op vs unrolled cells); unrolled cells change both placement and timing.
- [ ] Codec graphs: count depthwise/grouped Conv and ConvTranspose nodes, strides and dilations. Convolutions with both non-unit stride and dilation are unsupported at all precisions [2]; BF16 depthwise support depends on pinned version (Phase 0).
- [ ] Snake activations: how are they expressed (decomposed Sin/Mul/Add chains vs fused)? Decomposed chains place fine but may miss fusion; record node count per Snake.
- [ ] Weight norm: folded into weights at export or present as runtime Div/Mul chains? Unfolded weight norm adds nodes and precision-sensitive divisions.
- [ ] T5 encoder: check for ops/dtypes that force fp32 (large-magnitude activations are the fp16 overflow risk in Phase 3); note sequence length L for the fixed prompt.
- [ ] DiT: attention pattern (MatMul/Softmax shapes over T), any data-dependent shapes, `Loop`/`If`/`Scan` control flow, and whether B is fixed at 1.
- [ ] Write predicted placement per graph (full / partial / fail, with named suspect nodes) before Phase 2. Score the predictions afterwards; surprises are findings.

> **Phase 1 kill:** an unsupported or custom op inside the DiT graph with no semantics-preserving rewrite stops the spike here. The same op in the T5 encoder (run once per clip) is a hybrid-lane note, not a kill.

## Phase 2: Per-graph EP assignment — 2 h

One graph at a time, synthetic inputs at T=250 (10 s), before any end-to-end run. Placement evidence comes from ORT profiling output and verbose partition logging, plus `nv_dump_subgraphs` / `nv_detailed_build_log` provider options where available [1].

### Method, identical for all four graphs

- [ ] Create the session with `NvTensorRtRtxExecutionProvider` only, CPU fallback disabled or explicitly measured: either omit `CPUExecutionProvider` so unsupported nodes fail loudly, or keep it and count every CPU-assigned node from the profile. Never infer placement from the provider list.
- [ ] Enable ORT profiling; record per-node EP assignment and per-node time. Compute placement two ways: percent of nodes on TRT RTX, and percent of execution time on TRT RTX. The second number is the one that matters.
- [ ] Count device-boundary copies (Memcpy nodes in the profile). A graph that is 98% placed but copies across the boundary inside a hot loop can still be slow; DiT copies repeat 32 times.
- [ ] Record session creation outcome separately from execution: engine build success, build warnings, partition count (one TRT subgraph vs many fragments).
- [ ] Compare against Phase 1 predictions; name every node that fell back and why (unsupported op, dtype, shape, or unknown).

### Per-graph pass bars **[Threshold]** (proposed)

| Graph | Runs per clip | Pass bar | Named risks |
| --- | --- | --- | --- |
| **DiT ODE step** | 32 | 100% of nodes and time on TRT RTX; zero boundary copies per call | Attention shapes over T; data-dependent ops; fp32 MatMul/Conv followed by cast can fail build [2] |
| **DACVAE decoder** | 1 | 100% of time on TRT RTX; LSTM placed, not fallen back | LSTM support; depthwise ConvTranspose precision; Snake chains |
| DACVAE encoder | 1 | At least 95% of time on TRT RTX | Depthwise conv; stride+dilation combos [2] |
| T5 text encoder | 1 (cacheable per prompt) | Placement recorded; CPU acceptable if timed and bounded | fp16 overflow (Phase 3); fixed prompt makes output cacheable |

> **Phase 2 kill:** any CPU fallback inside the DiT graph, or decoder LSTM fallback that dominates decode time, kills the pure TRT RTX lane. The remaining question becomes hybrid (page 6), not "try harder today." Fragmentation matters too: a DiT graph split into many small TRT subgraphs with CPU glue between them fails the spirit of the bar even if node percentage looks high; report subgraph count and boundary copies, not just percentages.

### Also record

- [ ] Whether CUDA graphs help or hurt: enabled by default via `enable_cuda_graph` [1], but ORT cautions against them when input shapes or bindings change frequently. DiT shape is fixed within a clip and changes across clips; test both settings in Phase 4, note the option here.
- [ ] Exact provider options used (`device_id`, `nv_max_workspace_size`, profile shapes, cache path) per graph, so Phase 4 timing is reproducible [1].
- [ ] Any silent behavior: session reports success while profile shows CPU nodes. Each instance is logged as a Trackdub provenance bug to fix regardless of spike outcome.

## Phase 3: Precision matrix and parity — 2 h

The graphs are fp32; TensorRT RTX speed lives at fp16/bf16, and NVIDIA states it has prioritized optimizing 16-bit floating point [2]. Precision is therefore per-graph, not global: expect a mixed answer and design the matrix to find it.

### Matrix: run what placement allows, record every cell

| Graph | fp32 | fp16 | bf16 | Expected friction |
| --- | --- | --- | --- | --- |
| DiT ODE step | Baseline correctness | Primary candidate | Fallback candidate | Accumulation over 32 evaluations; small per-step error compounds through the ODE loop |
| DACVAE decoder | Baseline | Candidate | Version-dependent | BF16 depthwise deconv unsupported before TRT-RTX 1.5 [2]; LSTM precision |
| DACVAE encoder | Baseline | Candidate | Version-dependent | Depthwise conv; latent scale sensitivity feeding DiT |
| T5 encoder | Likely keeper | Overflow suspect | Candidate | T5 activations overflow fp16; runs once and prompt output is cacheable, so fp32 cost is small |

- [ ] For each cell: build success/failure with exact error text, placement re-verified (precision changes can change partitioning; Phase 2 evidence does not carry over).
- [ ] Check for inf/NaN in outputs per cell, especially T5 fp16 and DiT late ODE steps. Silent inf that becomes silence or noise downstream is a fail, not a parity miss.
- [ ] Watch the known build trap: FP32 MatMul/Convolution/Deconvolution followed by a cast to lower precision can fail engine build [2]. Mixed-precision graph surgery must avoid creating that pattern.
- [ ] Decide where conversion happens: exported fp16/bf16 graph variants vs runtime precision flags. Record which; Trackdub ships graph variants, so each shipped variant needs its own hash and parity row.

### Parity vs CUDA EP reference (same clips, seed, prompt)

- [ ] Per-graph tensor parity first (encoder latent, T5 embedding, one DiT step, decoder waveform from identical latent): max abs error, relative L2, cosine similarity. Localizes error before the ODE loop amplifies it.
- [ ] End-to-end waveform similarity for target and residual: SNR or scale-invariant SNR vs reference, plus spectral distance (log-mel L1). Report per clip length.
- [ ] Listening spot check, target and residual, reference vs candidate, level-matched: dialogue intelligibility, musical artifacts, residual leakage. Numbers pass and ears fail is a fail.
- [ ] Watermark presence checked in candidate output exactly as in the reference path; record present/absent per precision cell. A precision change that strips or corrupts the watermark is a licensing finding, not a footnote.
- [ ] Determinism: same input twice, same output? Note any run-to-run variance from JIT or kernel selection.

> **Parity bars **[Threshold]** (proposed):** per-graph cosine similarity at least 0.999 at the chosen precision; end-to-end target SNR vs reference at least 30 dB; listening spot check with no audible degradation on 3/3 clips. fp32 cells should be near-exact; if fp32 parity fails, the problem is placement or graph semantics, and precision tuning stops until that is explained.

## Phase 4: End-to-end timing — 60 min

- [ ] Cold: empty caches, first session creation per graph timed separately (engine build + JIT), then first full clip. ORT claims JIT engine builds in seconds and a runtime cache (`nv_runtime_cache_path`) cuts repeat load time [1]; measure both claims on these graphs, do not inherit them.
- [ ] Warm RTF (processing time / clip duration) at 5, 10, 30 s, median of 3 runs, chosen precision per graph. Report DiT loop time, codec time, T5 time, and host overhead separately; a single RTF hides where the 32 calls went.
- [ ] Per-DiT-call overhead: warm single-call latency at T=125/250/750, with CUDA graphs on and off [1]. Multiply honestly by 32.
- [ ] Peak VRAM during 30 s run; workspace setting (`nv_max_workspace_size`) recorded. Note headroom against an 8 GB card, the plausible floor.
- [ ] Comparison anchors, same machine and clips: current Windows CPU path (the honest status quo) and CUDA EP reference timing. TRT RTX must beat the first decisively and approach the second to justify replacing the pack.
- [ ] Cache behavior: second process launch with warm runtime cache; cache size on disk; what happens when cache is deleted or the driver updates.

## Phase 5: Dynamic-shape behavior — 30 min

T scales with duration at 25 frames/sec, so every clip length is a new shape unless profiles say otherwise. ORT exposes `nv_profile_min/opt/max_shapes` and `nv_multi_profile_enable` for explicit optimization profiles [1].

- [ ] Run T values across and beyond the profile: 5, 10, 30 s plus an odd length (e.g. 7.3 s) and a long one (60 s, T=1500) if memory allows. Record per-shape JIT/rebuild pauses.
- [ ] Test default (auto) profiles vs explicit min/opt/max set from Trackdub's real chunk lengths. Which ships is a product decision; the spike prices both.
- [ ] Shape-change sequence in one session (10 s, then 5 s, then 30 s): recompilation each time, or cached specializations? This is the real editing-session pattern.
- [ ] Out-of-profile behavior: error, silent rebuild, or fallback? Silent fallback here invalidates Phase 2 evidence at other lengths; verify placement again at the largest T.

## Phase 6: Failure modes — 30 min

- [ ] Unsupported op: force one (or use a Phase 1 suspect) and capture the exact error and whether the session fails or silently partitions around it.
- [ ] OOM: largest T on the smallest available VRAM budget (workspace cap or long clip). Clean error vs crash vs driver reset; does Trackdub survive it?
- [ ] Version mismatch: engines are not forward-compatible across TensorRT RTX runtime upgrades and must be rebuilt [2]. Simulate stale cache: old cache directory, new runtime. Rebuild cleanly or fail?
- [ ] EP absent: machine without the WinML EP downloaded, Windows Update paused or blocked. What does Trackdub detect, and what does the user see? Fallback must be explicit in UI and provenance, never silent CPU.
- [ ] Pre-Ampere or non-NVIDIA machine: lane selection must exclude TRT RTX before session creation, not after a failed build.

## Phase 7: Decision gate — 15 min

| Verdict | Evidence required **[Threshold]** (proposed) | What it means for Trackdub |
| --- | --- | --- |
| **Adopt TRT RTX lane** | DiT + decoder 100% placed; parity bars met at chosen precision; warm RTF at most 0.5 at 10 s on the floor card; cold build at most 60 s total with cache reuse after; dynamic T handled without silent fallback; failure modes explicit | Native WinML lane for RTX 30xx+; CUDA pack becomes optional for SAM Audio; provenance records placement, not provider label |
| **Hybrid** | DiT fully placed and fast, but codec (usually decoder LSTM) or T5 fails placement/parity at speed precision | DiT on TRT RTX, codec on CUDA EP or CPU with timed, bounded cost. Only worth it if the CUDA pack can still shrink or the CPU codec cost is small against 32 DiT calls saved |
| **Keep CUDA pack** | DiT fallback/fragmentation, no precision cell both fast and clean, warm RTF worse than CUDA EP by more than 2x, or cold/JIT behavior unshippable | Broaden the CUDA worker to execute SAM Audio; TRT RTX revisited only on a named trigger (below) |

**Flip evidence, named in advance:** adopt flips to keep-CUDA if placement evidence at 30 s contradicts 10 s, or a driver/runtime update breaks cached engines without clean rebuild. Keep-CUDA flips back if a TensorRT RTX release removes the specific blocker found (as 1.5 did for BF16 depthwise [2]) or the decoder is re-exported without the LSTM. Hybrid flips to adopt if the failing graph is fixed by re-export, not by hoping.

**Regardless of verdict:** Trackdub gains node-placement verification on Windows and provenance that records actual placement. That fix is owed even if TRT RTX loses, because the current CPU-in-disguise state is how stale smoke evidence happened.

## Phase 8: Results table (fill during the spike) — 15 min

| Graph | Precision | Placement (% time, subgraphs, copies) | Parity vs CUDA EP | Warm latency | Verdict |
| --- | --- | --- | --- | --- | --- |
| DiT step | fp32 / fp16 / bf16 |  | cos, rel L2 | per call, T=250 |  |
| DACVAE decoder | fp32 / fp16 / bf16 | LSTM placed? | waveform SNR | 10 s clip |  |
| DACVAE encoder | fp32 / fp16 / bf16 |  | latent cos | 10 s clip |  |
| T5 encoder | fp32 / fp16 / bf16 |  | embedding cos, inf? | per prompt |  |
| **End to end** | chosen mix | re-verified at 30 s? | SNR, listening, watermark | RTF 5/10/30 s, cold build, peak VRAM |  |

Attach to the table: pin sheet (Phase 0), op census (Phase 1), ORT profile files per graph, exact error texts, and the prediction scorecard. One row per graph x precision actually run; empty cells say "not run" with the phase that killed them.

### Sources

[1] ONNX Runtime, NVIDIA TensorRT RTX Execution Provider: Ampere+ support, EP options (`nv_dump_subgraphs`, profile shapes, runtime cache, CUDA graphs), EP ABI deprecation. [onnxruntime.ai/docs/execution-providers/TensorRTRTX-ExecutionProvider.html](https://onnxruntime.ai/docs/execution-providers/TensorRTRTX-ExecutionProvider.html)

[2] NVIDIA TensorRT-RTX release notes 1.1-1.5: unsupported `NonZero`/`NonMaxSuppression`/`Multinomial`, WDDM-only, BF16 depthwise limits and 1.5 fix, stride+dilation limit, FP32-then-cast build failure, engines not forward-compatible. [docs.nvidia.com/deeplearning/tensorrt-rtx/latest/getting-started/release-notes-1/1.5.html](https://docs.nvidia.com/deeplearning/tensorrt-rtx/latest/getting-started/release-notes-1/1.5.html)

[3] Microsoft Learn, Windows ML execution providers: partitioning/fallback caveats, `NvTensorRTRTXExecutionProvider`. [learn.microsoft.com/en-us/windows/ai/new-windows-ml/command-line/concepts/execution-providers-devices](https://learn.microsoft.com/en-us/windows/ai/new-windows-ml/command-line/concepts/execution-providers-devices)

Graph inventory, Trackdub Windows state (main 07c7e86), and friction list: verified in conversation 22 December 2026. Thresholds are proposals, not measurements; no TensorRT RTX numbers for these graphs exist until this spike runs.
