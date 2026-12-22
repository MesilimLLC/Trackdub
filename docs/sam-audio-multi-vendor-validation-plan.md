# SAM Audio beyond NVIDIA: multi-vendor validation plan

AMD Radeon, Apple Silicon, Intel Arc, and Qualcomm Snapdragon: which SAM Audio separation lanes Trackdub can claim, on what hardware, and what evidence would change the call.

Trackdub (local-first AI dubbing workstation, C#/.NET) · Prepared 22 December 2026, sequence revised for hardware in hand · Status: plan. Apple has community measured results; Radeon, Intel, and Qualcomm have none yet for SAM Audio.

> **Hardware actually accessible:** one machine, AMD CPU and NVIDIA GPU (RTX 5070 benchmark evidence on record). No Radeon, Intel, Apple, or Qualcomm hardware, and no budget to buy cards for this. The sequence (pages 2 and 9) therefore front-loads everything that machine can settle, packages the rest for community testers or rental, and defers the remainder. **An AMD CPU does not enable ROCm:** ROCm needs a Radeon GPU. No gate, threshold, or claim rule is weakened because hardware is unavailable; unvalidated stays unclaimed.

> **Working recommendation, to be falsified:** ship one native **GGUF sidecar lane** (audio.cpp: Vulkan on Radeon and Intel, Metal on Apple) as the non-NVIDIA path. Keep the **Python full-fidelity lanes** (ROCm on Radeon, XPU on Intel, MPS on Apple) experimental or reference-only until automatic span prediction and candidate ranking prove they are worth a second runtime. Treat **Qualcomm as ARM64 CPU-only** until a bounded spike proves otherwise. No vendor enters Trackdub's public hardware matrix without real-hardware parity and timing results on the shared corpus (page 7).

## The decision this plan settles

For each vendor: claim support or not, on which hardware floor, through which runtime, with which prompt features, and at what support cost? The Radeon analysis from the earlier draft is retained in full (page 3); Apple, Intel, and Qualcomm are held to the same corpus, metrics, and licensing gate rather than given vendor-specific softer bars.

### How to read the numbers

**MEASURED** observed on hardware (community results are labelled as such) **ESTIMATED** derived, not yet observed **THRESHOLD** proposed pass/fail line for Michael to ratify or move. Thresholds are proposals, not facts, wherever they appear.

> **Feature asymmetry to keep in view:** the GGUF and MLX lanes offer text, manual time-span, and (GGUF only) masked image/video prompts. Automatic span prediction and candidate ranking exist only in Meta's official Python. Every Python lane in this plan therefore has to win on those two features, not on speed or parity ties.

### Contents

Unified decision matrix (p.2) · Radeon (p.3) · Apple (p.4) · Intel (p.5) · Qualcomm (p.6) · Shared corpus and metrics (p.7) · Gates and licensing (p.8) · Sequencing, template, sources (p.9).

## Unified vendor decision matrix

| Vendor | Access | Proposed shipping lane | Experimental / reference lane | Evidence today | Claim if gates pass |
| --- | --- | --- | --- | --- | --- |
| **Apple Silicon** | **Rental** hourly Mac, only when claim matters | audio.cpp Metal GGUF sidecar | MLX (Swift or Python) as performance upgrade; MPS Python reference only | **MEASURED** community: MPS float32 on M4 Max; Swift-MLX Base on M5 Max. Strongest non-NVIDIA story. | Apple Silicon, 16 GB unified-memory floor **THRESHOLD** |
| **AMD Radeon** | **Tester** community RX 7800 XT class | audio.cpp Vulkan GGUF (RX 6000/7000/9000) | ROCm PyTorch, official Python (RX 7000/9000 only) | No SAM Audio results on named Radeon cards yet. audio.cpp reports CUDA/Vulkan/Metal testing. | Radeon RX 6000+, 8 GB VRAM floor **THRESHOLD** |
| **Intel** | **Tester** community Arc B580 class | Same Vulkan GGUF binary: Arc discrete + Core Ultra Arc iGPU | PyTorch XPU official Python; OpenVINO/NPU out of scope | No SAM-specific Intel validation found. PyTorch validates Arc A/B and Core Ultra Arc hardware generally. | Arc A770/B570/B580 class + named Core Ultra iGPUs, only as tested |
| **Qualcomm Snapdragon** | **Deferred** borrowed/rented machine only | ARM64 CPU GGUF, Small model (coverage, not speed) | Spike 1: Adreno Vulkan build. Spike 2: QNN/Hexagon paper feasibility | No audio.cpp Windows ARM64 package found; no QNN SAM Audio export exists. | CPU-only wording until a spike passes; no GPU/NPU claim |
| **NVIDIA (reference)** | **In hand** RTX 5070 + AMD CPU | Official Python on CUDA; TensorRT RTX ONNX lane if spike passes | TensorRT RTX spike first (companion checklist); feature-value testbed for span prediction and ranking | Upstream-supported path; produces the parity reference for all vendors. | Already the baseline; not re-litigated here |

### Validation order: hardware in hand first, then tester, rental, deferred

1. **TensorRT RTX spike first** (companion checklist). Fully validatable today on the RTX 5070; decides native WinML lane vs CUDA pack.
2. **CUDA reference baseline and corpus,** including span-prediction/reranking feature-value test. Every other vendor compares against this.
3. **Vulkan GGUF parity on NVIDIA:** runtime/weights correctness only. Earns **no** Radeon or Intel driver claim.
4. **CPU fallback RTF on the AMD CPU** (Small): universal floor and Qualcomm coverage expectation. Does not enable ROCm.
5. **Tester-ready harness** for community Radeon/Intel cards (RX 7800 XT / Arc B580 class): scripted download-and-run, pins, results template.
6. **Apple by hourly Mac rental** only when the Mac claim matters; **Qualcomm deferred** until a Snapdragon machine is borrowed or rented.

> **One runtime, four vendors, is the point.** Every additional shipping runtime multiplies install support, driver matrices, and update breakage. A vendor lane that needs its own runtime must beat the GGUF lane audibly, not tie it.

**Claim wording follows tested scope.** Examples of honest matrix copy: "Apple Silicon, 16 GB+" only after the floor machine passes; "Intel Arc B-series discrete" without implying iGPU support; "Snapdragon X (CPU separation, slower)" rather than "Snapdragon accelerated." Untested generations are listed as untested, not omitted silently.

## Radeon: Vulkan GGUF ships, ROCm must earn its cost (access: tester)

**Hypotheses.** H1 coverage: Vulkan GGUF runs acceptably on RX 6000/7000/9000 through the standard Adrenalin driver, no ROCm install. H2 parity: Q8_0 output is indistinguishable from the CUDA reference in blind A/B. H3 feature value: span prediction and ranking measurably improve intermittent-dialogue separation. H4 support: the ROCm dependency stack (perception-models, ImageBind, CLAP, torchcodec) installs and survives driver updates.

| Dimension | Route A: Vulkan GGUF (audio.cpp) | Route B: ROCm PyTorch (official Python) |
| --- | --- | --- |
| **Coverage** | RX 6000/7000/9000 via normal Vulkan driver **ESTIMATED**; no named Radeon card validated yet. | RX 7000/9000 only (RX 7600 to 7900 XTX, RX 9050 to 9070 XT), Windows 11 25H2 and Linux. RX 6000 gaming cards are not on AMD's ROCm list. |
| **Prompts / features** | Text, manual time-span, masked image/video. No span prediction, no ranking. | Text, visual, span, plus `predict_spans=True` and `reranking_candidates=k` (CLAP/Judge/ImageBind rankers). |
| **Weights** | GGUF F32/BF16/Q8_0 (Small/Base/Large). Q8_0 VRAM **ESTIMATED**: Small ~3.2 GB, Base ~4.0 GB, Large ~6.1 GB. | Official gated Hugging Face checkpoints; ranker and span-predictor weights download separately. |
| **Install burden** | Bundle binary + GGUF. User installs nothing beyond their existing driver. | Python environment, ROCm wheels matched to gfx target, driver coupling, four risky dependencies. |
| **License surface** | audio.cpp Apache 2.0; converted SAM weights remain under Meta's SAM License. | SAM License on code and weights; gated checkpoint access is user-facing friction. |

**What makes each route wrong:** A, audible Q8_0/BF16 degradation or missed speed thresholds; B, no repeatable feature gain or failed clean installs; both, if the licensing/watermark gate (p.8) cannot clear.

### Radeon hardware: a minimum set that can falsify both routes

| Card | Class | Routes | What it decides |
| --- | --- | --- | --- |
| RX 6600 / 6700 XT (8-12 GB) | RDNA 2, Vulkan-only | A | H1 coverage on the oldest cards; 8 GB floor vs Large Q8_0 **ESTIMATED** ~6.1 GB. |
| RX 7600 (8 GB) | RDNA 3 floor, ROCm-listed | A + B | Cheapest head-to-head; ROCm install and VRAM floor. |
| RX 7800 XT (16 GB) | RDNA 3 mainstream | A + B | Likely median user card; primary parity/timing reference. |
| RX 9060 XT (8/16 GB) | RDNA 4 mainstream | A + B | Current generation; the 8 GB variant is the hard case. |
| RX 9070 XT (16 GB) | RDNA 4 flagship | A + B | RDNA 4 ceiling; gfx1201 ROCm target. |

**Minimum viable set:** RX 6700 XT class, RX 7600, RX 7800 XT, RX 9070 XT; RX 7900 XTX (24 GB) is stretch, for Large + ranking at k=8. Borrowed cards count only with a complete pin sheet.

### Radeon pins to record

- [ ] OS build (Windows 11 25H2 required for Route B claims), Adrenalin driver version, GPU/VRAM, system RAM, CPU.
- [ ] Route A: audio.cpp release/commit, GGUF name, quant, SHA-256, Vulkan backend flags. Route B: ROCm, PyTorch/torchvision/torchaudio versions, gfx target (e.g. gfx1100, gfx1201), Python version, SAM Audio commit, checkpoint revisions.
- [ ] Both: model size, exact prompt, seed, chunk settings, output sample rate.

**Ship/no-ship:** Route A ships on G0-G3 + G5 (page 8). Route B ships only if G4 feature value and G5 clean installs (3/3 fresh images, survives one Adrenalin update) also pass. **Flip evidence:** feature-on wins at least 75% **THRESHOLD** with clean installs promotes B to primary; G4 failure on CUDA or driver-update breakage closes ROCm permanently.

## Apple Silicon: proven platform, three lanes, one shipping choice (access: rental)

**Hypotheses.** A1: audio.cpp Metal GGUF matches CUDA parity on the shared corpus, so Apple needs no special runtime. A2: MLX is enough faster on mainstream Macs to justify a second Apple-only runtime. A3: a 16 GB unified-memory floor holds for Base without swap-driven collapse on long-form clips. No CoreML/Neural Engine SAM Audio port was found; ANE acceleration is not promised anywhere in Trackdub copy.

| Lane | Evidence today | Role in plan |
| --- | --- | --- |
| **Metal GGUF (audio.cpp)** | Same runtime/weights format as the Radeon Vulkan lane; audio.cpp reports Metal testing. No SAM-on-Mac timings in hand yet. | **Ship first** if parity gate passes. One sidecar packaging story across vendors. |
| **MLX (Swift / Python)** | **MEASURED** community: Swift-MLX Base, 3.8 s per 10 s clip, 7.5 GB peak, 97-111 dB parity vs upstream PyTorch fp32 on M5 Max (58 clips). Text and time-span prompts only; no visual, ranking, or span prediction. | Performance upgrade path. Adopt only if it beats Metal GGUF by the margin on this page. |
| **MPS Python (SAM Audio Lab)** | **MEASURED** community, M4 Max 128 GB, float32: 5 s clips Small text+regions+object 6.45 s, Base text 13.65 s, Large text 12.78 s; 30 s Small 24.63 s. SAM 3 visual tracking added 379.53 s and visual encoder 29.20 s on a 5 s video. Not a controlled benchmark. | Reference and visual-prompt proof only. Python + gated checkpoints + two environments is not a shipping runtime. |

> **Watermark split inside MLX:** the Swift-MLX bundle runs upstream's AudioSeal watermark branch with no off switch, while mlx-audio's Python decode path does not apply it. The Swift bundle also restores the `align_masked_video` term whose absence in other MLX conversions caused silent targets in 8 of 160 draws. Lane choice is therefore also a licensing-posture choice; record watermark presence per build (page 8).

### Apple hardware, pins, and thresholds

| Machine class | Role | What it decides |
| --- | --- | --- |
| Base M1/M2, 16 GB | Floor | Whether the 16 GB claim holds: Base model, long-form, memory pressure and swap under a realistic Trackdub session. |
| M4, 24/32 GB | Mainstream | Primary parity and timing reference; the machine marketing copy will implicitly promise. |
| M4 Max / M5 Max | Ceiling | Large model headroom; reproduces community measured conditions for comparison. |

### Apple pins to record

- [ ] Chip, unified memory, macOS version/build, thermal state at start (cold vs heat-soaked), power source.
- [ ] Lane versions: audio.cpp release/commit and GGUF hash, or MLX / mlx-swift / Swift package version and bundle revision, or MPS Python environment lockfile.
- [ ] Per run: peak unified-memory footprint, memory-pressure level, swap used before/after, sustained RTF on long-form (first minute vs last minute, to expose thermal throttling).

### Ship/no-ship **THRESHOLD** (proposed)

- **Metal GGUF ships** if it passes the shared parity gate (page 8) and warm RTF is at most 1.0 with Base on M4 mainstream and at most 2.0 on the M1/M2 16 GB floor, with no swap growth on long-form at the floor.
- **MLX replaces or joins it** only if MLX is at least 1.5x faster than Metal GGUF at equal parity on mainstream hardware, or Metal GGUF fails parity/speed where MLX passes. A tie keeps one runtime.
- **Visual prompting** ships on Apple only via a lane that actually implements it (GGUF masked image/video, or MPS reference); MLX text/span-only scope must be reflected in UI copy, not papered over.

**Flip evidence:** Metal GGUF parity failure with MLX passing flips Apple to MLX-first despite runtime divergence. Floor-machine swap or throttling collapse raises the claimed floor to 24 GB rather than shipping a claim the base machines cannot honour.

## Intel: same Vulkan binary, XPU as the experiment (access: tester)

**Hypotheses.** I1: the Radeon Vulkan GGUF binary runs correctly on Arc discrete and Core Ultra Arc iGPUs through Intel's Vulkan driver, at marginal validation cost. I2: iGPU shared-memory behaviour still allows a usable floor claim with enough system RAM. I3: PyTorch XPU can host official SAM Audio Python after device-selection changes, if features ever justify it. No SAM-specific Intel validation was found.

| Route | Scope | Known risks |
| --- | --- | --- |
| **A: Vulkan GGUF** | Arc A770 16 GB, B580 12 GB, B570 10 GB; Core Ultra Arc iGPUs (Meteor/Arrow/Lunar/Panther Lake). VRAM is not the blocker on discrete cards. | Vulkan subgroup/precision quirks per generation; driver-version sensitivity; iGPU memory sharing with the OS and Trackdub itself. |
| **B: PyTorch XPU Python** | Official SAM Audio Python on XPU wheels. PyTorch validates Arc A/B-series and Core Ultra Arc (Meteor/Arrow/Lunar, Panther Lake on newer releases) on Windows 11 and Linux. | XPU does not hide behind `torch.cuda`: device selection must change `cuda` to `xpu` throughout, plus the same dependency risk as ROCm (perception-models, ImageBind, CLAP, torchcodec). Arc A-series lacks native FP64 if any code path needs it. |
| **OpenVINO / Intel NPU** | No SAM Audio export exists. | Out of scope. Revisit only as a separately approved export project, never as a matrix promise. |

### Minimum hardware and Intel-specific checks

- [ ] **Discrete:** B580 12 GB (mainstream claim) and A770 16 GB (oldest generation, FP64 absence). B570 10 GB if a 10 GB floor claim is wanted.
- [ ] **iGPU:** one Lunar Lake or Arrow Lake laptop at 16 GB and, if obtainable, 32 GB system RAM. Record shared-memory allocation, system RAM floor, and behaviour when Trackdub, the OS, and separation contend for the same pool.
- [ ] Re-run the smoke subset after one Intel driver update (support-cost measurement).

### Intel pins, thresholds, and flip evidence

### Pins to record

- [ ] GPU model/generation, VRAM or shared-memory configuration, system RAM, Intel graphics driver version, OS build.
- [ ] Route A: audio.cpp release/commit (same build as Radeon where possible), GGUF hash, Vulkan device selection. Route B: PyTorch XPU wheel versions, Python version, SAM Audio commit, and the exact `cuda`-to-`xpu` patch diff, kept minimal and upstreamable in spirit.
- [ ] iGPU runs additionally: memory pressure, pagefile/swap activity, and whether separation degrades when a video timeline is open in Trackdub.

### Ship/no-ship **THRESHOLD** (proposed)

- **Discrete Vulkan ships** per card class that passes shared parity (page 8) with warm RTF at most 1.0 (Base, B580 class) and clean OOM behaviour. Claim only generations actually tested; A-series and B-series are separate claims.
- **iGPU ships** only if Base completes long-form at RTF at most 2.0 on the tested RAM configuration without swap thrash. Otherwise iGPUs get Small-only wording or no claim; a discrete pass never silently extends to iGPUs.
- **XPU Python** follows the ROCm rule: experimental unless the CUDA feature-value gate passes *and* 3/3 clean installs succeed. Porting effort is capped at 2 days to first separation; beyond that it waits for upstream.

**Flip evidence:** Vulkan correctness failures confined to one generation (e.g. A-series precision quirks) drop that generation, not Intel entirely. Conversely, if Intel Vulkan needs vendor-specific kernel workarounds in audio.cpp, its marginal-cost premise is dead and Intel drops out of the tester-harness priority order. An XPU lane that installs cleanly while ROCm does not would make Intel, not Radeon, the full-fidelity Python reference.

## Qualcomm Snapdragon: CPU-only until a spike proves otherwise (access: deferred)

**Hypotheses.** Q1: ARM64 CPU GGUF (Small) is usable enough as an honest coverage offer on Snapdragon X Elite/Plus and X2 class machines. Q2: Adreno Vulkan can beat Oryon CPU by enough to justify a Windows ARM64 GPU build. Q3: QNN/Hexagon is feasible at all for a flow-matching transformer plus DACVAE codec. Q3 starts as the least likely: the Hexagon HTP backend requires quantized models and fixed input shapes, so QNN means ONNX export, INT8/INT16 quantization, and static-shape graph surgery, with real audio-quality risk. That is a port project, not a validation task.

| Lane / spike | Scope and kill criteria |
| --- | --- |
| **Shipping offer: ARM64 CPU GGUF** | Small model, text/span prompts. Ships if parity passes and warm RTF is at most 4.0 **THRESHOLD** on X Elite class, with UI copy that sets slow expectations. This is a coverage claim, never a performance claim. |
| **Spike 1: Adreno Vulkan build** (time-box 3 days) | Build audio.cpp for Windows ARM64 CPU+Vulkan; test Adreno correctness and speed vs Oryon CPU on 8 corpus clips. Precedent: llama.cpp ggml Vulkan on Snapdragon X needed driver workarounds (e.g. `GGML_VK_PREFER_HOST_MEMORY=1`). **Kill** if correctness fails, speed gain is under 1.5x **THRESHOLD**, or it needs per-driver hacks Trackdub would own. |
| **Spike 2: QNN feasibility** (paper only, 2 days) | Operator-coverage audit of transformer + codec against QNN HTP, static-shape strategy (fixed clip windows), quantization quality risk assessment. No code commitment. **Kill** if core ops fall back to CPU, shapes cannot be fixed without breaking chunking, or INT8/INT16 quality risk cannot be bounded before building. |

**Hardware/pins:** one Snapdragon X Elite or Plus machine (16 GB minimum, 32 GB preferred) and X2 class when available. Record SoC, RAM, Windows ARM64 build, GPU/NPU driver versions, audio.cpp build configuration, and QAIRT/QNN SDK versions if spiked. No audio.cpp Windows ARM64 package was found, so even the CPU lane starts with a build task, not a download.

**Flip evidence:** Spike 1 passing with margin promotes Adreno to a real validation lane beside Intel iGPU. Spike 2 surviving paper review earns only a scoped prototype decision, not a matrix entry. CPU RTF missing threshold means Qualcomm gets no claim at all rather than a claim users regret.

### Spike deliverables, whichever way they land

- [ ] Spike 1: build recipe or failure log, correctness diff vs CPU on the 8 clips, RTF table CPU vs Adreno, and the exact driver workarounds required, if any.
- [ ] Spike 2: operator-coverage table (HTP / CPU fallback / unsupported), fixed-window chunking design, quantization calibration data plan, and an effort estimate with unknowns named.
- [ ] Either spike ending in kill is a successful outcome: it converts an open-ended porting risk into a recorded no.

## Shared corpus and metrics: one bar for every vendor

Trackdub separates dialogue for re-voicing, so the corpus targets dubbing failure modes. All clips rights-clean (self-recorded, public-domain, or permissively licensed; source and license logged per clip): **THRESHOLD** 24 clips of 10-60 s plus 2 long-form pieces of 5-10 min, frozen under version control with hashes. Any corpus change re-runs the baseline; results across corpus versions are never compared.

| Case | Clips | Failure it exposes |
| --- | --- | --- |
| Dialogue over music / effects / ambience | 7 | Bleed into target; dialogue thinning or ghosting in residual. |
| Overlapping and same-gender speakers | 6 | Wrong-speaker capture where pitch does not disambiguate. |
| Quiet/distant dialogue; intermittent target | 6 | Target dropped as noise; the case span prediction exists for. |
| Silence and pure ambience | 3 | Hallucinated target content where none exists. |
| Masked-video prompt; long-form | 2 + 2 | Visual parity; chunk-boundary artifacts, drift, memory growth. |

**Reference baseline:** official SAM Audio Python on NVIDIA CUDA, once per clip/model, `predict_spans=False`, `reranking_candidates=1`, recorded seed. Then features one at a time on CUDA (span prediction; ranking k=4, k=8; both). If a feature does not help on CUDA, it cannot justify any Python lane on any vendor.

### Three scores, kept separate

- **Parity:** log-spectral distance and correlation vs CUDA reference (median and worst clip); structured bleed listening (severity 1-3, two listeners); blind A/B; binary silence integrity. **THRESHOLD** pass at 70% no-difference-or-better, zero unanimous-worse clips.
- **Performance:** cold load, warm RTF at 10 s/60 s/long-form, peak VRAM or unified/shared memory **MEASURED** (replacing estimates), chunk-boundary listening, forced-OOM clean failure.
- **Support burden:** clean-machine install steps, download size, driver/OS update breakage, error quality, uninstall cleanliness, scored 1-5 per lane. Interventions are the metric; minutes are secondary.

### Blind A/B protocol

- [ ] Randomized order, level-matched, target and residual judged separately; listener chooses better separation or no difference, per clip, without knowing lane or vendor.
- [ ] Two listeners minimum, one of them not the person who ran the separation. Disagreements are logged with clip IDs, not averaged away.
- [ ] The 8 hardest clips (overlap, same-gender, quiet, silence) form the early parity subset for every lane; full-corpus A/B is required before any public claim.

## Gates: every lane ships on evidence or not at all

| Gate | Question | Pass **THRESHOLD** | On fail |
| --- | --- | --- | --- |
| **G0 License** | Can bundled weights ship legally, watermark intact? | SAM License travels with weights/derivatives on every vendor build; watermark position reviewed. | Stop. No bundled lane ships; user-downloads-weights only, if at all. |
| **G1 Smoke** | Does it run at all? | Small separates 3 clips on each vendor's floor hardware. | Lane dead until upstream changes; max 2 days debugging (Qualcomm spikes per page 6). |
| **G2 Parity** | Does it match CUDA? | Blind A/B at least 70% no-difference-or-better; no unanimous-worse clip; silence clean. | Try higher precision once (BF16/F32). Still failing: lane does not ship. |
| **G3 Performance** | Fast and stable enough? | Per-vendor RTF/memory thresholds (pages 3-6); OOM/pressure fails cleanly. | Smaller default model, raised hardware floor, or drop the class. |
| **G4 Features** | Do span prediction + ranking earn a Python lane? | Feature-on beats feature-off at least 65% of blind judgements on intermittent/quiet clips, CUDA first, then reproduced on ROCm/XPU. | Python lanes stay experimental/reference regardless of G1-G3. |
| **G5 Support** | Can users install and keep it? | GGUF/MLX bundled, zero extra installs. Python: 3/3 clean installs, survives one driver/OS update. | Explicitly unsupported opt-in at most. |

### Licensing and watermark gate (G0 detail)

SAM Audio is commercially usable under Meta's custom SAM License; it is not Apache/MIT. Bundled weights or derivatives (GGUF, MLX bundles) must carry the SAM License and cannot be relicensed as Trackdub open core, so the SAM component stays separately noticed in open core and gated shell alike. Official checkpoints are Hugging Face gated, which is why bundled converted weights are the lower-friction path, subject to the license travelling with the files. Meta can amend the license and terminate for breach; accept that residual risk explicitly or the feature does not ship.

Upstream outputs carry an AudioSeal watermark. audio.cpp has stated its final version will return audio without the added watermark, and mlx-audio's decode path already omits it, while the Swift-MLX port preserves it. Treat unwatermarked output as a **legal-review flag, not a feature**: ship no unwatermarked build and strip nothing until counsel confirms the SAM License permits it. Every validation run records watermark presence per lane.

**Decision record:** each lane ends with a one-page verdict naming gate results G0-G5, the exact hardware floor claimed, feature scope shipped, and flip evidence that would reopen the decision. A lane with no verdict page is not shipped, however good its demo looked.

## Sequencing: what the machine in hand can settle, in order

Accessible hardware: AMD CPU, NVIDIA RTX 5070. No Radeon/Intel/Apple/Qualcomm hardware, no budget to buy cards. Conclusions, gates (p.8), thresholds, and claim rules unchanged; only order and route to evidence change. **AMD CPU does not enable ROCm** (Radeon GPU required).

1. **TensorRT RTX spike (in hand).** Companion checklist on the SAM Audio ONNX graphs: op census, node placement, per-graph precision, parity vs CUDA EP, DiT timing. Decides native WinML lane vs CUDA pack. G0 licensing/watermark review alongside (no hardware needed).
2. **CUDA baseline and corpus (in hand).** Hash the 24-clip + 2 long-form corpus (p.7); CUDA reference per clip/model; span prediction and reranking one at a time. If features fail on CUDA, ROCm/XPU lanes lose their reason to exist before any tester is recruited.
3. **Vulkan GGUF parity on NVIDIA (in hand, limited claim).** Validates runtime, GGUF weights, quant parity, sidecar packaging. **Runtime/weights correctness only:** no Radeon/Intel driver claim, no matrix change on this alone.
4. **CPU fallback RTF on AMD CPU (in hand).** Small model warm RTF/memory. Universal fallback floor and Qualcomm coverage expectation; page 6 threshold still applies on real Snapdragon hardware.
5. **Tester-ready harness (Radeon + Intel via community).** Scripted download-and-run: pinned audio.cpp build, GGUF hashes, corpus subset, driver/OS/GPU capture, node-placement/driver evidence, template below, one-command output bundle. RX 7800 XT / Arc B580 class first, then floor cards. Complete pin sheet required; parity listening stays with Michael.
6. **Apple rental; Qualcomm deferred.** Hourly Mac rental only when the Mac claim matters (floor + mainstream, p.4). Qualcomm timing/spikes wait for a borrowed/rented Snapdragon machine; no Snapdragon claim meanwhile.
7. **Decision:** matrix exactly as tested (vendor, generation, floor, lane, features, access route); untested explicitly unclaimed. Hardware-blocked = unvalidated, never passed.

### Results template: one row per run

| Field | Record |
| --- | --- |
| Run ID / date / tester; access route (in hand / tester / rental / deferred); vendor, lane, model, quant/bundle revision + hash |  |
| Hardware, memory configuration, driver/OS build, runtime pins |  |
| Clip ID, prompt type/text, seed, chunk settings |  |
| Cold load (s), warm RTF, peak memory/pressure/swap **MEASURED** |  |
| Spectral distance vs CUDA ref; bleed severity; silence integrity |  |
| Blind A/B outcome; watermark present?; errors verbatim; gate verdict G0-G5 |  |

### Sources

Meta SAM Audio, models, span prediction, re-ranking, SAM License: [github.com/facebookresearch/sam-audio](https://github.com/facebookresearch/sam-audio)

audio.cpp SAM Audio GGUF, prompt types, CUDA/Vulkan/Metal testing, watermark note: [huggingface.co/audio-cpp/SAM-Audio-GGUF](https://huggingface.co/audio-cpp/SAM-Audio-GGUF)

AMD ROCm on Radeon (RX 9000, select RX 7000, Windows/Linux): [rocm.docs.amd.com/projects/radeon-ryzen](https://rocm.docs.amd.com/projects/radeon-ryzen/en/latest/)

SAM Audio Lab, MPS float32 M4 Max measured timings: [github.com/jrterven/sam-audio-lab.git](https://github.com/jrterven/sam-audio-lab.git)

Swift-MLX Base bundle, M5 Max timing/parity, watermark and align_masked_video notes: [ai.gitcode.com/hf_mirrors/mlx-community/sam-audio-base-swift-fp16](https://ai.gitcode.com/hf_mirrors/mlx-community/sam-audio-base-swift-fp16)

PyTorch XPU, validated Intel hardware, cuda-to-xpu migration, A-series FP64: [docs.pytorch.org/docs/main/notes/get_start_xpu.html](https://docs.pytorch.org/docs/main/notes/get_start_xpu.html)

Qualcomm QNN on Windows Snapdragon: [docs.qualcomm.com/doc/80-62010-1/topic/run-qnn.html](https://docs.qualcomm.com/doc/80-62010-1/topic/run-qnn.html); HTP static-shape/quantization case: [huggingface.co/trsdn/parakeet-tdt-0.6b-v3-htp-int8-8s](https://huggingface.co/trsdn/parakeet-tdt-0.6b-v3-htp-int8-8s)

Context verified 22 December 2026. Community timings are single-machine measurements, not controlled benchmarks. All thresholds are proposed until Michael ratifies them.
