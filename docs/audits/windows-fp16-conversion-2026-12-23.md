# Windows FP16 conversion and TensorRT RTX validation

## Scope

Offline conversion of the 134 cached ONNX graphs under `D:\Trackdub\model-cache`.
Variants are written under `D:\Trackdub\model-cache-fp16`. Original graphs and
external weights are preserved. Production routing, provider pins, guards and
memory admission are unchanged.

The target is **TensorRT RTX**, using EP ABI **0.5.1**, CUDA **13**, and the pinned
TensorRT RTX runtime **1.8.1**. These are read from
`runtime/trt-rtx-ep.manifest.json`; this work does not upgrade them.

## Outcome

The conversion batch and the 12 hardware smokes are complete.

| Conversion state | Graphs |
|---|---:|
| Converted and passed standalone checking | 79 |
| Already FP16 or nonfloating | 8 |
| Conversion or checking failed | 47 |
| Pending | 0 |

- The original SCRFD graph passed at its 640×640 production size with the default
  allocator. **The FP16 copy did not:** memcheck exposes an allocation-order
  defect that appears to be in the TensorRT RTX runtime.
- Original and FP16 2D106 both passed at their 192×192 production size with the
  default allocator and no memcheck errors. FP16 2D106 does not have the SCRFD
  defect.
- In Trackdub smokes of 12 FP16 targets, SCRFD and the DeepFilterNet3 encoder hit
  that defect. **A locally patched provider cleared both**, and the other ten were
  clean with and without it. See
  [the provider fix](#local-provider-fix-and-trackdub-retest).
- **The converted Whisper base encoder gave wrong transcripts on TensorRT RTX.** Its
  layer norms overflow FP16. The converter is fixed and the 37 affected graphs we
  converted have been rebuilt. Only Wav2Vec2, which was downloaded as FP16, still has
  the weakness. See [the overflow](#whisper-fp16-overflow) and
  [the rebuild](#rebuilt-graphs).
- **The published FP32 vocoder of Qwen3-TTS 1.7B CustomVoice was broken**: one constant held
  garbage. The published file, its manifest pin and the local FP16 copy are now corrected.
  See [the vocoder](#qwen3-tts-17b-customvoice-vocoder).
- On 30 s of speech, the provider fix changed no Spleeter, Parakeet or Whisper base
  output. See [real-speech runs](#real-speech-runs).
- VRAM use was not measured.
- No converted variant is qualified for production.

## Microsoft normalization schema

The Qwen ASR decoder exports contain `SimplifiedLayerNormalization` in the
default ONNX domain. ONNX Runtime defines this experimental contrib operator,
but the standalone ONNX checker does not supply its schema.

`ort_schemas.py` registers a checker schema derived from Microsoft's
`onnxruntime/core/graph/contrib_ops/contrib_defs.cc` at
`296b0cd68f736d06d098b7e6b28eb929875fc7fc`, lines 4349–4406.
It declares:

- Input `X` and scale, output `Y`, and optional saved inverse standard variance.
- `axis=-1`, `epsilon=1e-5`, and `stash_type=FLOAT`.
- Floating input/output constraints and FP32/FP64 saved statistics.
- Output type and shape inference, including the reduced saved-statistics shape.

Registration is local to the Python conversion/checker process. It does not
rewrite the exported operator's domain or install a runtime kernel. The Python
schema rejects undeclared attributes; Microsoft's schema permits unchecked
attributes. All observed model attributes are declared.

Full ONNX validation remains enabled with `full_check=True`. Nodes that emit
saved statistics retain FP32 computation so FP16 conversion does not change the
statistics contract. Single-output normalization nodes can convert to FP16.

The first retry of both Qwen ASR 0.6B decoders passed full checking after schema
registration. Ten focused tests passed, covering external weights, integer
preservation, control flow, existing mixed precision, reused graph outputs,
normalization conversion and invalid normalization attributes/types/axes.

## Precision and validation limits

The converter preserves public I/O types and integer tensor data. Floating
weights are converted where their operator contracts permit it. Blocked
operators retain floating boundaries and receive casts.

Packed quantized weights remain packed. In particular, the Qwen forced aligner
still contains `MatMulNBits`; changing its floating tensors does not make it a
fully FP16 export. See the forced-aligner result below.

Schema validation establishes graph consistency, not numerical parity,
task quality, accelerator support or successful execution.

## Hardware runs

Cold and warm smokes use the diagnostic CLI from
`D:\Dev\td-win-ep-placement-60d24d7d`, Compute Sanitizer memcheck, and ORT graph
profiles. `TRACKDUB_AUDIT_SYNC_ALLOCATOR=1` enables the diagnostic synchronous GPU
allocator override. This override is not a production change.

Cold means a fresh case workspace without prior Trackdub engine or EP-context
artifacts. Warm uses that case's resulting workspace. These names do not imply
that the NVIDIA driver or operating-system caches were cleared.

The runner records provider node events separately from the sanitizer verdict.
Zero sanitizer errors without TensorRT RTX execution is not a GPU pass.
Windhawk remains stopped, as observed before these runs.

Generic smokes set every dynamic input dimension to 1, feed default-filled
tensors and discard the outputs. A pass shows that the graph executed at that
shape, not that its results are correct.

### Results with the synchronous allocator

| Case | Input exercised | Cold | Warm | TensorRT RTX events per run | Memcheck |
|---|---|---|---|---:|---|
| 2D106 | `1x3x192x192`, production size | passed 15.197 s | passed 4.529 s | 1 | 0 errors |
| SCRFD | `1x3x1x1`; production uses 640×640 | passed 18.508 s | passed 6.081 s | 1 | 0 errors |
| Qwen ASR 0.6B | none recorded | failed 83.910 s | failed 86.180 s | 0 | 0 errors, not a GPU verdict |
| Silero | none recorded | failed 19.050 s | failed 2.693 s | 0 | 0 errors, not a GPU verdict |
| SepFormer | none recorded | failed 12.085 s | failed 8.589 s | 0 | 0 errors, not a GPU verdict |
| Wav2Vec2 alignment | none recorded | failed 38.416 s | failed 22.273 s | 0 | 0 errors, not a GPU verdict |

Times include Compute Sanitizer overhead and the allocator override. They cannot
be compared with the unsanitized FP32 times in the placement audit.

### SCRFD with the default allocator

The default allocator is the production configuration. The original and converted
graphs were retested at 640×640 with one real video frame, using the production
letterbox and normalization. Cold and warm runs gave the same outcomes.

| Default allocator | Original | FP16 |
|---|---|---|
| 640×640, 50 inferences, no sanitizer | passed | passed |
| 640×640, 3 inferences, memcheck | 0 errors | 125 errors, process crashed |
| 1×1, 1 inference, memcheck | 0 errors | 167 errors, failed |
| 640×640, 3 inferences, initcheck | 0 errors | 0 errors |

**Original:** no correctness problem was found on TensorRT RTX.

**FP16:** blocked for TensorRT RTX routing by the allocation-order defect below. The
local provider fix clears it, but Trackdub does not ship that provider.

Both graphs found 13 candidate boxes at the production score threshold of 0.3,
the same count as the original graph on CPU. Compared with CPU, the largest
top-box coordinate difference was 0.02 px for the original and 0.14 px for FP16.
First and last inference outputs were bit-identical across cold and warm runs for
each graph.

#### FP16 allocation-order defect

Memcheck reports 2-byte writes in the `k_repacker` kernel that are "potentially
made before memory is allocated". An Nsight Systems trace of the FP16 graph shows
the cause:

1. During the first inference, the runtime calls `cudaMallocAsync` for five
   9,728-byte buffers on the CUDA default stream.
2. It writes to them from a different stream, created as non-blocking.
3. No wait, event or synchronization call occurs between the allocations and the
   writes.

CUDA does not order a non-blocking stream after the default stream implicitly.
NVIDIA documents unsynchronized use of an allocation from another stream as
undefined behavior. The original graph makes no asynchronous allocations on the
default stream.

The launches come from `tensorrt_rtx_1_8.dll`, not from Trackdub code. This points
to a defect in the TensorRT RTX runtime's FP16 convolution setup.

The defect was reported to NVIDIA as
[NVIDIA/TensorRT-RTX-EP-ABI#19](https://github.com/NVIDIA/TensorRT-RTX-EP-ABI/issues/19).
The [report](nvidia-trt-rtx-fp16-conv-report-2026-12-23.md) reproduces it with a single FP16
convolution and a standalone program that contains no Trackdub code. NVIDIA had not
confirmed it when this audit was updated, and the Compute Sanitizer 2026.4.0 release
notes were not checked for a related known issue.

No wrong output was observed. In the trace, each buffer reused memory last freed
on the stream that then wrote to it. That probably explains the correct results,
but nothing guarantees it for other workloads.

The error totals are not counts of separate defects. Each log contains 20 invalid
writes. Memcheck destroys the CUDA context after a memory access error by default,
which explains the later API errors, the failed inference and the crash. With only
the allocation-order check disabled, FP16 passed with 0 errors.

#### What clears the FP16 finding

| 640×640 configuration | Result |
|---|---|
| Graph capture off | still fails memcheck |
| Kernel launches serialized | still fails memcheck |
| Synchronous allocator, graph capture on | first inference passes, second fails |
| Synchronous allocator, graph capture off | 0 memcheck errors; 50 inferences pass |

The second-inference failure affects both graphs and also occurs without the
sanitizer. Memcheck shows `cudaMalloc` being called during stream capture, which
CUDA does not permit. The NVIDIA report mentions this failure, but it has not been
filed separately. **Passes in the synchronous-allocator table above cover one
inference each**, and that allocator avoids the allocation-order defect. 2D106 was
therefore [retested with the default allocator](#2d106-with-the-default-allocator).

The working combination gives bit-identical outputs but removes the speed benefit.

#### Local provider fix and Trackdub retest

The TensorRT RTX runtime is closed source, but its provider is open and can supply
the allocator. The local fix installs one that waits for each default-stream
allocation to finish before returning the buffer. It is commit `1809e18` on a
[public branch](https://github.com/tonythethompson/TensorRT-RTX-EP-ABI/tree/fix/async-allocator-default-stream),
based on NVIDIA's `19b2293`, and is described in
[a comment on the NVIDIA issue](https://github.com/NVIDIA/TensorRT-RTX-EP-ABI/issues/19#issuecomment-7988363844).

The provider was built with and without the fix. Both builds ran the same smokes in
the diagnostic Trackdub CLI with FP16 graphs from `model-cache-fp16`, the official
1.8.1 runtime, ORT 1.30.1, the default allocator and memcheck:

| Trackdub smoke target | FP16 graphs run on TensorRT RTX | Unmodified | With fix |
|---|---|---:|---:|
| SCRFD | `scrfd_500m` | 131 errors, failed | 0, passed |
| DeepFilterNet3 | `enc` | 136 errors, failed | 0, passed |
| 2D106 | `2d106det` | 0, passed | 0, passed |
| Spleeter | `vocals` | 0, passed | 0, passed |
| Sortformer | `model` | 0, passed | 0, passed |
| Whisper tiny, base, small | encoder and decoder of each | 0, passed | 0, passed |
| Parakeet TDT 0.6B v3 | encoder and joint decoder | 0, passed | 0, passed |
| Nemotron ASR 0.6B | encoder and joint decoder | 0, passed | 0, passed |
| MADLAD `trt-fp16` | encoder and decoder | 0, passed | 0, passed |
| Qwen3-TTS 0.6B CustomVoice | `talker_prefill` | 0, passed | 0, passed |

Both failing logs show `k_repacker` writes to memory that is potentially not yet
allocated: 20 for SCRFD and 32 for DeepFilterNet3. DeepFilterNet3's buffer is 20,480
bytes, against 9,728 for SCRFD.

**What this does not show:**

- The smokes use synthetic inputs and discard the outputs, so they do not test output
  quality. Input sizes vary: SCRFD ran at 1×1 and DeepFilterNet3 on one frame, while the
  Whisper encoders got 3,000 frames and Sortformer 3,040. Separately, SCRFD FP16 at
  640×640 gave byte-identical outputs with both builds outside Trackdub.
- Only the listed graphs ran. The DeepFilterNet3 decoders, Spleeter accompaniment and
  the other Qwen3-TTS graphs were not tested in the smokes.
- Trackdub's normal stages reject these FP16 files because their hashes are pinned.
  The speech runs below used a private copy of the CLI with changed pins.
- One RTX 5070 was used, and the provider is a local build, not an NVIDIA release.

Trackdub still uses NVIDIA's 0.5.1 provider. SCRFD and DeepFilterNet3 FP16 stay blocked
for TensorRT RTX until NVIDIA fixes the defect or Trackdub ships a patched provider.

#### Real-speech runs

Trackdub's own stages ran on 30 s of English speech (a 6.3 s fixture repeated) with FP16
graphs and each provider build. Every run below is confirmed on TensorRT RTX by its ORT
trace. The voice-activity model ran on DirectML and the Parakeet feature extractor on CPU.

| Stage | Unmodified and patched provider | Compared with full precision |
|---|---|---|
| Spleeter separation | byte-identical stems | at most 77 of 32,768 steps from FP32 on TensorRT RTX |
| Parakeet TDT 0.6B v3 | identical text and timing | 81 words against 83; differs by a repeated "We will" at a segment join |
| Whisper base, first conversion | identical text and timing, **both wrong** | unrelated text: "I'm going to be a little bit of the way" |
| Whisper base, fixed conversion | patched provider only | identical text and timing to FP32 on TensorRT RTX |

- The provider fix neither helps nor harms these stages. None of them hit the
  allocation defect in the smokes, and SCRFD and DeepFilterNet3 were not run on real media.
- **Sortformer FP16 was not tested.** The stage stopped before inference, with either
  provider, reporting its voice-activity model as not cached although the file was present.
  The cause was not investigated.
- The first attempts are excluded: they reported success but had fallen back to DirectML,
  because the isolated test profile had no TensorRT RTX license acceptance.
- The clip repeats one sentence group, so this is a sanity check, not an accuracy benchmark.
  Stage times are not reported because other work was using the machine.

#### Whisper FP16 overflow

The Whisper exports spell out layer normalization as separate steps, including squaring
each centered activation. In Whisper base, activations reach about 503 after the fourth
encoder layer. Their squares, about 253,000, exceed FP16's maximum of 65,504. On TensorRT RTX,
22 or 23 values became infinite in each of the last five layer norms.

| Whisper base encoder, against FP32 on CPU | Largest difference | Correlation |
|---|---:|---:|
| First conversion on CPU | 0.15 | 1.00000 |
| First conversion on TensorRT RTX | 11.96 | 0.82682 |
| Fixed conversion on TensorRT RTX | 1.23 | 0.99998 |

**CPU checks hide this defect**, as did the smokes, which discard outputs. DirectML also
transcribed the first conversion correctly. The FP16 decoder was accurate on TensorRT RTX.

`convert.py` now computes the square, mean, epsilon and square root in FP32. It inserts the
casts itself because the conversion library's `node_block_list` silently skips tensors that
have no `value_info`, as in these exports. A regression test covers it.

After the first conversion, 38 of the 87 graphs in `model-cache-fp16` computed this variance in
FP16: all Whisper sizes, nine OPUS encoders, 16 Qwen3-TTS graphs, the CosyVoice speech
tokenizer, the Qwen forced aligner and Wav2Vec2. Wav2Vec2 was already FP16 when downloaded.

#### Rebuilt graphs

The other 37 were rebuilt with the fixed converter and replaced in `model-cache-fp16`. Their
weights, inputs and outputs are identical to the first conversion; the only added operators are
the FP32 casts. A repeat scan of all 87 graphs finds the pattern only in Wav2Vec2. The scan does
not cover fused normalization operators or subgraphs.

Each rebuilt graph was compared with its FP32 original on CPU, using the same inputs:

| Rebuilt graphs | Run on | Result |
|---|---|---|
| Whisper tiny, base, small, medium, large-v3 | TensorRT RTX | greedy transcript identical to FP32 for each size |
| 9 OPUS encoders | TensorRT RTX | largest difference 0.011, correlation 1.00000 |
| 8 Qwen3-TTS talker graphs | TensorRT RTX | correlation at least 0.9967 |
| CosyVoice speech tokenizer | TensorRT RTX | 98.1% of tokens match, the same as before the rebuild; 100% on CPU |
| Qwen forced aligner | CPU only | largest difference 0.05, correlation 1.00000 |
| 4 Qwen3-TTS code predictors | CPU only | largest difference 0.014, correlation 1.00000 |
| 4 Qwen3-TTS vocoders | CPU only | three at correlation 0.99999; 1.7B CustomVoice had a [broken source](#qwen3-tts-17b-customvoice-vocoder) |

No rebuilt graph produced a NaN or infinity in the outputs compared. Seven of the first
conversions were also rerun on TensorRT RTX, and four were clearly wrong:

| First conversion on TensorRT RTX | Correlation | Rebuilt |
|---|---:|---:|
| OPUS en-es encoder | 0.84718 | 1.00000 |
| Whisper small encoder | 0.94873 | 0.99997 |
| Whisper small decoder | 0.10783 | 0.99999 |
| Qwen3-TTS 0.6B CustomVoice `talker_prefill` hidden states | 0.87895 | 0.99965 |

Whisper small repeated "The train leaves at noon" until the token limit. The rebuilt pair gives
the FP32 transcript.

**Problems the rebuild does not fix:**

- **Qwen3-TTS 0.6B Base vocoder and code predictor on TensorRT RTX.** Engine creation fails for
  the FP32 originals, the first conversion and the rebuilt graphs. Of the other three variants,
  only the repaired 1.7B CustomVoice vocoder was tried there, and it runs.
- **Wav2Vec2** needs a separate fix, starting from an FP32 export.

**Limits:** Whisper used 6.3 s of speech. The OPUS and Qwen3-TTS inputs were synthetic. These runs
used ONNX Runtime directly with the locally patched provider, not Trackdub. Only Whisper base has
run in a Trackdub stage with the fixed conversion.

#### Qwen3-TTS 1.7B CustomVoice vocoder

The decoder transformer's 32 rotary position frequencies should fall from 1 to 0.00013. In the
original published FP32 `vocoder.onnx` that constant, `onnx::Expand_551`, instead starts with -1.8e24 and
8.4e-43, and the values after them are zero. This looks like uninitialized memory saved by the
export; the export itself was not reproduced. The other three Qwen3-TTS vocoders have the correct
values and give the same FP32 output as each other. **FP16 conversion did not cause this**, but it
clipped the garbage to -65,504.

`repair_qwen_vocoder.py` replaces that one constant and refuses any other source file. The FP16
graph was rebuilt from the repaired source and replaced in `model-cache-fp16`; its weights did not
change. Each row is compared with the 1.7B Base FP32 vocoder on CPU:

| CustomVoice vocoder | Speech, CPU | Random codes, CPU | Speech, TensorRT RTX |
|---|---:|---:|---:|
| Original FP32 | 0.97366 | 0.898 to 0.974 | not run |
| Repaired FP32 | 1.00000 | 1.00000 | not run |
| FP16 from the original file | 0.97337 | 0.894 to 0.981 | constant output, no speech |
| FP16 from the repaired file | 1.00000 | at least 0.99997 | 0.99993 |

Speech is 6.3 s encoded with the Base tokenizer. Random codes are 8, 25 and 100 frames, plus 325
frames, Trackdub's longest window, for the two repaired files. The TensorRT RTX run used the locally
patched provider, and its trace shows the whole graph on the GPU. These runs were outside Trackdub.

A scan of 179 graph files in `model-cache` for similar garbage in constants of 2 to 4,096 values
found only this one.

The repaired FP32 file was uploaded to Hugging Face as revision
`35ee83c8c801698777eb5fbfc4fd889a5c098b68`, and the bundled manifest now pins it. No other model
file changed.

**Existing installs are not updated automatically.** The quick status check compares only the hash of
`talker_prefill.onnx`, which did not change. An explicit download or repair checks every file and then
fetches the whole bundle again, about 13.8 GB.

#### SCRFD timing

| 640×640, no sanitizer | First, cold | First, warm | Median of later runs |
|---|---:|---:|---:|
| Original, default settings | 7,516 ms | 183 ms | 1.5 ms |
| FP16, default settings | 5,064 ms | 155 ms | 1.1–1.2 ms |
| FP16, synchronous allocator, graph capture off | 5,140 ms | 156 ms | 7.7–9.4 ms |
| Original on CPU | 9–76 ms | not separated | 7.4–10.4 ms |

ORT profiling was enabled for the GPU sessions but not the CPU sessions.
Production runs one frame per detection call, so first-inference cost matters more
than the later median. These results do not show a latency benefit from moving
SCRFD to the GPU.

The retest used one image, one RTX 5070 and a diagnostic build from `60d24d7d`,
not the current branch.

### 2D106 with the default allocator

Both graphs were run at 192×192 on a face crop from the SCRFD test frame, using
the production crop and normalization. Cold and warm runs gave the same outcomes.

| Default allocator | Original | FP16 |
|---|---|---|
| 50 inferences, no sanitizer | passed | passed |
| 3 inferences, memcheck | 0 errors | 0 errors |
| Largest landmark coordinate difference from CPU | 1.41 crop px | 0.69 crop px |
| Mean landmark coordinate difference from CPU | 0.56 crop px | 0.26 crop px |
| First GPU inference, cold / warm | 4,776 / 106 ms | 3,847 / 77 ms |
| Median of later GPU runs | 0.4–0.5 ms | 0.5 ms |

The CPU reference is the original graph. Its first inference took 5–8 ms.

**The clean FP16 result is not an artifact of the allocator.** An Nsight Systems
trace shows no asynchronous allocations on the default stream and no `k_repacker`
launches. The SCRFD defect therefore does not affect every FP16 graph, and each
one needs its own default-allocator check.

**The original graph is less accurate than FP16 on TensorRT RTX for this image.**
Its output was bit-identical in every GPU run. Disabling ONNX Runtime graph
optimizations on CPU moved the CPU result by at most 0.0002 crop px. The FP16 graph
on CPU was within 0.59 crop px of the original on CPU. The cause is not
established; reduced-precision execution of the original graph is one possibility.

FP16 2D106 has no known correctness blocker, but it is not qualified for routing:
only one face was tested. There is also no latency case. Production creates a new
session and runs one inference per call. Timings are approximate because other
tests were running on the machine.

### Qwen ASR 0.6B after schema registration

All three converted graphs (`encoder`, `decoder_init`, `decoder_step`) passed
full ONNX checking. Hardware smokes used ORT 1.30.1 on an RTX 5070 with driver
621.47.

| Phase | Elapsed | Exit | Memcheck | Executed provider events |
|---|---:|---:|---|---|
| Cold | 83.910 s | 2 | 0 errors | none |
| Warm attempt | 86.180 s | 2 | 0 errors | none |

TensorRT RTX warned that no explicit optimization profile was supplied and that
its assumed minimum and maximum profiles were not self-consistent. Session
creation selected CPU and the strict smoke rejected that fallback. The original
graphs produced the same warnings and the same fallback.

**The cause of the fallback is not established.** The profile messages are
warnings; neither log contains a TensorRT RTX error. ORT traces were missing or
unreadable for some graphs, so "none" means that no execution was recorded. These
are failed GPU smokes; no warm GPU execution was established.

### SepFormer and Wav2Vec2 alignment

Both fail while TensorRT RTX builds the engine, before inference. Without an
explicit profile, the assumed optimization length is too short for the first
convolution and gives a negative output dimension. The original graphs fail the
same way. Changing precision cannot fix this; explicit shape profiles are the
next thing to test.

The Wav2Vec2 smoke loaded `model_fp16.onnx`, which was already FP16 and is
byte-identical to the source file. It did not test a conversion.

### Qwen forced aligner

Conversion changed the failure; it did not make the model work.

| Graph | TensorRT RTX error |
|---|---|
| Original | `importMatMulNBits`: `input tensor A must be FP16` |
| Converted | `zero_points: invalid weights type of UInt8` |

FP16 conversion cleared the first blocker and exposed the UINT8 zero-point
incompatibility, which remains unresolved. Both versions fell back to CPU with no
recorded GPU execution.

### Other conversion failures

The Silero INT8 graph failed checking because its nested graph references
`com.microsoft` without an opset import. No failed output was published. The
regular Silero graph passed conversion and checking; its existing FP16 variant
was retained separately.

The converted regular Silero graph subsequently failed ORT loading at `If_0`
with `Tensor element type mismatch. 1 != 10`. Cold and warm attempts exited 2
in 19.050 s and 2.693 s respectively, with zero memcheck errors and no executed
nodes. This is a runtime-invalid candidate despite its standalone checker pass.
It must not be promoted.

The 47 failures group as follows:

| Failure | Graphs |
|---|---:|
| Converter raised `'NoneType' object has no attribute 'output'` | 13 |
| FP32/FP16 type mismatch in `Mul`, `Concat` or `QuantizeLinear` | 11 |
| `STFT` signal rank inference | 8 |
| Rank mismatch in merged OPUS decoders | 6 |
| Duplicate output names in existing FP16/Q4F16 exports | 5 |
| FP16 `Resize` scale parsing in LatentSync UNet and VAE decoder | 2 |
| Missing `com.microsoft` opset import in Silero INT8 | 1 |
| `QuantizeLinear` on a boolean tensor | 1 |

The 13 `NoneType` failures are Python exceptions during conversion. They cover
the GenAI Whisper exports, two Chatterbox language models and Qwen2.5 1.5B, and
do not show that those models are incompatible with FP16. Failed outputs were not
published. These issues are separate from the resolved normalization-schema
blocker.

## Evidence

Scripts and inventory:
`evidence/windows-fp16-conversion-2026-12-23/`.

Raw conversion logs:
`D:\Temp\td-fp16-conversion-60d24d7d`.

Raw smoke results and profiles:
`D:\Temp\td-fp16-smokes-schema-60d24d7d`.

Default-allocator SCRFD and converted forced-aligner results:
`D:\Temp\td-fp16-smokes-60d24d7d`.

Sanitized runs of the original graphs:
`D:\Temp\td-sanitizer-others-60d24d7d`.

SCRFD 640×640 and 2D106 192×192 retests, sanitizer controls, harness and Nsight
Systems traces:
`D:\Temp\td-scrfd640`.

Provider builds, Trackdub smoke logs and test scripts for the provider fix:
`D:\Temp\trt-ep-build`.

The last four folders are not copied into this repository. The
[provider-fix smoke results](evidence/windows-fp16-conversion-2026-12-23/provider-fix-smokes.json)
and [real-speech results](evidence/windows-fp16-conversion-2026-12-23/provider-fix-speech.json),
which list the 38 graphs, are. So are the
[rebuild results](evidence/windows-fp16-conversion-2026-12-23/fp16-rebuild.json). `smoke-summary.json` covers only the synchronous-allocator runs, so it does not
show the default-allocator SCRFD failures or 2D106 passes.

[Conversion results](evidence/windows-fp16-conversion-2026-12-23/summary.json)
and [smoke results](evidence/windows-fp16-conversion-2026-12-23/smoke-summary.json)
are final; both have `complete: true`. They describe the graphs made before the layer norm fix
to `convert.py`.
