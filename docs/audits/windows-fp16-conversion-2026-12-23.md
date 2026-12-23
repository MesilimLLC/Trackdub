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

- 2D106 is the only converted graph shown executing on TensorRT RTX at its
  production input size.
- SCRFD executed only on a 1×1-pixel input.
- No FP16 output was compared with its original. No speed or VRAM benefit was
  measured.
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

An earlier converted SCRFD smoke used the default allocator, which is the
production configuration. **It failed both cold and warm, with 167 memcheck
errors each time.** The smoke itself also failed with
`NvTensorRTRTX EP execution context enqueue failed`.

Memcheck printed 100 of the 167 errors in each log. Twenty were 2-byte invalid
writes in the `k_repacker` kernel, described as an access that "is potentially
made before memory is allocated". Of the other 80, 41 were CUDA API calls
returning unknown error 999 and 39 were CUDA sticky-error reports. The total is
therefore not a count of 167 separate invalid accesses.

The same case passed with 0 errors when the synchronous allocator was enabled.
This remains an unresolved hazard:

- Production does not set the synchronous allocator option.
- The original SCRFD graph was never run under memcheck, so these results do not
  show whether FP16 conversion is involved.
- The converted graph was not run with the default allocator outside memcheck.
- The wording "potentially" does not establish a confirmed memory-ordering bug.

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

The last two folders are not copied into this repository. The committed
`smoke-summary.json` covers only the synchronous-allocator runs, so it does not
show the 167-error SCRFD failures.

[Conversion results](evidence/windows-fp16-conversion-2026-12-23/summary.json)
and [smoke results](evidence/windows-fp16-conversion-2026-12-23/smoke-summary.json)
are final; both have `complete: true`.
