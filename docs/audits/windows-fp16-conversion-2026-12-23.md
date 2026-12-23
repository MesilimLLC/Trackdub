# Windows FP16 conversion and TensorRT RTX validation

## Scope

Offline conversion of the 134 cached ONNX graphs under `D:\Trackdub\model-cache`.
Variants are written under `D:\Trackdub\model-cache-fp16`. Original graphs and
external weights are preserved. Production routing, provider pins, guards and
memory admission are unchanged.

The target is **TensorRT RTX**, using EP ABI **0.5.1**, CUDA **13**, and the pinned
TensorRT RTX runtime **1.8.1**. These are read from
`runtime/trt-rtx-ep.manifest.json`; this work does not upgrade them.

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
fully FP16 export. Its earlier TensorRT RTX rejection of UINT8 zero points
therefore remains unresolved.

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

### Qwen ASR 0.6B after schema registration

All three converted graphs (`encoder`, `decoder_init`, `decoder_step`) passed
full ONNX checking. Hardware smokes used ORT 1.30.1 on an RTX 5070 with driver
621.47.

| Phase | Elapsed | Exit | Memcheck | Executed provider events |
|---|---:|---:|---|---|
| Cold | 83.910 s | 2 | 0 errors | none |
| Warm attempt | 86.180 s | 2 | 0 errors | none |

TensorRT RTX reported inconsistent dynamic profiles, including maximum tensor
volume and minimum reshape failures. Session creation selected CPU and the
strict smoke rejected that fallback. These are failed GPU smokes; no successful
cold artifact or warm GPU execution was established.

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

Other failures found so far include FP16 `Resize` scale parsing in LatentSync
UNet/VAE graphs and inconsistent quantized multiplication scale types in
LatentSync/MADLAD INT8 graphs. Their failed outputs were not published. These
conversion issues are separate from the resolved normalization-schema blocker.

## Evidence

Scripts and inventory:
`evidence/windows-fp16-conversion-2026-12-23/`.

Raw conversion logs:
`D:\Temp\td-fp16-conversion-60d24d7d`.

Raw smoke results and profiles:
`D:\Temp\td-fp16-smokes-schema-60d24d7d`.

Conversion and remaining hardware smokes are running in background processes.
`summary.json` and `smoke-summary.json` in the evidence directory are refreshed
every 30 seconds while the collector runs. Each has a `complete` flag. Failed
conversions are recorded explicitly; stale error files from earlier batches are
excluded. The converter fingerprints its own source and the schema helper
before reusing outputs.

Final counts and results must be read from those summaries, not inferred from
registration or test discovery.
