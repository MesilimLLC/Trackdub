# Windows production-path smoke qualification — 2026-12-23

Follow-up to [the remaining-smoke handoff](../handoff/trt-rtx-cuda-smoke-handoff.md).
The diagnostic harness combines current `origin/main` (including merged PR #827)
with PR #826 and the audit-only profiling patch in
`D:\Dev\td-qualified-smoke-20261223`. The Release CLI built with 0 warnings and
0 errors. Production routing, provider pins and admission budgets were not
changed.

## Method

- Fixture: 30 seconds of 16 kHz mono PCM16 speech, made by repeating the
  repository's 6.337-second `tests/Fixtures/cloud-poc/en-speech.mp4` audio six
  times and truncating. It exercises longer input and multi-token decode but is
  repetitive, not a broad speech corpus.
- Production `run-stage` or `run pipeline` paths were used, not the synthetic
  provider probe.
- TensorRT RTX runs used the default allocator, with no
  `TRACKDUB_AUDIT_SYNC_ALLOCATOR` override.
- Cold runs used a fresh isolated model tree without EP-context files and an
  empty per-case runtime cache. Warm runs reused that tree and cache in a new
  process/project.
- Provider counts come from ORT `Node` events. TensorRT counts fused regions,
  not original ONNX nodes. CPU counts individual nodes.
- Elapsed values are single observations including startup, engine build or
  load, inference and teardown. Other sessions used the GPU during part of this
  work, so timings are not controlled benchmarks.

## Results

| Route | CPU baseline | RTX cold | RTX warm | Output comparison |
|---|---:|---:|---:|---|
| Parakeet TDT ASR | 47.8 s | 88.4 s | 92.6 s | RTX cold/warm/memcheck identical; CPU 97 normalized words, RTX 99 |
| Spleeter separation | 14.6 s | 48.3 s | 23.6 s | RTX cold/warm bit-identical; CPU/RTX max 12 LSB, RMS 0.115 LSB |
| MADLAD `trt-fp16` translation | 153.3 s | 162.7 s | 100.4 s | RTX cold/warm identical; 9 of 11 French segments exactly match CPU quantized |
| Whisper-small ONNX ASR | 76.6 s | 97.9 s | 72.7 s | RTX cold/warm identical; all 86 normalized words match CPU |
| Sortformer diarization | 38.4 s | 88.1 s | 50.4 s | RTX cold/warm identical, but 7 turns versus 15 on CPU |

### Parakeet

The production ASR stage completed 10 RTX speech regions. The encoder and
decoder-joint graphs executed on TensorRT RTX with 10 and 237 fused events
respectively. `nemo128.onnx` stayed CPU, the DeepFilterNet decoders stayed CPU,
and Silero VAD ran on DirectML with CPU events. The same placement appeared in
cold, warm and memcheck runs. Warm loaded the encoder EP context; the decoder
loaded from its source graph.

RTX cold, warm and memcheck transcripts are identical. CPU produced 11 regions
and 97 normalized words; RTX produced 10 regions and 99 words. The difference is
small segmentation/word-boundary drift, not a demonstrated task-quality result.

Default-allocator memcheck exited 0 in 196.8 seconds with
`ERROR SUMMARY: 0 errors` while the RTX graphs executed.

### Spleeter

Both `vocals.onnx` and `accompaniment.onnx` executed on TensorRT RTX in cold,
warm and memcheck runs, each recording 3 fused events. The stage produced
vocals, music and ambience stems. No EP-context artifact was published for these
graphs; warm still reduced elapsed time, but this run did not establish which
cache layer caused the reduction.

RTX cold and warm stems are bit-identical. Against CPU, the 16-bit PCM maximum
absolute difference was 11 LSB for music/ambience and 12 LSB for vocals; RMS
difference was about 0.11 LSB. The stem correlation was effectively 1.0.

Default reporting returned one CUDA API warning, `Selective device code
recompilation in progress`, with no memory-access fault. A second
default-allocator run with `--report-api-errors no` exited 0 with
`ERROR SUMMARY: 0 errors`, and both RTX graphs executed.

### MADLAD

The CPU baseline used the `quantized` variant. The RTX run explicitly selected
`translation:trt-fp16`; both encoder and decoder executed on TensorRT RTX
(15 and 142 fused events). Warm loaded both generated EP-context graphs.

Cold and warm French translations are identical. Nine of 11 segments exactly
match the CPU quantized baseline. Segments 2 and 9 differ in wording:

- 2: CPU `On se retrouvera près de la gare.`; RTX `Nous nous retrouverons près de la gare.`
- 9: CPU ends `Nous vous le ferons parvenir`; RTX ends `Nous vous le rendrons`.

Both outputs are nonempty and plausible, but this single fixture does not
establish translation quality or numerical equivalence to the quantized CPU
variant.

Default-allocator memcheck exited 0 with `ERROR SUMMARY: 0 errors` after
1922.4 seconds (32 minutes) with another sanitizer job sharing the GPU. Both
encoder and decoder loaded their EP-context graphs and recorded the same 15 and
142 TensorRT RTX events as the warm run. Its French output is identical to cold
and warm.

### Whisper-small ONNX

The production ASR stage ran 10 RTX regions. Encoder and decoder executed on
TensorRT RTX with 12 and 98 fused events. Warm loaded both EP-context graphs.
DeepFilterNet enc stayed RTX; its decoders, `nemo128`, and Silero VAD stayed on
their CPU/DirectML routes.

Cold and warm transcripts are identical. CPU produced 11 segments and RTX 10,
but after whitespace/punctuation tokenization both produce the same 86-word
sequence exactly. This qualifies the small ONNX model on this fixture, not the
other four Whisper ONNX sizes.

### Sortformer

The diarization stage completed cold, warm and an interrupted sanitizer attempt.
The Sortformer graph executed on TensorRT RTX with 2 fused events per run;
warm loaded its EP context. Silero VAD ran on DirectML, and DeepFilterNet
decoders stayed CPU.

RTX cold and warm saved the same 7 long speaker turns. CPU saved 15 shorter
turns. For example, RTX merged CPU turns `2.08–3.91`, `4.07–5.99`, and
`6.31–8.07` into one `2.08–8.23` turn. The RTX and CPU runs also chose different
VAD variants (FP16 DirectML versus INT8 CPU), so this fixture does not isolate
whether the divergence is VAD selection or Sortformer numerics. The RTX result
is not qualified for production until that is resolved.

Two Compute Sanitizer attempts did not produce a final verdict. The first was
interrupted while another sanitizer job ran. In the second, the stage completed
and wrote traces, but the sanitizer parent hung after the target exited; it was
stopped. The log contains the CUDA API warning but no final error summary. Do
not count it as a memcheck pass.

## Evidence and limits

[Machine-readable summary](evidence/windows-production-smoke-2026-12-23/summary.json)
and [collector](evidence/windows-production-smoke-2026-12-23/collect-production-evidence.py)
preserve selected provider assignments, output comparisons and copied small
logs. Raw projects, traces and artifacts remain under `D:\Temp\td-qualified-*`.

This work qualifies only the listed model/variant, provider route and fixture.
It does not qualify other Whisper ONNX sizes, other speakers/languages,
long-form state carry, SAM-Audio, CUDA worker families, Linux, or complete
end-to-end dubbing quality. Whisper-small memcheck remains pending in the
machine summary.
