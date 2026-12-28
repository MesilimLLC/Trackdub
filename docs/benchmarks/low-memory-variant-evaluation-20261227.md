# Internal streaming Sortformer quantization evaluation (2026-12-27)

This is evaluation evidence, not a new downloadable catalog entry. It preserves the exact
streaming ABI of the existing Trackdub Sortformer adapter rather than substituting an
unrelated non-streaming export. Both derived artifacts, license, notice, quantization
recipe and provenance were mirrored to the private content-addressed model store and
verified by reading them back and computing SHA-256. Production use requires a secure
distribution path to the derived files and speaker-annotated quality validation.

## Provenance and graph checks

- Source: [cgus/diar_streaming_sortformer_4spk-v2.1-onnx, immutable revision 6418561696a11506e38eb0babd64d7d1081554d5](https://huggingface.co/cgus/diar_streaming_sortformer_4spk-v2.1-onnx/tree/6418561696a11506e38eb0babd64d7d1081554d5)
- Source SHA-256: `82b9c735e1cfc6b36b4ff8a994d9a0573e922d0e80a58a8553b2c58f7aff0c00`.
- License: NVIDIA Open Model License; original license and derivative notice stored with the converted artifacts.
- Quantizer: ONNX 1.21.0, ONNX Runtime 1.30.0. INT8 uses
  `quantize_dynamic` with `op_types_to_quantize=["MatMul"]`,
  `per_channel=True`, `weight_type=QuantType.QInt8`,
  `extra_options={"MatMulConstBOnly": True}`.
  INT4 uses `MatMulNBitsQuantizer` with 4 bits, signed symmetric,
  block size 128, accuracy level 4 and only MatMul operators.
  Both preserve the full serialized input and output type contracts and pass ONNX checker.
- INT8: 265 MatMulInteger nodes; SHA-256
  `718f5457068f8e97c28a347363100202ec0a94c10c75e56abe109cadf4107e53`.
- INT4: 265 MatMulNBits nodes; SHA-256
  `c7c314edb1a1605d0a0d06b41f442f26919ffced71e7cb448135667b3e3b4bfe`.

## Same-host quick benchmark

Windows Ryzen 7 5700X3D, ORT 1.32.0, isolated engine cache, 1 cold and 3 warm
runs per model, exact 24.487875-second Spanish excerpt (SHA-256
`75b228817faed90a7fad943cf6805c99446ee591d6ebed2bf833c33eb1573080`).
The real Trackdub diarization adapter was called with each exact private eval
model ID and CPU provider. All completed without provider fallback.

| Precision | Graph bytes | Cold ms | Warm median ms | Peak RSS MiB | Warm RTF |
| --- | ---: | ---: | ---: | ---: | ---: |
| FP32 | 492,242,946 | 8,934.9 | 1,226.0 | 1,247.2 | 0.050 |
| INT8 | 182,478,884 | 5,885.5 | 1,026.0 | 960.1 | 0.042 |
| INT4 | 133,244,744 | 5,294.3 | 1,473.3 | 911.0 | 0.060 |

INT8 is the stronger current CPU candidate: about 1.19x warm speedup, 63% smaller
graph, and 23% lower peak process RSS versus FP32. INT4 reduces graph size by
73% and RSS by 27%, but warm median is roughly 20% slower than FP32. The three
samples are exploratory, so p95 is null. No speaker-labelled reference was
available, and the stage benchmark does not capture a speaker assignment or
DER from the result. Quality is unverified. Do not promote either model
automatically or make a production compatibility claim from this report.

## Outstanding work

- Ship a secure authenticated distribution route for the derived files rather
  than pointing their download locations at the original FP32 graph.
- Collect speaker reference intervals and report DER/JER, speaker count and
  overlap performance before selecting variants.
- Qwen3 TTS and Whisper GenAI require exact graph lineage. Public INT8 TTS
  sources with different component signatures and non-streaming Sortformer
  exports are not drop-in replacements; do not register them as equivalent.

## Internal Whisper Medium GenAI INT4 evaluation

The exact pinned Trackdub FP32 ONNX GenAI export was independently copied,
SHA-256 verified, and quantized to INT4 constant-MatMul weights (signed,
block size 128, accuracy level 4, same ONNX/ORT quantizer versions). Both
encoder (120 MatMulNBits) and decoder (193 MatMulNBits) preserve their
complete serialized input/output contracts and pass ONNX checker.
The original GenAI/audio configuration and tokenizers are unchanged.

Source: [pinned Whisper Medium GenAI export](https://huggingface.co/tonythethompson/whisper-medium-genai/tree/658e5ba3cfe32f464f6a0d7fda3f86739e3c33a7).
Derived graph hashes:

| File | SHA-256 |
| --- | --- |
| encoder.onnx | cc8158eff382c8ef2dcc17f4c9abd386dcbf72e646877732e32e1082f4d0b9ea |
| encoder.onnx.data | 7a89e84e8486108bc32e87e5770738c2bb08f59877913b90a3a4d0c5f5a983db |
| decoder.onnx | ca5b04ae462e11858b8263a8d7095577e50996be2bae51d102890d2023d1e068 |
| decoder.onnx.data | bd7ebf415b8fc9504149c8b1fe058663fc5c06713838866e33b8fe8561b54922 |

Same-host quick ASR test on the 6.337-second CC0 English fixture
(SHA-256 `16352ac5560f521531351ab44febc794b9f937e73b10725b0306cf5c6addf5a7`),
one cold and three warm iterations, Ryzen 5700X3D / ORT 1.32.
Both real GenAI routes pass CPU-to-CPU with WER/CER zero and no fallback.

| Precision | Graph + weights bytes | Cold ms | Warm median ms | Peak RSS MiB | WER/CER |
| --- | ---: | ---: | ---: | ---: | --- |
| FP32 | 3,268,584,436 | 43,809.0 | 7,017.9 | 3,697.0 | 0/0 |
| INT4 | 901,951,279 | 20,534.3 | 8,188.6 | 1,662.7 | 0/0 |

INT4 reduces the graph+weights footprint about 72% and peak process RSS about
55%, but warm latency is roughly 17% higher. This is a useful memory-sensitive
candidate rather than a general speed upgrade. One short English clip is not
a multilingual quality qualification. The quantized graphs remain private
eval artifacts until authenticated distribution and broader testing.


## Internal Qwen3-TTS 0.6B CustomVoice quantization (unqualified)

The exact 33-file pinned [CustomVoice source export](https://huggingface.co/tonythethompson/Qwen3-TTS-12Hz-0.6B-CustomVoice-ONNX/tree/747ac4c3f6c6a317e83f6303148f28585a8bcadf) was copied and SHA-256 verified. Only the talker prefill and decode constant MatMul weights were quantized, preserving the original code predictor, vocoder, embeddings and tokenizer files. Each quantized talker graph passes ONNX checker and preserves the complete serialized input/output contract. INT8 contains 197 MatMulInteger nodes per talker; INT4 contains 197 MatMulNBits nodes per talker (signed, block size 128, accuracy level 4). ONNX 1.21.0 and ORT quantizer 1.30.0.

| Precision | Talker graphs and data, bytes | Whole logical bundle, bytes | CPU smoke outcome |
| --- | ---: | ---: | --- |
| FP32 | 3,558,241,370 | 5,883,187,802 | Failed: watchdog timeout |
| INT8 | 899,918,522 | 3,224,864,954 | Failed: watchdog timeout |
| INT4 | 480,459,378 | 2,805,405,810 | Failed: watchdog timeout |

Each private run used identical inline English text ("The train leaves at noon.") and preset voice `ryan`, explicit CPU, isolated cache and a 600-second limit with 15-second grace. All three timed out and the native execution watchdog killed the process. Actual provider is unverified and runtime, memory, synthesis quality, and duration metrics are null. The baseline also failed, so this is not evidence that the quantization itself is incompatible. The graph sizes are logical file sums; identical external weights may be deduplicated in a content-addressed store.

The derived TTS bundles stay local (not in the production manifest or Azure) pending an actual successful synthesis on a supported provider, reproducible latency and memory measurements, and output intelligibility/voice-quality checks. The exact converted artifacts and failed raw reports are retained for that follow-up.


## Internal OPUS English-to-Italian and English-to-Portuguese derivations

The pinned existing FP32 OPUS exports had no upstream INT8 or Q4 artifacts to reuse.
The exact pinned source files were hash-verified and independently copied; both
encoder and merged decoder graphs were converted with the same ORT 1.30.0
quantizer (ONNX 1.21.0), including recursive inspection of decoder branches.
Each preserves its original full input/output contract and passes ONNX checker.
INT4 uses signed constant-MatMul weights, 128-element blocks and accuracy 4
(36 encoder and 108 decoder MatMulNBits). INT8 uses dynamic per-channel QInt8,
constant B only, subgraphs enabled (36 encoder and 108 decoder MatMulInteger).
Tokenizers and configuration are unchanged.

- Italian: [immutable ONNX source](https://huggingface.co/onnx-community/opus-mt-en-it/tree/efcd4d12e64c03d18780e9dbd185965ab38933bc).
- Portuguese: [immutable multilingual ONNX source](https://huggingface.co/onnx-community/opus-mt-en-ROMANCE/tree/90724f05814ec3708f3838f64b055cec4815690d).

All six real CPU-to-CPU smoke runs report Pass for execution, not quality.
The input was identical ("The train leaves at noon.") with a fixed reference
for each language; no warm samples or p95 were collected.

| Language | Precision | Encoder + decoder bytes | Cold ms | Peak RSS MiB | chrF |
| --- | --- | ---: | ---: | ---: | ---: |
| Italian | FP32 | 507,494,252 | 7,591.7 | 1,410.2 | 100.00 |
| Italian | INT8 | 375,880,204 | 24,416.2 | 1,394.9 | 0.00 |
| Italian | INT4 | 354,754,247 | 5,227.3 | 1,167.4 | 100.00 |
| Portuguese | FP32 | 445,854,852 | 6,169.4 | 1,220.8 | 53.91 |
| Portuguese | INT8 | 314,240,804 | 5,239.6 | 1,017.6 | null |
| Portuguese | INT4 | 293,114,847 | 5,374.3 | 984.4 | 53.91 |

INT4 matches the FP32 reference score on both single-sentence probes and
reduces graph bytes by 30% and 34%, respectively. INT8 is not qualified:
Italian score fell to zero and Portuguese quality was not measured. This is
not evidence of corpus-level parity or warm throughput. INT8 is retained
locally as negative evidence. The two INT4 variants are internal evaluation
candidates only, pending a secure distribution route, license reconciliation,
and broader multilingual quality evidence.

License metadata discrepancy: the existing Trackdub catalog identifies
CC-BY-4.0 for these exports; the exact onnx-community revisions have no license
field or model cards, while the corresponding original Helsinki-NLP cards
explicitly list Apache-2.0. Preserve both license texts and the original
attribution and do not assert a confirmed license for public redistribution
of the derived ONNX binaries until reconciled.

Both INT4 bundles, provenance, source metadata, attribution notices and license texts were mirrored privately, and all 30 logical files (27 unique SHA-256 objects) were verified by reading them back. No public distribution or automatic recommendation was enabled.
