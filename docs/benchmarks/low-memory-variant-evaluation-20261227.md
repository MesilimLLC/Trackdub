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
| FP32 | 3,268,584,284 | 43,809.0 | 7,017.9 | 3,697.0 | 0/0 |
| INT4 | 901,951,279 | 20,534.3 | 8,188.6 | 1,662.7 | 0/0 |

INT4 reduces the graph+weights footprint about 72% and peak process RSS about
55%, but warm latency is roughly 17% higher. This is a useful memory-sensitive
candidate rather than a general speed upgrade. One short English clip is not
a multilingual quality qualification. The quantized graphs remain private
eval artifacts until authenticated distribution and broader testing.
