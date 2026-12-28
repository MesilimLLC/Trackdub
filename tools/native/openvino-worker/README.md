# Native OpenVINO GenAI worker (developer spike)

This optional C++ executable is the native-runtime side of the proposed
`Trackdub.Inference.OpenVino` module. It does **not** register a backend in
Trackdub, change the ONNX OpenVINO EP or install a native pack. The ten
license- and hash-verified candidates have experimental, explicit-selection
entries in the bundled model manifest; they are not automatically ranked or
evidence that a Trackdub OpenVINO stage is ready. The managed architecture work
uses the shared backend contributor contract from PR #906.

## Build and test

Use matching official OpenVINO GenAI Runtime and Tokenizers from the
[2026.5.1 SDK](https://docs.openvino.ai/2026/get-started/install-openvino/install-openvino-genai.html).
The Windows x64 archive
`openvino_genai_windows_2026.5.1.0_x86_64.zip` downloaded from the documented
vendor URL had SHA-256
`2b256746069443dacf4e90437ee824a6f0ae2a0ff691fefdda20f4df23aa3b64`.
This is an observed download digest; no upstream checksum was independently
checked for the archive.
The archive includes the runtime, tokenizer and GenAI libraries. Keep their
dependencies together and use its setup script or a process-specific library
path. Do not modify global PATH; the user-facing backend must not require
Python or the SDK.

```powershell
cmake -S tools/native/openvino-worker -B <build> -A x64 `
  -DOpenVINOGenAI_DIR=<sdk>/runtime/cmake -DOpenVINO_DIR=<sdk>/runtime/cmake
cmake --build <build> --config Release
# From a shell with the runtime's release DLL and TBB directories on PATH:
<build>/Release/trackdub-openvino-worker.exe probe
ffmpeg -nostdin -i tests/Fixtures/cloud-poc/source.wav -ac 1 -ar 16000 -c:a pcm_s16le source-16k.wav
python tools/native/openvino-worker/smoke-test.py --worker <exe> --model-dir <pinned-whisper-dir> --fixture source-16k.wav
# Optional: --expected-text "..." overrides the reference sentence from
# whisper-cpu-smoke-evidence.json; comparison ignores case and punctuation.
# Optional: --timeout 900 allows longer model/host startup per worker call.
```

The SDK-free inventory, acquisition and smoke-check regression tests run with
`python tools/native/openvino-worker/test_tools.py` and in the dedicated GitHub
Actions workflow. That workflow also compiles and runs SDK-free C++ tests on
Linux and Windows for RIFF chunk framing, device allowlisting, timestamp
normalization and UTF-8 JSON escaping. Runtime device-property failures and the
English-only model branch still need OpenVINO SDK integration coverage. The
developer smoke needs the SDK and local model assets; it checks the normal CPU
path, invalid device, missing WAV and exact transcript. The full OpenVINO SDK
build of `main.cpp` is not part of automated CI. The full SDK build and
model-backed smoke have not been tested on Linux.

Linux: use the matching official Linux SDK archive, set its setup environment,
configure the same CMake project without -A, build Release, and run the same
smoke script. The full OpenVINO SDK build and model-backed smoke have not yet
been tested on Linux. Python is solely a developer test
dependency and is never used by the worker.

## Worker protocol (initial developer CLI)

`probe` writes a single JSON object containing `runtimeVersion` and `devices`
(each has `id`, `name`, and `nameResolved`). If a device-name query fails, the
worker keeps reporting the other devices and reports an empty name with
`nameResolved:false`. IDs such as GPU.0 are runtime identifiers, not vendor
guarantees. The managed client should validate the device identity against its
policy.

`transcribe MODEL_DIR WAV DEVICE LANGUAGE` accepts only a directly enumerated
CPU, GPU, GPU.n, NPU or NPU.n; no AUTO, MULTI, HETERO or implicit substitution.
WAV must be mono PCM16, 16 kHz, nonempty, with valid RIFF chunk bounds (at
most one hour). Language is an ISO-style lower-case code or auto.
The success JSON contains runtimeVersion, requestedDevice, deviceName,
deviceNameResolved,
executionVerificationLevel, language, initMs, inferenceMs, text, and segments
(startSeconds, endSeconds, text), plus `timestampsAdjusted` when a timestamp was
clamped or a non-finite segment was dropped. An unresolved device name is an
empty string with `deviceNameResolved:false`, not the requested device ID.
If inference completes with no chunks, or all chunk timestamps are unusable,
the worker returns success with empty `segments`; all-invalid chunk timestamps
set `timestampsAdjusted:true` while preserving the transcript text.
Failure exits nonzero and emits diagnostics
to stderr; no success JSON. The client must own cancellation/timeout,
recheck all pinned files immediately before execution, and map stage regions
and timing accurately. A generated end timestamp of -1 is bounded to the
input end; this is not a word-level timing proof. The prototype's direct
device selection is only selected-device evidence, not per-op runtime
attestation or proof all computations stayed on the accelerator.

## Candidate models

`model-candidates.json` pins ten upstream OpenVINO export repos and all required
file names. `RoundTripVerified` requires every LFS or large artifact to have a
matching upstream SHA-256 as well as a private content-addressed Azure
round-trip. `RoundTripOnly` records transfer and mirror readback without a
persisted upstream hash. The checked-in inventory's LFS and large artifact
hashes match the upstream metadata at their exact pinned revisions and retain
their private mirror readback evidence. Hashes are not credentials. The
candidate inventory remains separate from the bundled model manifest: it
records transfer state and upstream LFS hash provenance, while the bundled
manifest pins all 246 required file hashes and exact-revision URLs and records
the reviewed commercial licenses. Manifest entries are marked experimental and
explicit-selection-only. Each stage still needs its production adapter plus
artifact and runtime readiness before promotion. Do not infer automatic
selection or hardware minimums from file size.

Native Whisper Base INT8, official SDK 2026.5.1, local Ryzen 5700X3D CPU:
the normalized six-second CC0 fixture produced the exact reference transcript
(WER/CER 0 on this single clip; timings are in the table below).
The smoke script also rejected AUTO and a missing WAV. Original fixture SHA-256
16352ac5560f521531351ab44febc794b9f937e73b10725b0306cf5c6addf5a7; resampled
16 kHz WAV SHA-256 95811cfb917dde41398bc0e89116b711f68a2b5b54bd72ee0ba74501cc2e3ed6.
No Intel GPU/NPU was available. This is a developer smoke, not a qualified
Trackdub stage benchmark.

## Whisper CPU smoke results (six pinned candidates)

Same normalized 16 kHz fixture and process-per-call C++ worker. Each model
returned the exact reference (WER/CER 0); there are no warm repetitions, memory
measurements or Intel accelerator traces. Disk transfers were concurrent, so
these numbers are screening evidence, not comparative qualification.

| Candidate | Init ms | Inference ms | WER |
| --- | ---: | ---: | ---: |
| Base INT8 | 2349 | 8105 | 0 |
| Small FP16 | 6909 | 53572 | 0 |
| Small INT8 | 5672 | 30739 | 0 |
| Medium FP16 | 10520 | 73452 | 0 |
| Medium INT8 | 15163 | 54875 | 0 |
| Large-v3 Turbo INT4 | 6699 | 30047 | 0 |

Raw path-free evidence: [whisper-cpu-smoke-evidence.json](whisper-cpu-smoke-evidence.json).
Keep automatic recommendations disabled until matched production adapters and
controlled benchmarks exist.

Candidate license metadata was cross-checked against the original model cards.
Each entry records the observed original-card revision separately from the
pinned OpenVINO export, so it is not mistaken for the checkpoint used in the
conversion. Maintain the applicable MIT/Apache-2.0 license and attribution
notices before redistribution. No bundled weights or license credentials are
committed.

The inventory refresh helper consumes a verified transfer status JSON and
matches exact repository, revision, relative path, byte length and SHA-256.
It always requires and cross-checks `expectedSha` for LFS and large artifacts,
and records the upstream hash provenance per file. Partial entries remain
Pending, and an already RoundTripVerified model is never downgraded by a partial
transfer. `api-smoke.py` is a **developer-only** native
Python-binding feasibility script for the remaining pipeline types, not a
shipping dependency. Use the pinned OpenVINO GenAI 2026.5.1 SDK, numpy and local
verified models.

For portable developer acquisition, run (with huggingface-hub available in
the development environment):

```text
python tools/native/openvino-worker/acquire-candidate.py --model OpenVINO/whisper-base-int8-ov --destination <model-dir>
python tools/native/openvino-worker/acquire-candidate.py --model OpenVINO/whisper-base-int8-ov --destination <model-dir> --verify-only
```

The helper refuses incomplete candidate sets, checks file lengths and every
SHA-256, and downloads only using the exact public upstream revision. Downloads
are staged and verified before an atomic install; invalid files are removed on
verification failure. It does not use private Azure credentials or change the
shipping catalog.

## Completed inventory and other API feasibility

All ten candidates are now pinned with complete file identities: 246 logical
files, 187 distinct SHA-256 objects, 9,446,608,084 bytes (8.798 GiB), verified
by private Azure readback. No public mirror publishing was performed. The
candidate status remains separate from production readiness.

Other stages were exercised through the developer-only OpenVINO GenAI
2026.5.1 Python bindings, not the managed Trackdub adapter or C++ worker:

| Candidate | Init ms | Inference ms | Result |
| --- | ---: | ---: | --- |
| Qwen3-ASR 0.6B INT8 | 14700 | 32619 | Exact reference, WER/CER 0; no timestamps |
| Qwen3-ASR 1.7B INT8 | 16784 | 95784 | Exact reference, WER/CER 0; no timestamps |
| Qwen3 4B INT4 | 13651 | 200538 | Initial failure: reasoning output truncated |
| Qwen3 4B INT4 retry | 38135 | 135747 | Correct Spanish translation, not exact reference spelling |
| Kokoro 82M INT8 | 13807 | 8200 | Finite nonempty audio, 46,800 samples at 24 kHz (1.95 s) |

The Qwen translation retry explicitly rendered the pinned non-thinking
template and disabled the second automatic chat-template application. The
output is semantically correct for this one sentence; it is not an automatic
quality recommendation. Qwen ASR needs a timestamp/forced-alignment strategy.
Kokoro needs its phonemizer/voice contract and waveform validation; nonempty
audio alone does not establish perceptual quality. No Intel GPU/NPU execution
or managed stage readiness is claimed. See
[api-cpu-smoke-evidence.json](api-cpu-smoke-evidence.json).

The companion [architecture PR #914](https://github.com/MesilimLLC/Trackdub/pull/914)
implements the optional managed CPU Whisper Base route. Before promoting other
candidates or removing the local Base INT8 set, run the actual packaged
managed route with the real C++ executable and the same pinned model hashes;
the separate architecture PR's protocol-stub result is not that test.
