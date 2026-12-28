# Native OpenVINO GenAI worker (developer spike)

This optional C++ executable is the native-runtime side of the proposed
`Trackdub.Inference.OpenVino` module. It does **not** register a backend in
Trackdub, change the ONNX OpenVINO EP or install a native pack. The ten
license- and hash-verified candidates have experimental, explicit-selection
entries in the bundled model manifest; they are not automatically ranked or
evidence that a Trackdub OpenVINO stage is ready. The derived aligner has a
separate local-only entry described below. The managed architecture work uses
the shared backend contributor contract from PR #906.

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
normalization, UTF-8 JSON escaping and model pin/SHA-256 verification. Runtime
device-property failures and the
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
records transfer state and upstream LFS hash provenance, while the ten
candidate entries pin all 246 required file hashes and exact-revision URLs and
record the reviewed commercial licenses. The derived aligner is a separate
local-only entry described below. Manifest entries are marked experimental and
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
quality recommendation. Qwen ASR word timestamps are provided by the
experimental `transcribe-qwen` native command described below.
Kokoro needs its phonemizer/voice contract and waveform validation; nonempty
audio alone does not establish perceptual quality. No Intel GPU/NPU execution
or managed stage readiness is claimed. See
[api-cpu-smoke-evidence.json](api-cpu-smoke-evidence.json).

The companion [architecture PR #914](https://github.com/MesilimLLC/Trackdub/pull/914)
implements the optional managed CPU Whisper Base route. Before promoting other
candidates or removing the local Base INT8 set, run the actual packaged
managed route with the real C++ executable and the same pinned model hashes;
the separate architecture PR's protocol-stub result is not that test.

## Qwen native word timestamps (experimental separate command)

`transcribe-qwen ASR_DIR ALIGNER_DIR WAV DEVICE LANGUAGE ASR_PINS ALIGNER_PINS`
runs the direct native ASR pipeline followed by the official Qwen forced
aligner. Each model directory must exactly match its supplied trusted pin file
immediately before its pipeline is constructed. Each pin file contains tab-separated
`sha256`, byte count and relative-path entries; the worker rejects unsafe or
duplicate paths, missing or unlisted files, size mismatches and hash
mismatches. The checked-in pins for the two Qwen ASR candidates and the derived
aligner are `qwen3-asr-0.6b-int8-pins.txt`, `qwen3-asr-1.7b-int8-pins.txt` and
`qwen3-forced-aligner-fp16-pins.txt`. Keep pin files outside the model
directories being verified.
The language is an explicit supported ISO code (zh, en, yue, fr, de, it, ja,
ko, pt, ru, es), not automatic. This is stricter than Qwen ASR's much
broader transcription language coverage. Inputs must be verified 16 kHz
mono PCM16, up to five minutes. No AUTO/HETERO device selection.

The successful output includes the transcript, `words` with individual
start/end seconds, `timingSource`, ASR and alignment durations, initialization
duration, and requested device evidence with `deviceNameResolved`, plus a
`timestampsAdjusted` flag. Empty, non-finite, negatively ordered or
non-monotonic timings fail with nonzero exit instead of estimating timing; a
word end past the audio duration is clamped to it and flagged through
`timestampsAdjusted`.
`initMs` is the sum of ASR pipeline and aligner construction only; it excludes
inference and pin verification. Only one model is resident at a time (the ASR pipeline is released
before the aligner loads). The worker also checks that the returned word text
matches the transcript after Unicode-aware normalization: ASCII is case-folded
to letters and digits, non-ASCII letters are kept, and Unicode whitespace,
punctuation and symbols are dropped, so dropped or garbled words fail the run
for Latin, Cyrillic and CJK text alike. Clients needing stronger coverage
guarantees must still validate it themselves. Device and
language arguments must be ASCII. Invalid UTF-8 in model text is replaced with
U+FFFD in JSON output for all commands.
The `transcribe` Whisper protocol is unchanged by this command, including its
legacy one-hour PCM diagnostic. For `transcribe-qwen`, the worker performs the
pin checks above; the managed backend must still map relative word spans to its
requested region offsets and validate memory admission and selected model before
launching. Model-free helper tests for the Qwen additions (coverage
normalization, argument and language validation, WAV data-chunk bounds and
model pin/SHA-256 verification) live in `test_worker_helpers.cpp` and run
SDK-free in the `openvino-worker-tools` workflow.

### Reproduce the forced aligner

The export used only the official Apache-2.0 [Qwen3-ForcedAligner-0.6B](https://huggingface.co/Qwen/Qwen3-ForcedAligner-0.6B/tree/c7cbfc2048c462b0d63a45797104fc9db3ad62b7)
revision, not an unlicensed community conversion. See
[qwen-forced-aligner-fp16-provenance.json](qwen-forced-aligner-fp16-provenance.json)
for all source/output digests, exact export command and package versions. The
same 23 artifact pins are in `qwen3-forced-aligner-fp16-pins.txt` and the
local-only experimental bundled-manifest entry; no download sources or public
distribution are declared. The Apache-2.0 license and notice artifacts are
covered in `docs/legal/THIRD_PARTY_NOTICES.md`.
Recreate the export environment separately from deployed Trackdub: Python 3.12,
OpenVINO 2026.5.1, Optimum Intel 2.4.1, Transformers 4.57.6, and qwen-asr 0.0.6.
Verify the pinned original source snapshot first, then execute the recorded
local-path export. Remote custom code was not enabled. This is an offline
developer conversion; Python is not required by the native worker.

Use `qwen-timestamps-smoke.py` with the real worker, pinned ASR candidate,
verified aligner export and normalized fixture. Pass the matching
`--asr-pins` and `--aligner-pins` files and optionally set `--timeout`; the
harness reports timeouts with partial worker stderr. The worker supports only
direct device IDs and explicit supported alignment languages. The exported
weights remain a private, local-only derived candidate; its manifest entry
requires hash verification but declares no download sources.

### Native CPU smoke results

On Windows x64 / Ryzen 7 5700X3D with the pinned OpenVINO GenAI
2026.5.1 SDK, the real C++ worker returned word spans for both INT8
Qwen ASR candidates using the derived FP16 aligner:

| ASR | Fixture | Word spans | Init ms | ASR ms | Alignment ms | WER |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.6B | English CC0 6.34 s | 16 | n/a | 60061.7 | 53419.2 | 0 |
| 1.7B | English CC0 6.34 s | 16 | n/a | 130288 | 72674.2 | 0 |
| 0.6B | Private Spanish 24.49 s | 76 | n/a | 69195.2 | 88053.6 | unknown |

The Init ms values are unavailable (null in the evidence file, shown as n/a
above): those runs were recorded before `initMs` was corrected to exclude
inference and have not been re-measured. Re-run the smoke with the current
worker to populate them; see the `initMsNote` in
[qwen-timestamps-evidence.json](qwen-timestamps-evidence.json). The recorded
model-backed runs predate required pin-file enforcement, word-end clamping and
`timestampsAdjusted`, and later transcript-normalization changes. They are
historical results from an earlier worker build, not verification of the final
worker. Re-run the updated smoke with matching pin files before using them as
verification evidence.

In those earlier runs, the smoke harness reported boundedness and monotonicity
checks and normalized word-text coverage; those results do not verify the final
worker's clamping or normalization behavior. The English transcript also matched
the independent CC0 reference. The Spanish fixture has no independently scored
transcript in this experiment. No word-boundary accuracy metric is claimed for
either language. The recorded negative checks rejected unsupported Arabic
alignment, AUTO selection and an invalid input fixture;
qwen-timestamps-smoke.py additionally asserts the non-ASCII language argument,
missing aligner directory and over-five-minute WAV rejections when run with the
real worker. The existing native Whisper protocol passed its regression on the
same host.

See [qwen-timestamps-evidence.json](qwen-timestamps-evidence.json). Spanish
words and private transcript are deliberately omitted. All 24 private
content-addressed Azure objects (23 export files and the provenance receipt;
1,865,949,207 bytes) were SHA-256 verified after readback. This is a CPU
feasibility spike, not a speed recommendation: initialization, transcription
and forced alignment are costly even for the short fixtures. No other
language or GPU/NPU route is proven, no managed Trackdub adapter or automatic
catalog selection is enabled, and no public download is authorized by this PR.
The aligner's local-only experimental manifest entry has no download sources.

## Qwen CPU tuning and known-transcript alignment

For an existing (e.g. edited or cached) transcript, use:

```text
trackdub-openvino-worker align-qwen ALIGNER_DIR WAV CPU en TRANSCRIPT_FILE ALIGNER_PINS 4
trackdub-openvino-worker transcribe-qwen ASR_DIR ALIGNER_DIR WAV CPU en ASR_PINS ALIGNER_PINS 4
```

The optional final CPU thread count is an explicit per-request compile property;
omitting it preserves the SDK default. It is rejected for accelerator devices.
Each model directory is verified against its pin file (size and SHA-256) immediately
before its pipeline or aligner is constructed.
Known-transcript alignment does not load or invoke ASR and reports `asrMs: null`.
Both commands report `mode`, `cpuThreadsRequested` and independent stage durations. The full path releases the ASR pipeline before loading the aligner; `initMs` sums the two constructor timings and does not double-count ASR inference.
The caller remains responsible for transcript validity, language, cache identity,
memory admission, model hash verification and absolute timeline offset. Never
replace an initial transcription with alignment-only unless the correct
transcript is already available.

On the tested Ryzen 7 5700X3D, timings varied drastically even on identical
inputs and repeated runs. Four threads was initially faster than default,
but the reversed-order repeat and instrumented runs disproved a reliable
speedup. The instrumented host was approximately 95–99% CPU busy; sampled
worker CPU time was similar even when wall time differed by tens of seconds.
Keep the runtime default unless matched measurements on a representative
idle host establish an improvement. The thread knob is an opt-in diagnostic,
not a global default.

One matched full CC0 transcription/alignment run was 144.1 s at default and
31.4 s with four requested threads (init included); transcripts and word
spans were identical. This is an observation, not a reproducible speedup.
Known-transcript alignment avoids the ASR pass entirely and returned the
same spans with `asrMs: null`. Align-only skips the ASR pass by design; no
matched speed benchmark of align-only against the full route was run.

### Independent timing control

Run `make-controlled-timing-fixture.py --output <new-dir>` with eSpeak NG and
FFmpeg. Synthetic individual words are independently placed at exact sample
offsets after deterministic -40 dB peak-relative trimming. The fixture receipt
is [controlled-timing-reference.json](controlled-timing-reference.json).
It is not an adjudicated natural-speech corpus. The combined WAV and reference
were verified on readback from the private benchmark-fixtures container.
The public reference omits the machine-specific eSpeak data directory from the version string; the private canonical reference SHA-256 is recorded in the evidence. All timings, words and fixture hashes are identical. No audio is in this code change.

Score a candidate using:

```text
python qwen_timing_score.py --fixture <wav> --reference <reference.json> --prediction <worker.json>
python -m unittest -v test_qwen_timing_score
python qwen-align-only-smoke.py --worker <exe> --aligner-dir <dir> --fixture <wav> --transcript <txt> --aligner-pins <pins> --reference <reference.json> --cpu-threads 4
```

The scorer checks fixture identity, explicit reference kind, bounded and
monotonic spans, exact normalized text matching in order (not optimized by
timestamp proximity), coverage, unmatched words and boundary errors. Missing
matches are not rewarded with zero error; the within-80-ms fraction uses all
reference boundaries. For references marked `human-adjudicated` it only
checks that review fields (`reviewStatus` of `gold`, reviewer, revision,
attestation, and a well-formed `reviewedTsvSha256`) are present. This is a
format-only check: the scorer does not verify the hash against a reviewed TSV or
validate the attestation, so the private corpus curator must own that gate. The current pipeline's
word accuracy on real footage remains unqualified until that review occurs.

### INT8 candidate (-49% artifact size)

An offline weight-only INT8 export of the same official aligner source
completed using the same pinned Optimum Intel toolchain. It is a local
experimental candidate only. The FP16 export contains 1,865,942,849 bytes;
INT8 contains 954,838,902 bytes. In the four-run ABBA screening at four
threads, FP16 alignment took 95.139 and 21.544 seconds; INT8 took 35.070 and
37.446 seconds. All four returned the same 41.54 ms boundary MAE, 100% word
coverage and 90% of reference boundaries within 80 ms on the controlled
6.62-second fixture. Runtime variability precludes claiming a durable
speedup. Retain the FP16 default; INT8 is a memory/storage candidate, not
qualified for distribution. Natural speech quality remains unscored against
human-adjudicated timings.

Prior screening used the pre-review worker (both ASR/aligner resident during
the full transcribe-and-align pass). It is preserved as exploratory evidence,
not as a benchmark of the latest worker that releases ASR first. See
[qwen-cpu-quality-evidence.json](qwen-cpu-quality-evidence.json).

### Final rebased native worker regression

The native regression record in qwen-cpu-quality-evidence.json
(finalRegression) was captured at source commit edb1097f: the Release build
passed all four native cases (including 8 negative checks) and the 8 scorer
unit tests that existed at that commit. The scorer suite has grown since and
now has 16 tests, which the openvino-worker-tools CI workflow runs. Native
build and smoke evidence has not been regenerated for later commits. The independent
control again returned 41.54 ms MAE, 100% word coverage and 90% within 80 ms.
On the CC0 English clip, alignment-only (4 requested CPU threads) took
7.381 s init + 15.958 s alignment. The full default-thread route took
21.684 s combined session initialization + 55.239 s ASR + 16.868 s alignment.
Both returned identical 16 word spans and the full route had WER/CER 0.
These one-run values are not matched-thread, idle-host performance claims;
alignment-only eliminates the ASR pass by design. Native Whisper Base
transcription also remained exact. No natural timestamp gold is implied.
