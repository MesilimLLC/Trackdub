# Native OpenVINO backend

`Trackdub.Inference.OpenVino` integrates the process-per-command C++ Runtime
and GenAI worker from [PR #911](https://github.com/MesilimLLC/Trackdub/pull/911).
`openvino-native` is a software backend ID. The `openvino` execution provider
continues to select the ONNX EP. The Windows ML and LinML routes still go through
the existing manifest planner.

## Explicit Whisper selection

1. Supply the optional native pack for the host. Use the worker from PR #911 and
   the matching 2026.5.1 Runtime, GenAI, Tokenizers, and platform dependencies with
   their notices. Keep DLLs beside the Windows executable. On Linux the pack
   must resolve its shared libraries via its loader configuration (for example,
   a relative RUNPATH). End users need no Python, Conda, or global OpenVINO SDK.
2. Place the pack in `runtimes/<rid>/native/openvino` beside the app, or set
   `TRACKDUB_OPENVINO_WORKER_PATH` to its executable. Run the executable with
   `probe` to enumerate exact device IDs and names and see the runtime build.
3. Populate the exact cache directory below with every pinned file. The
   [PR #911 acquisition helper](https://github.com/MesilimLLC/Trackdub/blob/d539f345/tools/native/openvino-worker/acquire-candidate.py)
   is an optional developer-side staging tool. Supply
   `--model OpenVINO/whisper-base-int8-ov --destination <staging-directory>`.
   Copy only the pinned files into the exact cache directory. The staging
   helper can also create local download metadata. Files and their hashes
   are anchored in the managed assembly. The runtime does not acquire models
   automatically.
4. Set `TRACKDUB_OPENVINO_DEVICE=CPU` and explicitly select ASR model
   `openvino-native/whisper-base-int8`. Remove any stage ONNX provider override.

```text
<model-cache>/openvino-native/v1/whisper-base-int8/0606293f0511136ada21755a265492f623a934b8/
```

Planning requires the pinned worker runtime build, direct CPU enumeration,
a conservative 2 GiB of host memory headroom, and the exact XML/BIN,
tokenizer, and configuration file set. The memory floor is an admission
guard, not a measured footprint. Planning readiness describes those
checks. Successful ASR execution is reported separately. The adapter
serializes worker admissions within the managed process, checks runtime and
memory once per request, verifies a private copy of the pinned artifacts for
all worker commands in that request, and
keeps the input region indices and timeline. Product audio uses the existing
media normalization tooling when a clip needs conversion to 16 kHz mono.
Treat the cache as application-owned and provision it before running inference.

## Worker contract and future pipelines

The client follows PR #911's CLI with `probe` and
`transcribe MODEL_DIR WAV DEVICE LANGUAGE`. A successful command writes one
JSON object to stdout. Nonzero exits surface the worker error from stderr.
Probe and transcription deadlines are 15 seconds and five minutes respectively.
Caller cancellation terminates the worker process tree. Any selected-device
mismatch fails the stage. The worker's `SelectedDeviceOnly` evidence maps to
`SelectedProviderOnly`; verified acceleration stays unset.

GPU and NPU IDs can appear in probe output. Model-device admission is currently
CPU-only. There is no automatic device substitution or model recommendation.
The remaining nine export IDs in PR #911 are reserved and blocked. Promotion
requires a stage adapter, its own artifact and capability validation, and
controlled evidence for the specific model, runtime build, and device.

| Pipeline | Extension point and contract |
| --- | --- |
| WhisperPipeline | ASR adapter with PCM clip input, pinned generation config and timestamped output. |
| ASRPipeline | Add a separate Qwen3-ASR adapter and operation. Validate the model's own audio frontend, tokenizer and timestamp semantics. |
| LLMPipeline | Add separate translation and refinement stage adapters over a text operation. Pin the chat template and generation settings and define cancellation and output validation for each stage. |
| Text2SpeechPipeline | Add a Kokoro TTS adapter and waveform operation. Pin voices and any phonemization assets, and validate the voice, language and output audio format. |

Each adapter can use the same worker lifecycle and backend contributor seams.
Each operation owns its request, response, license, and model/device admission
rules. See [Backend planning contributors](inference-backend-contributors.md).

## Portable evidence

Set `TRACKDUB_OPENVINO_PACK_ROOT` at kit build time to a directory containing
`win-x64` and/or `linux-x64` subdirectories. Each must include the worker and its
app-local dependencies. The kit scripts copy the directory as a unit for the
matching target and record `openVinoWorkerBundled`. Model files are provisioned
separately.

```bash
TRACKDUB_OPENVINO_DEVICE=CPU ./Trackdub.Benchmarks.DevHost asr-bench clip-16k.wav \
  --backend openvino-native --model openvino-native/whisper-base-int8 \
  --profile smoke --model-cache-directory /data/models --output ./openvino-smoke.json
```

The runner requires mono PCM16 at 16 kHz. Use the benchmark's reference and
fixture hash options to record WER/CER and fixture identity. The portable
report records runtime build, model revision, exact selected device ID/name,
wall time and selected-device evidence. The matrix treats this as smoke
evidence. PR #911 reported WER 0 for the six-second Base INT8 CPU fixture.
That spike predates this managed integration, and GPU/NPU execution remains
unverified.
