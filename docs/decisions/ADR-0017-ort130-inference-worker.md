# ADR-0017: Out-of-process ORT 1.30 inference worker on Windows

- Status: Accepted and implemented (amended 2026-10-09: GenAI runs in-process on Windows ML 2.4; see Amendment. Amended 2026-12-22: current versions and hosted families below)
- Amendment 2026-12-22: the worker now hosts Kokoro TTS and qwen-genai CUDA translation. Current pins are stock ORT 1.32.0 and GenAI 0.20.0 in the worker, Windows ML ORT 1.30.1 in the application process (`Directory.Packages.props`). Version numbers in the context and decision sections below are the 2026-10-08 record, not current pins.
- Date: 2026-10-08
- Decided by: Tony, 2026-10-08 (choice of "split GenAI out of process" over downgrading GenAI or
  dropping DirectML)

## Context

One Windows process loads exactly one `onnxruntime.dll`, and today two consumers need different ones:

| Consumer | Needs | Why |
|---|---|---|
| DirectML stages (VAD, Whisper ONNX, MADLAD, OPUS, separation, ...) | Windows ML ORT 1.24 | DirectML ships only in Windows ML's ORT and the standalone ORT DirectML package, which ends at 1.24.4. ORT 1.30 CPU and GPU builds expose neither `OrtSessionOptionsAppendExecutionProvider_DML` nor a DirectML catalog device. |
| ORT GenAI 0.17.1 (Phi translation, Whisper GenAI, Qwen refinement) | ORT 1.30 | `GenAiNativeCompatibility` rejects a major/minor mismatch, and GenAI's config finalizer can terminate the host on mismatch. |
| Native CUDA EP (Kokoro TTS) | ORT 1.30 GPU build | The CUDA EP provider bridge only exists in the GPU build; Kokoro fails on DirectML (`ConvTranspose` 80070057) and on TensorRT-RTX (Myelin shape inference). |

The desktop resolves the conflict today by copying ORT 1.30 over Windows ML's DLL
(`AlignOnnxRuntimeNativeForGenAi`). Measured on 2026-10-08 through the real pipeline
(controlled-matrix, RTX 5070): with that root, VAD and Whisper ASR request `dml` and run on `cpu`,
with session-options fallback "DirectML catalog execution provider is not visible in
OrtEnv.GetEpDevices(); direct: Unable to find an entry point named
'OrtSessionOptionsAppendExecutionProvider_DML'". With Windows ML's ORT 1.24 root the same stages
run `dml -> dml`. The TensorRT-RTX EP ABI plugin works with either root.

So the shipped desktop silently runs every DirectML stage on the CPU.

## Decision

1. **The application process loads Windows ML's ORT 1.24** (DirectML, Windows ML catalog EPs,
   TensorRT-RTX plugin). The desktop stops overwriting it.
2. **A second .NET process, the ORT 1.30 worker, hosts everything that needs ORT 1.30:** ORT GenAI
   engines and native-CUDA engines. It ships with the application, built from this repository; it
   contains no Python and adds no end-user runtime dependency beyond the CUDA/cuDNN libraries the
   native CUDA route already requires.
3. **Engines stay behind the existing contracts.** The application talks to worker-hosted engines
   through proxy adapters implementing `ITranslationEngine`/`IStreamingTranslationEngine`,
   `IAudioTranscriptionEngine` and `ITtsEngine`. The planner, stage handlers, commit boundary and
   evidence recording do not change per executor.
4. **The application supervises the worker:** start on first use, handshake with a version stamp
   (worker and application must be the same build), crash detection with bounded restarts,
   cancellation forwarding, and shutdown with the session. A dead or mismatched worker is a stage
   failure with a stated reason, never a silent in-process fallback.
5. **Honest readiness.** Worker presence, its ORT/GenAI versions, and the provider each engine
   actually used are reported as stage evidence, the same as in-process engines.
6. **Proven in the harness first:** no route moves to the worker until controlled-matrix evidence
   shows the selected provider and first-use/warm latency through it.

## Relationship to ADR-0016

ADR-0016 scopes a Rust-supervised Python worker for `.pt`-only models. This ADR is narrower: a
same-language .NET process that exists only because two ORT builds cannot share one process. If the
ADR-0016 sidecar ships, its IPC envelope can host these engines too; until then this worker uses
its own minimal protocol.

## Consequences

Positive:

- DirectML works again for every DirectML-routed stage in the desktop.
- GenAI keeps its required ORT 1.30, and Kokoro can use the CUDA EP (~5x faster than CPU on an
  RTX 5070 in a raw ORT probe).

Negative:

- A second executable to build, sign and ship; cross-process calls add serialization cost
  (text in/out for GenAI translation, PCM out for TTS).
- GPU memory is split across two processes, so the session pool's VRAM admission no longer sees
  the worker's allocations.

## Alternatives considered

- **ORT 1.30 GPU build as the single root:** keeps GenAI and CUDA but leaves DirectML (and so
  non-NVIDIA GPUs) unusable.
- **Windows ML 1.24 root plus a GenAI downgrade:** restores DirectML but loses GenAI 0.15-0.17 work
  and keeps Kokoro on the CPU.

## Amendment (2026-10-09): GenAI moves to Windows ML, not to the worker

> Partly superseded by the 2026-12-22 amendment above: the worker now also hosts `qwen-genai` CUDA translation.

A Microsoft-supported route removes the GenAI half of the conflict. ORT GenAI ships a Windows ML
flavor, `Microsoft.ML.OnnxRuntimeGenAI.WinML` (same 0.17.1 release; it depends on
`Microsoft.Windows.AI.MachineLearning` 2.1.1 or later). Microsoft Learn's "Run LLMs and other
generative models using ONNX Runtime and Windows ML" points Windows apps at it. It runs GenAI on
the Windows ML runtime instead of shipping its own `onnxruntime.dll`.

Core now references `Microsoft.Windows.AI.MachineLearning` 2.4.89 (ONNX Runtime 1.27.1 with
DirectML; previously 2.0.300 with 1.24), and the Windows build references the `.WinML` GenAI
package. The Windows output carries a single `onnxruntime.dll`, Windows ML's, serving DirectML,
the catalog EPs, the TensorRT RTX plugin and GenAI. `GenAiNativeCompatibility` accepts that pairing.

Measured in the core bench host on an RTX 5070 (`clip.mp4`, full pipeline, fresh process):

| Stage | Provider |
|---|---|
| VAD | `dml` |
| Diarization | `tensorrt-rtx` |
| ASR | qwen3-asr on `dml` |
| Text refinement | GenAI on CPU |
| Translation | `cpu` |
| TTS | `cpu` |

GenAI on DirectML does not work with the bundled exports, which are CPU/CUDA exports:

- Whisper-GenAI rejects the default graph capture. With capture off, it segfaults in the encoder
  pass.
- Qwen2.5 fails its first DirectML kernel (`0x80070057`).

So the GenAI families exclude DirectML as well as TensorRT, and run on CPU, as they effectively
did under the old ORT 1.30 root.

Decision 2 therefore narrows: **the worker hosts only native-CUDA engines** (Kokoro). GenAI stays
in-process on Windows ML. The desktop removes `AlignOnnxRuntimeNativeForGenAi` once it consumes
this core.

## Amendment (2026-11-28): protocol v3 binary TTS attachments

The worker protocol is version 3. Small control and metadata messages remain JSON in the original
4-byte length-prefixed envelope. When a message declares `binaryPayloadLength`, exactly that many
bytes immediately follow the JSON frame. Kokoro WAV output uses this attachment instead of base64
text inside the JSON payload; translation and other small values remain JSON.

This is not a cross-version wire compatibility guarantee. Application and worker still must be the
same build. Keeping the original JSON envelope for control messages means an accidental old/new
pair can still parse hello and report the version or build-stamp mismatch deliberately instead of
failing inside an incompatible binary frame.

Measured through the production client against a deterministic echo worker with a 256 KiB WAV
payload, excluding model execution, the round trip improved from 6340.3-7099.7 us to 406.4 us
(15.6-17.5x) and managed client allocation fell from 2086.2 KiB to 268.5 KiB. The remaining
allocation is close to the unavoidable returned WAV byte array. Evidence:
`docs/benchmarks/runtime-async-compiler-mode.md`.

## Amendment (2026-12-22): protocol v4, SAM-Audio separation in the worker

The worker also hosts SAM-Audio small (ONNX, engine family `sam-audio`) on CUDA, because Windows
ML's ONNX Runtime has no CUDA provider and a CPU run takes many times the audio's length. CUDA
plans for it go to the worker whenever the application process does not list CUDA itself, so it
is the choice both when a request names `sam-audio` and in the automatic choice on an NVIDIA GPU
with enough memory. Without a usable worker, CUDA is not offered to the family.

- **Files stay out of the pipe.** `separation.run` carries the source and stem paths. The worker
  reads and writes the files and returns only the result metadata.
- **Progress.** The worker sends `progress` messages with the request's id before its result.
- **Cancellation waits.** A cancelled separation returns only after the worker stopped, so the
  caller can delete the output directory. A worker that does not stop within 15 s is killed. A worker whose
  response stream breaks is killed before its calls fail, because it may still be running and writing.
- **Smoke test.** `separation.smoke` runs the flow graph once in the worker.
- **No silent CPU run.** In the worker a graph whose session lands on another provider fails.
- **GPU memory.** The worker holds one graph at a time and unloads each when its pass ends, so
  nothing of SAM-Audio stays loaded between requests. While it runs, the application reserves
  4.5 GB in its own session pool, which evicts idle models to make room. If the pool cannot free
  that within 10 s, the worker runs in what is free.

## Amendment (2026-12-24): CUDA speech models in the worker

The worker also serves Silero VAD, Sortformer, OPUS-MT, Qwen3-TTS and CosyVoice for
native CUDA plans. The application's adapters retain model selection and voice-cloning
consent checks. The VAD and diarization requests carry file paths and return timestamped
results. OPUS-MT uses the translation request and returns translation provenance. TTS
continues to return a binary WAV attachment. The same worker hosts the provider smoke
for each new route.

These operations use protocol v5. The Windows pipeline CLI accepts a native CUDA pin with
`--execution-provider cuda`. The `trt-rtx` token selects TensorRT RTX.

## Amendment (2026-12-25): Phi translation in the worker

The worker also runs `phi-genai` translation on CUDA, over the same translation request and smoke
as `qwen-genai`. The application ships the Windows ML GenAI build, which has no CUDA provider, so
without a usable worker CUDA is not offered to the family.

Planning does not load the model, and a stage has no CPU retry. So on Windows only Phi-4-mini's
`gpu-int4` export takes CUDA, on a GPU with at least 9 GB; other exports and Phi models stay on CPU.
The protocol is unchanged.
