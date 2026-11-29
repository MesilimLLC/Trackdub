# Inference worker startup and ReadyToRun measurement

Date: 2026-11-28
Branch: `feature/runtime-async-measurement`

## Question

Does publishing the inference worker with ReadyToRun reduce cold worker startup or first-request
latency enough to justify changing the worker packaging path?

## Method

The `worker-startup-probe` mode in `Trackdub.Benchmarks.Micro` uses the production
`InferenceWorkerClient` and starts a fresh worker for every sample. Measurements are round-robin
across configurations so ordering and machine noise affect both sides similarly. Each sample records:

- time to complete the production hello handshake
- first echo TTS request, when requested
- second echo TTS request, when requested
- orderly worker shutdown

The measurement is a warm OS file-cache cold-process measurement. It does not attempt to measure a
first-ever-after-boot cold cache, because that state cannot be repeated in a controlled round-robin
experiment.

Two comparisons were run:

1. The real `Trackdub.InferenceWorker` published normally versus published with
   `PublishReadyToRun=true`. Each configuration had 24 measured hello samples across two 12-sample
   runs, with the target order reversed in the second run.
2. The benchmark echo worker published normally versus published with ReadyToRun. This isolates the
   managed protocol and first-request path without model execution. Each configuration had 24
   measured samples across two 12-sample runs, with the target order reversed in the second run.

## Publish-layout finding

A raw worker publish did not complete the production handshake. The worker answered with:

```text
The type initializer for 'Microsoft.ML.OnnxRuntime.NativeMethods' threw an exception.
```

Inspection showed that the publish output retained the wrong native ONNX Runtime payload. The root
`onnxruntime.dll` was the 23,086,400-byte Windows ML 1.27-era binary rather than the pinned stock
ORT 1.32 binary, and the `runtimes/win-x64/native` slot lacked the stock ORT provider payload.
For measurement only, both temporary publish trees were corrected by copying the pinned
`microsoft.ml.onnxruntime.gpu.windows/1.32.0` native DLLs into the root and runtime slot.

That defect predated the measurements and has since been fixed in the worker packaging. The stock
ORT and GenAI CUDA native assets now participate in the worker's publish closure, and the stock
`Trackdub.Inference.Onnx` output no longer carries Windows ML native payloads forward as copy-local
project artifacts. A current raw worker publish contains the pinned stock ORT 1.32 and GenAI CUDA
files and completes the production hello handshake. Production composition still copies the worker
build output tree rather than this publish output.

## Real-worker hello results

| Configuration | Samples | Mean | Median | P90 | Std dev |
| --- | ---: | ---: | ---: | ---: | ---: |
| Normal publish | 24 | 451.5 ms | 447.4 ms | 487.4 ms | 51.2 ms |
| ReadyToRun publish | 24 | 420.2 ms | 413.0 ms | 458.8 ms | 40.3 ms |

ReadyToRun was about 31.3 ms faster by mean (6.9%) and 34.4 ms faster by median (7.7%). The direction
was consistent across the original and reversed target order, although individual samples remained
noisy.

## Echo-worker first-request results

| Configuration | Samples | Hello median | First TTS median | Second TTS median |
| --- | ---: | ---: | ---: | ---: |
| Normal publish | 24 | 210.9 ms | 41.1 ms | 0.555 ms |
| ReadyToRun publish | 24 | 202.4 ms | 42.3 ms | 0.700 ms |

The echo comparison does not show a meaningful managed first-request win. The approximately 40 ms
first echo request is therefore better explained by first-use pipe, scheduling, correlation, and
protocol state than by JIT cost alone. The real worker does contain additional Kokoro and ONNX managed
setup that this echo path does not exercise, so this is not a complete first-synthesis measurement.

## Decision

Do not adopt ReadyToRun for the inference worker now.

The best measured case is about a 31 ms reduction in a roughly 450 ms worker handshake, and the echo
comparison shows no meaningful first-request benefit. A worker normally starts once and then remains
resident, so this is a small one-time saving rather than a per-request win. ReadyToRun also added
about 10 MiB to a 488 MiB temporary worker publish tree and would require a real publish-composition
change. The native publish-layout defect found during this experiment has been fixed, but the measured
benefit still does not justify adopting ReadyToRun.

This decision is about cost/benefit, not correctness. If future real-model profiling shows that
managed JIT is a significant part of Kokoro session construction or first synthesis, this experiment
can be reopened. Such evidence does not exist on this machine because the Kokoro model cache is not
installed here.

## Reproduction

Publish the two worker configurations:

```bash
dotnet publish src/Trackdub.InferenceWorker/Trackdub.InferenceWorker.csproj \
  -c Release -r win-x64 --self-contained false \
  -p:PublishReadyToRun=false -o <out>/worker-normal

dotnet publish src/Trackdub.InferenceWorker/Trackdub.InferenceWorker.csproj \
  -c Release -r win-x64 --self-contained false \
  -p:PublishReadyToRun=true -o <out>/worker-r2r
```

Current raw publishes contain the pinned native layout. The measurements above were taken before that
packaging fix, so their temporary publish trees were corrected manually before measurement.

Build the probe host, then measure hello startup in both target orders:

```bash
dotnet build src/Trackdub.Benchmarks.Micro/Trackdub.Benchmarks.Micro.csproj -c Release

dotnet src/Trackdub.Benchmarks.Micro/bin/Release/net11.0/Trackdub.Benchmarks.Micro.dll \
  worker-startup-probe hello 12 2 \
  normal=<out>/worker-normal/Trackdub.InferenceWorker.exe \
  r2r=<out>/worker-r2r/Trackdub.InferenceWorker.exe

dotnet src/Trackdub.Benchmarks.Micro/bin/Release/net11.0/Trackdub.Benchmarks.Micro.dll \
  worker-startup-probe hello 12 1 \
  r2r=<out>/worker-r2r/Trackdub.InferenceWorker.exe \
  normal=<out>/worker-normal/Trackdub.InferenceWorker.exe
```

Publish the echo benchmark in both modes and measure first-request shape:

```bash
dotnet publish src/Trackdub.Benchmarks.Micro/Trackdub.Benchmarks.Micro.csproj \
  -c Release -r win-x64 --self-contained false \
  -p:PublishReadyToRun=false -o <out>/micro-normal

dotnet publish src/Trackdub.Benchmarks.Micro/Trackdub.Benchmarks.Micro.csproj \
  -c Release -r win-x64 --self-contained false \
  -p:PublishReadyToRun=true -o <out>/micro-r2r

dotnet src/Trackdub.Benchmarks.Micro/bin/Release/net11.0/Trackdub.Benchmarks.Micro.dll \
  worker-startup-probe echo-tts 12 2 \
  micro-normal=<out>/micro-normal/Trackdub.Benchmarks.Micro.exe \
  micro-r2r=<out>/micro-r2r/Trackdub.Benchmarks.Micro.exe

dotnet src/Trackdub.Benchmarks.Micro/bin/Release/net11.0/Trackdub.Benchmarks.Micro.dll \
  worker-startup-probe echo-tts 12 2 \
  micro-r2r=<out>/micro-r2r/Trackdub.Benchmarks.Micro.exe \
  micro-normal=<out>/micro-normal/Trackdub.Benchmarks.Micro.exe
```

The probe prints one row per measured fresh process and a summary per target. Redirect standard
output to keep the evidence artifact.

## Real-model confirmation: Kokoro first synthesis (2026-11-28)

The echo-worker measurement above cannot answer whether ReadyToRun helps the real managed
inference path (Kokoro engine construction, tokenizer, phonemization, ORT session setup). The
probe's `kokoro-tts` mode measures that path end to end against the real inference worker:
`TRACKDUB_PROBE_KOKORO_ENTRY` points at the cached `onnx/model.onnx` and
`TRACKDUB_PROBE_KOKORO_PROVIDER` selects the execution provider.

Method: round-robin fresh worker processes, 8 rounds per target, raw `win-x64` publishes of the
fixed packaging closure, espeak-ng supplied via `TRACKDUB_ESPEAK_NG_PATH`. Measured on the CPU
execution provider: at measurement time the CUDA EP crashed the worker process on this
machine's RTX 5070 during session creation, so CUDA timings could not be collected. The managed
JIT cost that ReadyToRun addresses is provider-independent, so the CPU measurement still
isolates the question. The crash was later root-caused as a runtime pairing mismatch (cuDNN
built for CUDA 12.9 loaded against a CUDA 13 ORT), not a hardware incompatibility. A cuDNN 9
build for CUDA 13 was reported to complete CUDA warm and synthesis, but this CPU-only artifact
does not re-run that path, so the CUDA outcome is not verified here.
`WindowsCudaRuntimeDiscovery` makes an off-PATH NVIDIA install discoverable at worker startup,
preferring a cuDNN directory whose path carries the CUDA toolkit major; it does not re-pair a
cuDNN that is already loadable.

The residual robustness gap this originally documented is now closed for CUDA requests that
pass the static preflight: once those checks succeed, a native failure in EP initialization can
never surface as a catchable session-creation error, so the stock worker validates the CUDA EP
in a sacrificial subprocess of itself (`NativeEpProbeRunner`) before any in-process CUDA use. A
static preflight failure instead returns `SelectedProvider=Cuda` with `Succeeded=false`, so it
can still reach an in-process CUDA session without the probe. The probe subprocess creates a
real CUDA session over a small embedded Conv+Relu model (Relu alone never engages cuDNN, so it
cannot detect the pairing mismatch) and runs one inference; if the subprocess dies, the
bootstrap reports CPU as the selected provider and session creation routes away from CUDA
entirely. Verified end to end with the mismatched cuDNN 12.9 forced onto PATH: the worker warms
and synthesizes on CPU (secondTts 5541 ms vs 1214 ms when the probe passes and CUDA engages)
instead of dying mid-synthesis. Two honest costs: the first CUDA warm pays probe latency (warm
rises to roughly 9-10 s in probe runs, since the probe subprocess spins up its own ORT+CUDA
session), and session routing keys off `SelectedProvider` alone; the `Succeeded` flag remains
diagnostic-only.

Medians over 8 rounds per target, from the first (normal-first) run under Reproduce (ms):

| Phase | normal | r2r | delta (r2r - normal) |
|---|---:|---:|---:|
| hello handshake | 1074.6 | 977.2 | -97 |
| warm (engine + session creation) | 3471.0 | 3765.7 | +295 |
| first synthesis | 5833.6 | 6316.9 | +483 |
| second synthesis | 5648.2 | 5224.2 | -424 |
| shutdown | 161.4 | 185.9 | +24 |

Interpretation:

- The only consistent ReadyToRun benefit is roughly 100 ms in the hello handshake, once per
  worker lifetime. Round 1 of the r2r target carried the first-ever cold-cache penalty
  (hello 4608 ms, warm 16227 ms); excluding round 1 the hello delta is similar (~100-150 ms).
- Warm and first synthesis show no ReadyToRun benefit. Their cost is dominated by native ORT
  graph transformation and inference compute (the fp32 Kokoro model multi-second synthesis on
  CPU), within large run-to-run variance: firstTts ranges were 3434-8924 ms (normal) and
  4794-10920 ms (r2r).
- The first-vs-second synthesis gap (~0.19 s normal, ~1.09 s r2r; first slower in both) is
  native warm-up and input shape variability, not managed JIT; ReadyToRun does not touch it.

Decision: unchanged, now with real-model evidence. Do not adopt worker ReadyToRun: the benefit
is a one-time ~100 ms handshake saving against a ~10 MiB publish size increase and additional
publish complexity, with no measurable effect on warm or first real synthesis.

Reproduce:

```bash
export TRACKDUB_ESPEAK_NG_PATH=<repo>/tools/espeak-ng/espeak-ng.exe
export TRACKDUB_PROBE_KOKORO_ENTRY=<cache>/models--onnx-community--Kokoro-82M-v1.0-ONNX/snapshots/<rev>/onnx/model.onnx
export TRACKDUB_PROBE_KOKORO_PROVIDER=Cpu

dotnet src/Trackdub.Benchmarks.Micro/bin/Release/net11.0/Trackdub.Benchmarks.Micro.dll \
  worker-startup-probe kokoro-tts 8 0 \
  normal=<out>/worker-normal/Trackdub.InferenceWorker.exe \
  r2r=<out>/worker-r2r/Trackdub.InferenceWorker.exe

# Reversed-order control, added after the table was recorded; no result from it is reported here.
dotnet src/Trackdub.Benchmarks.Micro/bin/Release/net11.0/Trackdub.Benchmarks.Micro.dll \
  worker-startup-probe kokoro-tts 8 0 \
  r2r=<out>/worker-r2r/Trackdub.InferenceWorker.exe \
  normal=<out>/worker-normal/Trackdub.InferenceWorker.exe
```
