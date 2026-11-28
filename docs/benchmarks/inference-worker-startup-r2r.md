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
| Normal publish | 24 | 225.9 ms | 43.5 ms | 0.609 ms |
| ReadyToRun publish | 24 | 211.6 ms | 43.6 ms | 0.716 ms |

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
  worker-startup-probe echo-tts 12 1 \
  micro-r2r=<out>/micro-r2r/Trackdub.Benchmarks.Micro.exe \
  micro-normal=<out>/micro-normal/Trackdub.Benchmarks.Micro.exe
```

The probe prints one row per measured fresh process and a summary per target. Redirect standard
output to keep the evidence artifact.
