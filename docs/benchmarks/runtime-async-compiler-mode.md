# Runtime Async compiler-mode measurement (2026-11-28)

## Question

Should Trackdub enable .NET 11 runtime-native async (`runtime-async=on`) repo-wide?

## Method

- Benchmark source: `src/Trackdub.Benchmarks.Micro/RuntimeAsyncBenchmarks.cs`. Shared benchmark
  loops use static generic steps rather than delegates so the measured asynchronous callee is not
  hidden behind an indirect call.
- Two Release builds of the same source: default compiler async and `-p:Features=runtime-async=on`.
- The mode switch was verified by inspecting the produced benchmark assembly: the default build
  contains compiler-generated `<...>d__` state-machine type names for the task-returning methods,
  while the runtime-async build does not. Async iterators are the exception in SDK 11.0.100:
  `<EnumerateCompletedAsync>d__` remains in both assemblies, so the iterator row is a control
  measurement rather than isolated Runtime Async evidence. The runtime-async benchmark assembly was
  also smaller (24,064 bytes versus 29,696 bytes in the measured comparison pair).
- BenchmarkDotNet ran the produced assemblies directly with `InProcessEmitToolchain`, 3 warmup
  iterations, 8 measured iterations, and a 50 ms target iteration time. Two repetitions were run
  for each mode.
- `InProcess` is deliberate for this comparison. BenchmarkDotNet's generated out-of-process host
  uses a project reference and does not propagate the compiler-only `Features` override, so it can
  rebuild the benchmark assembly in the default mode.
- Environment: AMD Ryzen 7 5700X3D, 64 GB RAM, Windows 11 26300, .NET SDK 11.0.100, .NET 11.0.0,
  x64 RyuJIT with AVX2.

The allocation column is per benchmark operation, where one operation executes the whole chain or
iterator loop. It is not per inner await.

## Results

| Benchmark | Baseline means | Runtime Async means | Runtime time ratio | Baseline alloc | Runtime alloc |
| --- | ---: | ---: | ---: | ---: | ---: |
| `CompletedTaskChain` | 1582.3, 1604.9 ns | 288.2, 223.5 ns | 0.14-0.18x | 4104 B | 72 B |
| `CompletedValueTaskChain` | 1110.3, 1172.6 ns | 294.9, 234.6 ns | 0.20-0.27x | 72 B | 72 B |
| `SynchronousContinuationTaskChain` | 3603.6, 3308.4 ns | 4218.2, 4253.5 ns | 1.17-1.29x | 6984 B | 7752 B |
| `TaskCompletionSourceTaskChain` | 4474.8, 4410.5 ns | 6174.7, 5830.6 ns | 1.32-1.38x | 6728 B | 9032 B |
| `CompletedAsyncIteratorConsumption` | 794.9, 891.2 ns | 735.1, 824.2 ns | 0.92-0.92x | 176 B | 176 B |
| `YieldingTaskChain` | 3688.9, 3763.0 ns | 3150.7, 3172.9 ns | 0.84-0.85x | 880 B | 632 B |

## Interpretation

Runtime Async is a large win when async methods complete synchronously:

- `CompletedTaskChain` ran in 14-18% of the baseline time and reduced allocation by 98%.
- `CompletedValueTaskChain` ran in 20-27% of the baseline time with no allocation change.
- The already-completed async iterator case was about 8% faster with no allocation change, but this
  row is inconclusive: only two repetitions were run, so no confidence interval can be derived (both
  repetitions agree on about 0.92x), and the iterator keeps its compiler-generated state machine in
  both builds.

It is not a blanket win when methods really suspend:

- The controlled synchronous-continuation case was 17-29% slower and allocated 11% more.
- The `TaskCompletionSource` case was 32-38% slower and allocated 34% more.
- `Task.Yield` was 15-16% faster and allocated 28% less, but this case includes thread-pool
  scheduling noise and should not be treated as proof for all suspension-heavy code.

## Worker IPC measurement

`WorkerIpcSerializationBenchmarks` and `WorkerIpcProcessBenchmarks` extend the probe to the real
inference-worker shape. The process benchmark uses the production `InferenceWorkerClient` against
a deterministic echo worker. The worker performs no inference; it answers the real framed JSON
protocol with a representative 256 KiB TTS WAV payload. Two repetitions used the same compiler-mode
builds, `InProcess`, 3 warmups, 8 iterations, and a 100 ms target iteration time.

Means are in microseconds. Allocation is per client benchmark operation and does not include the
child worker process.

| Benchmark | Baseline means | Runtime Async means | Runtime time ratio | Baseline alloc | Runtime alloc |
| --- | ---: | ---: | ---: | ---: | ---: |
| `TtsRoundTrip` | 6340.3, 7099.7 us | 6903.9, 7725.7 us | 1.088-1.089x | 2086.2 KiB | 2033.9 KiB |
| `EncodeTtsWavBase64` | 74.8, 77.3 us | 73.6, 81.3 us | 0.984-1.051x | 683.0 KiB | 683.0 KiB |
| `DecodeTtsWavBase64` | 70.4, 74.9 us | 73.0, 82.7 us | 1.036-1.103x | 256.6 KiB | 256.7 KiB |
| `WriteTtsResultFrame` | 1270.0, 1195.0 us | 1089.0, 1323.7 us | 0.857-1.108x | 1126.1 KiB | 1189.2 KiB |
| `ReadTtsResultFrame` | 2462.8, 2958.8 us | 2796.6, 3214.9 us | 1.087-1.136x | 1525.5 KiB | 1514.8 KiB |

The production-shaped round trip was consistently about 9% slower with Runtime Async. Managed
allocation in the client was only about 2.5% lower. The pure base64 operations were neutral within
noise, as expected because they contain no async machinery. Frame write results were inconsistent
across repetitions, while frame reads were consistently slower.

This confirms the cost-structure concern: the worker IPC path is dominated by JSON framing, base64,
large-buffer copying, process pipes, and correlation machinery. Runtime Async does not provide a
representative workload win here; it shows a measurable regression instead.

A follow-up binary-floor comparison on the same 256 KiB payload measured the cost of length-prefixed
binary audio without metadata serialization in a separate exploratory run. It is not a complete protocol design, but it bounds
what binary framing could remove:

| Operation | Measured cost | Allocation |
| --- | ---: | ---: |
| Write length-prefixed binary audio to `Stream.Null` | about 0 us | 0.1 KiB |
| Read length-prefixed binary audio from memory | 49.3 us | 257.0 KiB |
| Write current JSON/base64 result frame to `Stream.Null` | 1126.5 us | 1748.5 KiB |
| Read current JSON/base64 result frame from memory | 2699.7 us | 1514.6 KiB |

The exploratory legacy write allocation of 1748.5 KiB is not directly comparable with the 1126.1 KiB
`WriteTtsResultFrame` row above because the exploratory harness measured a different write setup, not
a rerun of the same operation. Allocation per operation is deterministic, so the gap is not run-to-run
noise; treat that figure as a different-operation reference and use the comparison only directionally.
Even after accounting for metadata, real pipe writes, and implementation overhead, the serialization
layer has substantial headroom. Binary audio framing is therefore a higher-value optimization than
either Runtime Async or source-generated JSON for this payload shape.

## Protocol v3 binary attachment measurement

The binary-floor result was implemented as inference worker protocol v3. Control and metadata
messages remain small JSON frames. TTS WAV bytes are no longer base64-encoded inside that JSON; the
JSON message declares `binaryPayloadLength`, and exactly that many bytes follow the JSON frame.
Keeping the original 4-byte JSON envelope for every message also preserves deliberate hello and
version mismatch behavior when control messages cross old and new build combinations.

The post-change run used the same host, 256 KiB payload, `InProcess` job, 3 warmups, 8 iterations,
and 100 ms target iteration time. The pre-change values are the default-compiler baseline rows from
the earlier Runtime Async comparison. The echo worker performs no inference, so the round trip
measures process pipes, client correlation, protocol serialization, and payload transfer rather
than model execution.

Reproducibility note: the v3 post-change run used the default compiler mode on the working tree that
became commit `5b1636fd`. The v2 baseline is historical evidence measured while the protocol v2
implementation was present; use commit `c9307cb6` as the v2 reproduction point. The current benchmark
source always writes protocol v3, so the table is a commit-to-commit comparison rather than a
simultaneous A/B benchmark in one checkout.

| Benchmark | Protocol v2 JSON/base64 | Protocol v3 binary attachment | Effect |
| --- | ---: | ---: | --- |
| `TtsRoundTrip` | 6340.3-7099.7 us, 2086.2 KiB | 406.4 us, 268.5 KiB | 15.6-17.5x faster; 87.1% less client allocation |
| `WriteTtsResultFrame` | 1195.0-1270.0 us, 1126.1 KiB | 1.4 us, 1.0 KiB | base64 and large-frame copies removed |
| `ReadTtsResultFrame` | 2462.8-2958.8 us, 1514.6-1525.5 KiB | 157.7 us, 259.7 KiB | 15.6-18.8x faster; allocation is now essentially the returned WAV byte array |

`WriteTtsResultFrame` writes to `Stream.Null`, so its post-change cost excludes real pipe transfer.
That is why the process round trip is the important end-to-end IPC number. The remaining round-trip
allocation of 268.5 KiB is close to the unavoidable 256 KiB result buffer plus small correlation and
metadata overhead. The legacy `EncodeTtsWavBase64` and `DecodeTtsWavBase64` benchmark cases remain
only as reference measurements for the removed representation; they no longer describe production
TTS IPC.

## Decision

Do not enable Runtime Async repo-wide. The compiler-mode experiment covers the benchmark project
and its `Trackdub.Inference.Onnx` dependency graph. The synchronous-completion microbenchmark wins
are substantial, but real suspension-heavy shapes regress. The production-shaped worker IPC round
trip was also consistently slower in the historical protocol v2 measurement, before binary attachments
replaced that representation; that is evidence against global enablement, not a measurement of the
current protocol v3 IPC path. A global switch would trade a possible cache-hit orchestration
improvement for regressions in important suspension-heavy shapes.

If Runtime Async is reconsidered, the only defensible path is narrow per-project adoption after
profiling proves that the project is dominated by completed-async cache-hit orchestration rather
than process, file, network, or worker waits. The higher-value optimization for worker IPC was not
async machinery: it was reducing JSON/base64 representation and copy costs. Protocol v3 now does
that with binary TTS attachments, producing the large round-trip improvement measured above.
