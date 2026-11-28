# Runtime Async compiler-mode measurement (2026-11-28)

## Question

Should Trackdub enable .NET 11 runtime-native async (`runtime-async=on`) repo-wide?

## Method

- Benchmark source: `src/Trackdub.Benchmarks.Micro/RuntimeAsyncBenchmarks.cs`. Shared benchmark
  loops use static generic steps rather than delegates so the measured asynchronous callee is not
  hidden behind an indirect call.
- Two Release builds of the same source: default compiler async and `-p:Features=runtime-async=on`.
- The mode switch was verified by inspecting the produced benchmark assembly: the default build
  contains compiler-generated `<...>d__` state-machine type names and the runtime-async build does
  not. The runtime-async benchmark assembly was also smaller (24,064 bytes versus 29,696 bytes in
  the measured comparison pair).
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
- The already-completed async iterator case was about 8% faster with no allocation change.

It is not a blanket win when methods really suspend:

- The controlled synchronous-continuation case was 17-29% slower and allocated 11% more.
- The `TaskCompletionSource` case was 32-38% slower and allocated 34% more.
- `Task.Yield` was 15-16% faster and allocated 28% less, but this case includes thread-pool
  scheduling noise and should not be treated as proof for all suspension-heavy code.

## Decision

Do not enable Runtime Async repo-wide yet. The feature is compile-compatible with Trackdub and the
synchronous-completion wins are substantial, but the suspension regressions are also substantial.
Trackdub's important paths contain both shapes: cache hits and already-completed orchestration on
one side, process, file, network, and inference-worker waits on the other. A global switch is not
justified until a representative Trackdub workload shows that the wins dominate the regressions.

The next useful measurement is a realistic worker IPC or process-streaming benchmark, not another
isolated task primitive benchmark. Such a benchmark should separate serialization/copying costs
from await machinery so a nanosecond-scale regression is not hidden behind millisecond-scale I/O.
