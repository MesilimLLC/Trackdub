# Room-tone convolution SIMD measurement

Date: 2026-11-28
Branch: `feature/runtime-async-measurement`

## Question

The room-tone convolver (`Trackdub.Media/Mixing/RoomToneConvolver.cs`) applies a direct
time-domain convolution of each speech segment with an impulse response of up to 1024 taps
during preview mixing. At one second of 48 kHz mono input that is about 49 million
multiply-accumulates per channel. The implementation relied on a comment-level assumption
that the JIT auto-vectorizes the scatter-accumulate inner loop. Does it, and how much of the
cost is removable?

## Method

`RoomToneConvolutionBenchmarks` in `Trackdub.Benchmarks.Micro` measures the convolution kernel
at production scale: 48,000 input samples (one second at 48 kHz) against a 1024-tap IR.
Two kernels:

1. `ConvolveProduction`: verbatim copy of the former scalar production nested loop.
2. `ConvolveTensorPrimitives`: per-tap `TensorPrimitives.MultiplyAdd` over contiguous spans,
   accumulating in place. Each output element accumulates its taps in the same ascending-tap
   order as the scalar loop, so summation order is preserved.

Measured with `--job short` on the AMD Ryzen 7 5700X3D (AVX2) reference machine, .NET 11.0.0.

## Results

| Kernel | Mean | Ratio | Allocated |
| --- | ---: | ---: | ---: |
| Former scalar production | 37.61 ms | 1.00 | 187.5 KB |
| `TensorPrimitives.MultiplyAdd` | 5.04 ms | 0.13 | 187.6 KB |

The JIT does not auto-vectorize the scatter-accumulate loop despite the in-code assumption:
the scalar kernel runs at roughly 1.3 MACs/ns. The TensorPrimitives kernel is 7.5x faster and
at about 49M MACs in 5 ms is memory-bandwidth bound (the 192 KB working set is rewritten once
per tap), so direct convolution cannot do meaningfully better without an algorithmic change
(FFT convolution), which the wet ratio of 20% does not justify today.

## Decision

Adopted in production: the convolution loop and the wet/dry blend in `RoomToneConvolver` now
use `TensorPrimitives`. Numerical caution note: `MultiplyAdd` may use hardware FMA (single
rounding) where the scalar loop rounds twice, so least-significant-bit output differences are
expected and acceptable for a 20% wet reverb blend; tap accumulation order is unchanged.

## Reproduce

```
dotnet run --project src/Trackdub.Benchmarks.Micro -c Release -- \
  --filter "Trackdub.Benchmarks.Micro.RoomToneConvolutionBenchmarks.*" --job short
```
