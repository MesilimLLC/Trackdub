# Media-clip mixing loop SIMD measurement

Date: 2026-11-28
Branch: `feature/runtime-async-measurement`

## Question

`PreviewRangeRenderer` mixes media clips into the preview timeline with a per-frame scalar
loop: fractional source indexing, linear interpolation, per-channel gain, stereo writes.
Media clips span the full render range, so this loop scales with total render duration rather
than speech duration. When source and render sample rates match, the stepping is exactly one
source frame per output frame and the interpolation coefficients are constant across the loop.
How much of the cost is removable in that common case?

## Method

`MediaMixingBenchmarks` in `Trackdub.Benchmarks.Micro` measures 10 seconds of stereo 48 kHz
mixing (960k interleaved samples). Three shapes:

1. `MixProductionSameRate`: production loop shape, matching sample rates.
2. `MixProductionResampled441`: production loop shape, 44.1 kHz into 48 kHz.
3. `MixSameRateTensorPrimitives`: single-pass contiguous stereo AXPY (`TensorPrimitives.MultiplyAdd`)
   for the `frac == 0` case, valid because both arrays are interleaved in the same order.

Measured with `--job short` on the AMD Ryzen 7 5700X3D (AVX2) reference machine, .NET 11.0.0.

## Results

| Shape | Mean | Ratio |
| --- | ---: | ---: |
| Production, same rate | 3222 us | 1.00 |
| Production, 44.1k resampled | 3166 us | 0.98 |
| Same-rate `TensorPrimitives` (`frac == 0`, single pass) | 447 us | 0.14 |

Two conclusions. First, interpolation is not the cost driver: the resampled shape is essentially
identical to the same-rate shape (0.98, within run noise), so the per-frame scalar arithmetic
itself dominates. Second, the same-rate single-pass (`frac == 0`) fast path has about 7.2x
headroom as an upper bound; the general fractional-offset same-rate shape described below
requires two AXPY passes, roughly halving that headroom.

## Production application analysis (not yet implemented)

The fast path is real but constrained. In the same-rate case, `fractionalSourceFrame` is
constant in [0, 1), so the source index advances exactly one frame per output frame and the
interpolation coefficients `(1 - frac) * gain` and `frac * gain` are loop-invariant: the mix
is two contiguous AXPY passes over offset views. However:

- The source is `WavePcm16Samples` with per-frame channel mapping (`MapSourceFrameToMono/Stereo`):
  mono duplication, stereo passthrough, or multichannel downmix. Only the stereo-passthrough
  shape is directly contiguous; mono-to-stereo needs duplication-interleave and multichannel
  needs a downmix matrix pass first.
- The loop tail beyond `samples.FrameCount - 1` clamps to the final frame and must keep scalar
  handling.
- A correct implementation should fast-path only stereo-to-stereo matching-rate mixing (the
  dominant production shape: conformed media mixed to a stereo preview) and fall back to the
  scalar loop otherwise.

Estimated production value: media mixing is one pass over the render range per media clip. The
3.222 ms benchmark mean covers 10 seconds of stereo audio, so a fully covered 10-minute stereo
clip-pass costs about 193 ms (~0.2 s). The total saving is bounded by that ~0.2 s per clip-pass,
which is meaningful but smaller than the WSOLA (20.6x, per-frame all channels) and room-tone
convolution (7.5x, per speech segment) wins in this branch.

## Reproduce

```
dotnet run --project src/Trackdub.Benchmarks.Micro -c Release -- \
  --filter "Trackdub.Benchmarks.Micro.MediaMixingBenchmarks.*" --job short
```
