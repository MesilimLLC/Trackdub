# WSOLA correlation search SIMD measurement

Date: 2026-11-28
Branch: `feature/runtime-async-measurement`

## Question

The WSOLA phoneme time-stretching path (`Trackdub.Media/Stretch/WsolaPhonemeStretchService.cs`)
searches hundreds of candidate source positions per synthesis frame, evaluating a cross-correlation
dot product for each. At production 48 kHz parameters (window 960, output hop 480, correlation
length 240, search delta 192) that is 385 candidates times 240 multiply-accumulates per frame,
roughly 92k MACs, and it was implemented as a scalar loop with a per-sample bounds check and
double accumulation. How much of that cost is removable?

## Method

`WsolaCorrelationBenchmarks` in `Trackdub.Benchmarks.Micro` measures one frame's correlation
search on a voice-like periodic-plus-noise signal with the production parameters. Four kernels:

1. `SearchScalarProduction`: verbatim copy of the production loop, per-sample bounds checks,
   double accumulation.
2. `SearchScalarFloatNoBoundsCheck`: contiguous spans, float accumulation, no per-sample checks.
3. `SearchVectorManual`: manual `Vector<float>` lanes.
4. `SearchTensorPrimitives`: `TensorPrimitives.Dot` per candidate.

Measured with `--job short` on the AMD Ryzen 7 5700X3D (AVX2) reference machine, .NET 11.0.0.

## Results

| Kernel | Mean | Ratio |
| --- | ---: | ---: |
| Scalar production | 218.8 us | 1.00 |
| Scalar float, no bounds checks | 112.2 us | 0.51 |
| Manual `Vector<float>` | 16.5 us | 0.08 |
| `TensorPrimitives.Dot` | 10.6 us | 0.05 |

Zero managed allocations in every kernel.

The win decomposes into roughly 2x from hoisting the per-sample bounds checks and double
accumulation, then about 10x more from SIMD. `TensorPrimitives.Dot` is the fastest and is already
the repository's established pattern (`SpeakerSimilaritySearch`), so it was adopted rather than a
hand-written vector loop.

## Production impact estimate

At about 100 synthesis frames per second of stretched audio per channel, the correlation search
cost drops from roughly 22 ms to about 1 ms of CPU per second of audio per channel. Regions that
copy through unchanged do not use this path at all. Overlap-add and normalization are small next
to the search (960 MACs versus 92k per frame) and were intentionally left scalar.

## Implementation

`FindBestSourcePosition` now evaluates candidates whose windows are fully in range with
`TensorPrimitives.Dot` over contiguous spans. A clamped scalar fallback remains for any candidate
whose window is not fully in range, but the current parameters keep every production candidate in
range: the first frame skips the search, and `searchMax`/`outStart` are clamped so both windows fit.
The comparison is argmax-only, but the existing WSOLA tests (9 cases) assert only duration and status,
so equivalent alignment is expected rather than proven; the float-versus-double change is accepted as
a directional tradeoff.

## Reproduction

```bash
dotnet run --project src/Trackdub.Benchmarks.Micro -c Release -- \
  --filter "Trackdub.Benchmarks.Micro.WsolaCorrelationBenchmarks.*" --job short
```

The production kernels in the benchmark are copies for measurement; the adopted optimization
lives in `src/Trackdub.Media/Stretch/WsolaPhonemeStretchService.cs`.
