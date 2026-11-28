# Spectral envelope matching audit

Date: 2026-11-28
Branch: `feature/runtime-async-measurement`

## Question

After the WSOLA (20.6x), room-tone convolution (7.5x), and media-mixing (7.2x headroom,
deferred) measurements, does the spectral matching path have the same kind of scalar-loop
headroom?

## Analysis (static, no benchmark)

The path runs per TTS segment when vocal-stem matching is active:
`SpectralEnvelopeMatcher.TryApply` over `StftProcessor` frames (1024-point FFT, hop 256).
Cost decomposition per segment of length L:

1. FFT/IFFT via MathNet `Fourier.Forward/Inverse`, about L/256 frames x 2 x ~51k flops for a
   1024-point transform. This is the dominant compute and is already library-optimized code.
2. Windowing/copy glue in `StftProcessor.Forward` (1024 scalar multiply + Complex construction
   per frame), transfer-function application (513 complex-scalar products per frame), and
   inverse overlap-add accumulation. These are vectorizable in principle but are O(N) per frame
   versus the FFT's O(N log N), roughly 5-10x smaller share.

Conclusion: the path is FFT-bound, not scalar-glue-bound. There is no WSOLA-style 7-20x win
available from TensorPrimitives here; at best the glue loops offer a small fraction of total
cost. The only large lever would be swapping the managed MathNet FFT for a native or
hardware-tuned FFT (a dependency decision, not a SIMD fix), and the path only runs when a
vocal stem exists, so end-to-end impact is narrow. Not pursued.

## Audit summary across the audio DSP loops

| Hot loop | Headroom | Outcome |
| --- | ---: | --- |
| WSOLA correlation search | 20.6x | merged |
| Room-tone convolution | 7.5x | merged |
| Media mixing (same-rate) | 7.2x | documented, deferred |
| Spectral matching | FFT-bound | not viable via SIMD |
