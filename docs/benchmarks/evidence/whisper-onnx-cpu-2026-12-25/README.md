# Whisper ONNX Runtime, Tiny and Medium (CPU)

Portable benchmark reports, `quick` profile: one cold run and three warm runs per clip, one benchmark at a time.
Ryzen 7 5700X3D, Windows 11, built in Release for `net11.0` from core commit `9d33e5a4`, the same build and
clips as [`whisper-genai-cpu-2026-12-25`](../whisper-genai-cpu-2026-12-25/README.md).

These replace the ONNX Runtime CPU rows from `portable-cpu-2026-12-24`, which were built before commit
`56968bad` changed how that engine turns tokens into text. All six word and character error rates are the same
as before. The model files are the same too (`artifactSha256` in each report).

**Treat the timings as rough.** The machine was busy with other work, so they are not comparable with the
GenAI rows.

| Model, clip | CPU load before the run | Warm runs, fastest to slowest |
|---|---|---|
| Tiny, English 6 s | 57% | 0.70 s to 1.02 s |
| Tiny, Spanish 24 s | 35% | 3.4 s to 3.7 s |
| Tiny, Spanish 101 s | 55% | 16.2 s to 30.8 s |
| Medium, English 6 s | 34% | 12.0 s to 12.3 s |
| Medium, Spanish 24 s | 32% | 75.6 s to 85.8 s |
| Medium, Spanish 101 s | 73% | 272 s to 360 s |

On the Tiny 101 s clip the earlier run had a warm median of 15.7 s, against 24.7 s here.

## Re-check on the current token decoder

Commit `de503bda` changed which token settings the engine reads, after the build above. The reports in
`recheck/` repeat all six measurements on `62a11b53`, which includes it. All six transcripts and error
rates are identical. The machine was busier (CPU load before a run 50% to 87%) and most runs were slower,
so the catalog keeps the timings in `raw/`.

The evaluation set is small: one 16-word English clip and one Spanish recording. Base, Small and Large-v3
have no ONNX Runtime figures.
