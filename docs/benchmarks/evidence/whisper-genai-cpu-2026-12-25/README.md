# Whisper GenAI, all five sizes (CPU)

Portable benchmark reports, `quick` profile: one cold run and three warm runs per clip, one benchmark at a time.
Ryzen 7 5700X3D, Windows 11, built in Release for `net11.0` from core commit `9d33e5a4`.

| Models | Decoding the engine used |
|---|---|
| Tiny, Base | 5 beams, repetition penalty 1.2 |
| Small, Medium, Large-v3 | each model's `genai_config.json` defaults |

Clips are the English 6 s clip and the Spanish video (24.5 s excerpt and the full 101 s), identified by the
`sha256` in each report.

- No report records a repetition-loop retry, or a shortened or discarded chunk, so the later change to
  that handling (`a04e8d82`) was not exercised.
- Within a set of three, the slowest warm run is at most 12% longer than the fastest (Tiny, English clip:
  1.00 s to 1.11 s). Cold times include the first load of the model and are longer, up to 181 s for Large-v3;
  do not quote them as transcription speed.
- The machine was in ordinary desktop use. CPU load before a run was 22% to 48%.
- The evaluation set is small: one 16-word English clip and one Spanish recording.

These rows replace the earlier CPU rows for the same model, clip and decoding in
`src/Trackdub.Inference/Runtime/ModelManifest/asr-model-evidence.json`. The earlier reports stay, because the
catalog still cites them for the decodings that are not in use and for provider results.

The ONNX Runtime Whisper rows were measured separately, on the same build:
[`whisper-onnx-cpu-2026-12-25`](../whisper-onnx-cpu-2026-12-25/README.md).
