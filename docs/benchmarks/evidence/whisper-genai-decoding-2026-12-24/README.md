# Whisper GenAI decoding comparison (CPU)

Portable benchmark kit reports, `smoke` mode: one cold run per clip, no warm runs. Ryzen 7 5700X3D, Windows 11.

| Folder | Decoding | Models |
|---|---|---|
| `beam5-penalty1.2/` | 5 beams, repetition penalty 1.2 (hard-coded in the engine) | Base, Small, Large-v3 |
| `model-config/` | each model's `genai_config.json` (core PR 857) | Tiny, Base, Small, Medium, Large-v3 |

Tiny and Medium reports for the 5-beam decoding are in [`../portable-cpu-2026-12-24/`](../portable-cpu-2026-12-24/).

Caveats:

- `gitRevision` reads `61479100` in both folders. The `model-config/` runs used uncommitted PR 857 changes on top of that
  commit, so tell the two sets apart by `hardwareRuntime.bootstrapDetail`, not by revision.
- Cold-start times swung widely between runs. Do not quote them as settled speed figures.
- The evaluation set is small: one 16-word English clip and one Spanish video (a 24.5 s excerpt and the full 101 s).

## Catalog data

`src/Trackdub.Inference/Runtime/ModelManifest/asr-model-evidence.json` is generated from these reports and the other
committed Whisper reports:

```
python tools/model-evidence/generate_asr_evidence.py
```

When the shipped decoding changes, update `CURRENT_DECODING` in that script and regenerate. `AsrModelEvidenceTests`
fails until the current profile matches the engine.
