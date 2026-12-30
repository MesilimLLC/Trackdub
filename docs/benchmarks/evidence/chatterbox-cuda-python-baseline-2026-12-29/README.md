# Chatterbox worker `cuda-python` baseline

**Spike:** [#1006](https://github.com/MesilimLLC/Trackdub/issues/1006)
**Date:** 2026-12-29
**Decision:** Reject a `cuda-python` prototype. No measured non-generation phase reaches the 10% addressable-latency gate.

## Environment

| Item | Value |
| --- | --- |
| GPU | NVIDIA GeForce RTX 5070 (12227 MiB) |
| Driver | 621.47 |
| OS | Windows-11-10.0.26300-SP0 |
| Python | 3.12.13 |
| PyTorch | 2.13.0+cu130 |
| Model | `ResembleAI/chatterbox` at `5bb1f6ee58e50c3b8d408bc82a6d3740c2db6e18` |
| Worker commit | `6ed04cbf41dcc1ca30f944da6006c2ac5d3df859` |
| Provider plan | CUDA, `requirePreferred=true` |

## Method

The clean measurement starts the production `worker.py` as a subprocess and times the JSON-lines protocol. Each voice-prompt group uses a fresh process. Requests rotate across short, typical, and long text fixtures. Audio envelopes are decoded and validated, then discarded.

The default-voice matrix uses 3 warmups and 10 measured requests per fixture. Voice-prompt groups use 2 warmups and 5 measured screening requests per fixture because prompted inference is substantially slower. Cold starts use 5 fresh processes. Phase attribution uses 5 additional requests per text fixture with CUDA synchronization around `model.generate`, `wav.cpu()`, NumPy conversion, and envelope encoding.

This was a shared Windows desktop run, not an isolated benchmark environment. Other GPU processes were present. Percentiles use nearest rank. The baseline does not establish production model licensing or audio-quality approval.

## Cold start

| Phase | n | p50 | p95 | max |
| --- | --- | --- | --- | --- |
| Process start to health | 5 | 311.7 ms | 1.53 s | 1.53 s |
| Load to CUDA | 5 | 71.96 s | 218.12 s | 218.12 s |
| First inference | 5 | 28.18 s | 37.93 s | 37.93 s |

## Warm protocol latency

| Voice | Text | n | p50 | p95 | p50 RTF |
| --- | --- | --- | --- | --- | --- |
| default | short | 10 | 4.49 s | 12.27 s | 3.21x |
| default | typical | 10 | 8.61 s | 12.03 s | 2.69x |
| default | long | 10 | 23.14 s | 47.44 s | 2.97x |
| espeak-short | short | 5 | 4.15 s | 7.54 s | 2.50x |
| espeak-short | typical | 5 | 7.77 s | 8.92 s | 1.95x |
| espeak-short | long | 5 | 16.79 s | 19.60 s | 1.83x |
| espeak-long | short | 5 | 5.61 s | 6.56 s | 3.34x |
| espeak-long | typical | 5 | 9.38 s | 10.76 s | 2.25x |
| espeak-long | long | 5 | 19.68 s | 21.37 s | 1.94x |

RTF is elapsed wall time divided by generated audio duration. Lower is better. Prompted rows are screening samples, not adoption-grade 30-run distributions.

## Phase attribution

| Text | n | Handler p50 | Generate p50 | `wav.cpu()` p50 | Envelope p50 | Other p50 | Peak reserved |
| --- | --- | --- | --- | --- | --- | --- | --- |
| short | 5 | 3.20 s | 3.13 s (97.77%) | 0.004 ms | 0.179 ms | 85.0 ms (2.66%) | 3.19 GiB |
| typical | 5 | 6.64 s | 6.43 s (96.88%) | 0.005 ms | 0.456 ms | 222.1 ms (3.35%) | 3.27 GiB |
| long | 5 | 13.31 s | 12.86 s (96.59%) | 0.005 ms | 1.016 ms | 487.4 ms (3.66%) | 3.43 GiB |

`other` contains PCM conversion, JSON serialization, and protocol writes. It is not all addressable by `cuda-python`, so treating all of it as addressable is conservative. The generated tensor device was: cpu. This explains why the explicit `wav.cpu()` phase is effectively zero.

## Decision

Reject a `cuda-python` prototype. No measured non-generation phase reaches the 10% addressable-latency gate. Model generation accounts for the overwhelming majority of handler time in every fixture. The measured host-transfer, NumPy, and envelope phases are far below the 10% gate. The remaining `other` bucket is also below the gate at the median and includes work that `cuda-python` would not remove.

No prototype was built. The measured data does not support adding a CUDA Python dependency to Trackdub's worker, core, or packaging path. Revisit only with a new profile that identifies a specific operation consuming at least 10% of end-to-end stage latency.

## Reproduce

See the [benchmark harness README](../../../../workers/chatterbox/benchmarks/README.md). From `workers/chatterbox`, the published run used:

```powershell
uv run --locked --extra model python benchmarks/profile_baseline.py `
  --model <chatterbox-snapshot> `
  --output <baseline-output> `
  --cold-runs 5 `
  --warm-runs 10 --warmups 3 `
  --prompt-warm-runs 5 --prompt-warmups 2 `
  --phase-runs 5
```

The raw data includes the model revision, fixture definitions, configuration, all clean samples, phase records, and summaries: [baseline-raw.json](baseline-raw.json) and [baseline-summary.json](baseline-summary.json).
