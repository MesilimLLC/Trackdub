# Falcon native visual overlap rescue (developer qualification)

Falcon small is an explicit, visual-target-conditioned overlap candidate, not a
blind source-count separator. It requires a matching runnable runtime plan and
hash-pinned, timestamped 96x96 grayscale mouth crops for each target; missing
tracks skip that target. The shared speech/visual identity remains external to
this adapter. Extraction success does not authorize lip repair or transcript
replacement. No manifest entry, automatic selection, model mirror or release
availability is enabled by this change.

## Reproducible graph contract

- Source: https://github.com/JusperLee/Falcon (pinned local source revision
  `398f92215b13476e5a11c9dd583dd6f8b32483b5`; verify upstream identity before redistribution).
- Model: https://huggingface.co/JusperLee/Falcon, revision `e50af93425c65dfabf15a7f6ea62991c5b632838`, checkpoint SHA-256
  `a1888b5a3484a38a68c42d1a0e73334b1f2e7924c6e6444b2cfdd27becce928c`.
- Developer-only export via `python scripts/export-falcon-overlap-rescue.py --source <checkout> --weights <falcon.pt> --output <new-dir>`.
  It checks source revision, tracked cleanliness, checkpoint hash, original versus equivalent real-valued DFT parity and ONNX graph validity. Fixed windows only, no learned changes.
- ONNX SHA-256 `b551eb7dc8ee3356a6d8ae66b98277c0dd0129e3a04a78caaa764b5e99f9d31e`, 49,906,578 bytes; independently reproduced from the checked-in exporter.
- Float32 inputs `mix [1,32000]` at 16 kHz, `mouth [1,1,50,88,88]` at 25 fps, output `target [1,32000]`. Mouth center crop 4:92, then `(pixel/255 - .421)/.165`. No mixture peak normalization. One-second overlap and weighted blending preserve output length; final padded audio is trimmed. Multiwindow quality still needs independent measurement.

## Dec 29 2026 local RTX 5070 observations

Four fixed-window controls (three synthetic numerical controls, one developer
controlled mixture with a measured mouth track; not independent human gold):

| Runtime | Maximum relative RMS vs original | Warm time per 2 s | Profile scope |
|---|---:|---:|---|
| Patched PyTorch CPU | 0.000142% | Not measured | Numerical transform equivalence |
| ORT 1.30 CPU | 0.01684% | 0.55-0.82 s | 13,688 CPU events |
| ORT 1.30 CUDA | 0.462% | 0.225-0.463 s | 12,736 CUDA events |

Direct graph profiling is not native worker profiling. No VRAM peak measured for
this Falcon graph. No claim of natural-scene accuracy or commercial rights from
license tags alone. Check upstream actual weights/dependencies and notice
obligations before mirror publication. Compare longer windows, occlusions,
ambiguous targets, ASR accuracy and source leakage on independent fixtures.

A separate CPU ONNX diagnostic reproduced the native adapter's one-second
crossfade on four 4-second developer mixtures (eight valid target crops; other
targets unavailable). SI-SDR improvements versus the mixture, compared with the
previous PyTorch CUDA fixed-block output:

| Mixed source count | Valid targets | Crossfade CPU ONNX (dB) | Prior PyTorch (dB) |
|---|---:|---:|---:|
| 2 | 1 | +10.09 | +10.75 |
| 3 | 2 | +8.31 | +8.23 |
| 4 | 2 | +7.50 | +7.37 |
| 5 | 3 | +4.54 | +4.51 |

This is an algorithm-level diagnostic with source-derived tracks, not a native
worker trace, real crowd benchmark, or human-adjudicated source reference. CPU
native adapter tests passed all ten cases with real Libri3Mix, MossFormer2 and
Falcon model files, including visible extraction and explicit offscreen skip.

The rebuilt stock ORT CUDA worker passed the Falcon-specific real native
integration test on RTX 5070 with a 6144 MiB session budget, requiring selected
provider CUDA and a non-silent visible output while the absent offscreen output
was skipped. The MossFormer2 theory case was deliberately not configured during
that isolated GPU test. Release Composition (both TFMs) and win-x64 worker
builds passed with locked restore and warnings-as-errors (zero each).
