# SortFormer observed model-slot activity

The normal diarization API still returns dominant-speaker turns, including the existing fragment merge and whole-turn overlap flags. The explicit `DiarizeWithActivityAsync` API returns those turns plus optional raw activity from the same inference invocation. Other adapters default to unavailable (`null`), not silence. SortFormer preserves each contiguous set of slots with posterior at least 0.5, including zero-active-slot spans. Slot indices are model-local and are not stable project identities. Counts are observations capped by the model, not verified true counts.

The time grid is the same approximate duration/frame-count mapping as existing SortFormer turns. Source PTS and audio-offset alignment require separate calibration. No automatic overlap rescue, speaker assignment, transcript acceptance or lip repair consumes these results yet. The existing CUDA worker protocol keeps the default turn-only response; only explicit requests return raw activity. Provider placement and timing require separate runtime evidence.

## Developer placement controls

Pinned streaming SortFormer graph SHA-256 `82b9c735e1cfc6b36b4ff8a994d9a0573e922d0e80a58a8553b2c58f7aff0c00`, actual CPU route; 10-second PCM16 controls with known two-source track support, not human-adjudicated speech activity. All three negative controls (silence, one source, adjacent nonoverlapping sources) produced zero overlap. The duration grid was 126 frames at approximately 79.37 ms.

| Placed overlap | Legacy turn-flag precision | New slot-span precision | New slot-span recall |
| --- | ---: | ---: | ---: |
| 0.5 s | 11.5% | 83.3% | 79.4% |
| 1 s | 18.3% | 75.0% | 47.6% |
| 2 s | 45.8% | 94.1% | 63.5% |
| 4 s | 96.9% | 95.2% | 39.7% |

Legacy flags overextend to dominant turns and show higher recall on these controls, but cannot support precise extraction boundaries. New evidence narrows the intervals at the cost of missed overlap. No thresholds changed or natural holdout data scored. Keep both signals for diagnosis; independent calibration is required before automatic extraction routing.

A second 16-clip development diagnostic used four-second source mixtures padded to 10 seconds (one second leading silence). Maximum observed slots: five two-track mixtures all 2; five three-track mixtures 4, 4, 4, 2, 3; all five four-track mixtures 4; the five-track mixture 4 (model cap). These mixtures use source-track support, not independent human count labels. The observed maximum must never determine requested extraction count by itself; it can both undercount and overcount, and cannot identify a fifth slot.
