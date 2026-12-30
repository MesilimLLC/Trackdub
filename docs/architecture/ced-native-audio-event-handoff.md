# Native CED audio-event proposals in semantic handoff

The optional CED Small route runs the exact model graph (pinned model card, model weights, config and license in the bundled catalog) directly through the existing CPU ONNX session pool. It does not use Python, remote model code, or the upstream GPL repository. The caller supplies normalized 16 kHz mono floating-point PCM and the original source fingerprint. The adapter snapshots/hashes the input, retains all 527 independent scores including disambiguated duplicate names, rejects invalid graph dimensions/non-finite samples and returns the complete 3-second/1-second-hop window grid. A bounded 0.1 amplitude allowance preserves legitimate resampler overshoot without altering the hashed audio. No implicit model installation or stage selection.

The developer proposal policy applies fixed hysteresis to selected sound classes. Scores are not calibrated probabilities; missing/low scores do not prove absence, and speech/music are independent. First/last unobserved center cells remain unscored. No automatic negative anchors, speaker identity, or hard boundaries. Long inputs must be partitioned explicitly, with source-clock and overlap handling.

SDK:
- `TrackdubSession.AudioEvents.TagAsync` returns source and derivative-bound candidate evidence.
- `TrackdubSession.SemanticPrompts.PlanFromAudioEvents` combines a matching, exactly aligned audio derivative with Florence's decoded source-frame proposals.
- `DescribeFromAudioEvents` can use a generic positive speech proposal plus selected crop caption. The generated words "person speaking" normalize speech, never infer that a specific person is audible.
- Existing `StageReviewedAsync` still requires a reviewed speaker/track association, verified frame lease and full requested interval coverage. A mismatched or unscored range cannot select target-specific text.

Temporal anchors are **not** passed to product SAM-Audio by this change. Native StemSeparationPrompt currently accepts text/video only; anchor tensor wiring, author/native parity, quality calibration and optional automatic CLI/Avalonia workflow are separate follow-ups.

## Evidence
The native standalone CPU test used 81 sliding windows across 3 developer clips: model 22.8 MB, approximately 135 MiB peak process RAM, 29–36 ms average per 3-second window. Independent control set: 113 window runs across 6 speech/noise-or-music mixtures and four component controls. Quiet music is missed as speech becomes stronger; do not suppress original media based on absence of a tag. Official SAM-Audio processor accepted four coarse candidate text+positive spans, not a quality claim. Author separation A/B did not complete: first run completed inference but failed on CUDA tensor-to-NumPy copy, second exited during model load without a scored result; retain as unverified. No holdout data used. Both selected model families remain optional, native Florence runtime integration is a follow-up to the catalog pin.

MIT and Apache model notices are separate from the CC BY-SA ontology. See [CED notice](../legal/THIRD_PARTY_NOTICES.md) and [complete Apache text](../legal/CED-APACHE-2.0.txt).
