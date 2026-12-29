# Quality corpus r9: translation and controlled separation

Private evidence was produced on 2026-12-28 for the Trackdub quality corpus v1 dev workstream.
The locked holdout was not read or evaluated and the proposed dev split remains unfrozen.

## Status

| Workstream | Runtime/evidence status | Quality status | Scope |
| --- | --- | --- | --- |
| Translation-only, OPUS en→es / es→en | `SmokeOnly` on Windows CPU | **Unscored** | Nine human-confirmed source transcripts, AI-authored draft references with zero bilingual reviewers |
| ASR-to-translation, Whisper base → OPUS | `SmokeOnly` on Windows CPU | **Unscored** | Nine dev clips; ASR output is pinned separately from translation-only input |
| Controlled separation, Spleeter | `Preliminary` on one quick Windows CPU control | **Provisional objective diagnostic** | 62 new synthetic/procedural dev controls plus six unchanged legacy smoke anchors |

No result in this package is a gold-quality qualification. Translation chrF values are diagnostics
against AI-authored draft references. Separation metrics use deterministic isolated stems and are
not evidence for natural mixtures.

## Frozen private contracts

| Artifact | SHA-256 |
| --- | --- |
| Translation evalset r2, translation-only | `81b9ea223453d10635669f2ee6390dc7dd972ff79e184b8268187189ae1d2604` |
| Translation evalset r2, ASR-to-translation | `89c8db330c80973fe11ce308b04a71cbdc2a61bc93c69772db1ca669f285bd44` |
| Translation rubric, uncalibrated | `d8488e65740a28aaa867fc74477443ecd9113fda148a75f8059bab278cde89b5` |
| Separation evalset | `c59e3875d0675c3f32e738ab870e14ba0ee9fb7894346c4d08acd1b363848e5f` |
| Separation rubric, uncalibrated | `5394ea7ac3119a46096ffb9fb742eaa4c7a7df22cc1bb46fa29cf3303d0b3a07` |
| Separation corpus manifest | `8042feb22ad02b6acbc1a6ec2e12205c39ff2e13d9b1df6ca4d44804aac908b2` |
| Spleeter separation-eval report | `309c9d9aad32d094fd1209bec72fb6df78cd51b46650f00dfae7b07b1a156c39` |
| Private r9 bundle | `c5a4f856e8eb908f53b88f1a1f4f8d1e6bf11ad74870cf7c7c00f37fce604cb4` |
| Final private freeze/status manifest | `9704faf87932bab4e508e46ad3c5bad8ae61efb86633e53972838472c7f6b532` |

The private bundle and canonical annotations/evalsets/rubrics are in the private
`benchmark-fixtures` Azure container under
`review/v1/translation-separation-r9/c5a4f856e8eb908f53b88f1a1f4f8d1e6bf11ad74870cf7c7c00f37fce604cb4/`.
All 99 uploaded artifacts used `If-None-Match: *` and were read back with matching SHA-256.
The private bundle contains media/transcripts and must not be copied into a public repository.

## Diagnostics

- Translation-only chrF range: 62.76–82.93 (median 77.99), all `Unscored`.
- ASR-to-translation chrF range: 52.51–82.93 (median 65.65), all `Unscored`.
- COMET remains `null`; semantic quality requires independent bilingual review.
- Spleeter passed the reconstruction gate on all 68 controlled clips. On the 62 new dev controls,
  median SI-SDR improvement was 3.38 dB (mean 4.26 dB), median speech-target correlation was 0.981,
  and median STOI was 0.979. STOI deltas were mixed and are not a natural-domain intelligibility claim.
- The canonical [compatibility matrix](compatibility-matrix.md) keeps runtime qualification separate
  from quality. Public raw reports under `raw/r9-*.json` have transcript/translation output text removed.

## Remaining blockers

- Independent bilingual review of all nine draft translation references and candidate semantic ratings.
- Human timing/second-reviewer/adjudication for the nine confirmed dev source transcripts; the
  `gold-transcript` input contract does not make those source drafts gold.
- Russian dev review, native review of Mandarin/Korean/Dutch candidates, and all proposed dev-side
  candidate adjudication. Locked holdout adjudication remains independent.
- Natural separation fixtures with isolated stems and subjective listening review; rubric calibration
  and source-group-isolated final split approval.
- No holdout candidate evaluation or holdout-based threshold calibration is permitted.