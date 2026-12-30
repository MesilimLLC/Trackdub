# SAM-Audio temporal anchors (experimental)

Temporal prompt spans are **optional**, half-open ranges on the exact mono
48 kHz input clock. They supplement text and video; they do not authenticate
a speaker or authorize lip repair. The target and native residual remain
separate from the original ambience bed.

## Model and runtime

Meta SAM-Audio author source revision `bb4c6999d2677c7402360e426afc01ddfad6dce0`
already trains a temporal embedding. The existing Small and Small TV ONNX
graphs include this embedding but hardcode the null anchor. The reproducible
local graph transformation in `scripts/sam-audio-anchors/patch_anchors.py`
exposes only the two int64 inputs `anchor_ids [B,A]` and
`anchor_alignment [B,T]`; the latter stores indices into the former.
IDs 0/1/2/3 mean null/include/exclude/pad. Every 40 ms codec frame is aligned
using ceil(sample/1920) for both half-open endpoints. Each 30-second window
(including its 5-second overlap) clips the original source-audio spans
independently. Absent anchors supply the exact old null/pad default.
Old graphs reject explicit temporal prompts; Vulkan rejects all custom
conditioning. The worker protocol carries the same immutable anchor request.
No commercial distribution or model catalog revision is changed here.

| Variant | Existing graph SHA-256 | Derived experimental graph SHA-256 |
|---|---|---|
| Small | 2295a3a618e52474374501d3f801702074b7c95143b38fc5a10970b470b4b170 | 2232ab0c7c0524911195ea3b4685bfc9e8722e824d9ef1decfa324c858677495 |
| Small TV | a619572c0aab763de0bf556ecaab1df97cbfaadf4293c54f44e60ffb747d1f5f | 4c3344870902ecb0600b938a32e72b53df7bc2a7d1c9916bc10fa97360683539 |

The external data SHA-256 remains exactly 4007801ebf897540d2e7cf726a026dbde301b012179fc67d0cfbf7c6927629fa (Small) and
9d07d9864faf710dcafdeea47f386f277e137acab98e4d2044e75417f5d4beaf (TV).
Do not mutate an installed model directory or bypass model governance.

Local checks: ONNX checker and reverse-edit byte equality passed for both
graphs. The extracted learned anchor branch had zero max absolute unanchored
delta for 8, 25, 37, 73 frames per variant. Positive/negative conditioning changed
that branch and padding contributed exactly zero. Small TV full DiT CPU validation subsequently returned bit-exact unanchored
velocity at T=8 and T=25 (max absolute delta 0); anchored velocity L2 changes
0.009835 and 0.019938 respectively. Small full DiT and waveform parity remain
unverified because the available virtual RAM was below the guarded minimum
of 6 GiB. This is **not** waveform
quality qualification; the remaining tests need safe RAM headroom. Do not
ship the derived graph until these and stage quality ablations pass.
The three scripts accept paths to already acquired authorized artifacts;
they do not download or upload weights.

Post-merge C# validation: application 1678 passed; ONNX inference 2543 passed
and 66 optional tests skipped across both TFMs; CLI parsing 34 passed.
Release CLI build: zero warnings and errors.

## Automatic input planning

`SemanticTemporalAnchorPlanner.Plan` intersects source-clock speech evidence,
stable speaker turns and reviewed visual-map activity. Visible/overlap
activity needs an unambiguous confirmed binding; offscreen activity can use
audio evidence. Uncertain spans, competing identity, missing coverage and
silence are left null rather than converted to negative anchors.
Explicit include/exclude spans have strict bounds and disjointness validation.
The prompt stores the audio derivative SHA-256 and post-resample sample count;
the engine checks both and the resume identity includes the spans and map
revision. The visual staging overload retains the verified frame lease and
requires the same map revision and audio time origin.

`PlanFromAudioClock` accepts existing VAD/ASR `SpeechRegion` records and
persistent `SpeakerTurn` records with confidence >= .8, converts using the
original stream rational PTS clock, and rounds inward. It requires an
explicit verified audio/source mapping: do not infer the start offset from
container duration, nominal video frame rate, or filename. CED positive
event intervals can feed the source-clock planner after their clock mapping
is verified. Florence captions and SAM3 masks remain separate visual
conditioning; neither proves a speaker is talking.

Example CLI once an anchor-capable pinned graph is available:

```text
trackdub run-stage --project demo.trackdub --stage separation --model sam-audio-small-tv-onnx --anchor-evidence verified-evidence.json
```

The evidence document is the camelCase serialized
`SemanticAnchorAudioClockEvidence`. It must contain the exact current map
revision and source key, project speaker ID, the source interval covered by
the separation audio, source-audio SHA-256, resampled sample count, SHA-256s
of the verified diarization and speech evidence, and turns and speech
regions expressed in seconds relative to this same audio origin. The input
producer is responsible for verifying actual evidence bytes and aligning the
different artifact clocks; CLI validates revision/media/speaker before
planning. Empty automatic anchors stop this explicit targeted request.
The desktop can call the same planner / visual lease API; UI timeline editing
and extraction/export integration are follow-up work, not claimed here.

## Qualification

Run the full graph harness once RAM headroom permits, then compare unanchored
and anchored stems on clean known mixtures and source-group-isolated dev
clips with identical seed, text, mask, audio and windowing. Record SI-SDR
improvement, target leakage, ASR WER, audible artifacts, time/VRAM/RAM, and
failed/missing spans independently. Keep holdout locked until the policy is
frozen. No model is promoted based on the subgraph or synthetic velocity alone.
