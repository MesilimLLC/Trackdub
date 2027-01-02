# Face-tracked pan: replace mix-RMS pan with reviewed-track pan

Pitch / plan, written 2027-01-01. Dependency status per Michael, PR mapping
for MesilimLLC/Trackdub:

| Plan | PR | Status |
|---|---|---|
| 000 prerequisite (reviewed overlap rescue, face model catalog) | #1042 | Merged 2026-12-31 |
| 001 selectable Metrika Small | #1045 | Merged 2026-12-31, via #1042 |
| 002 shot-local track proposals | #1053 | Merged 2027-01-01 |
| 002 stacked extension, target frame sampling | #1056 | Merged 2027-01-01 |
| 003 multi-shot semantic orchestration | #1075 | Open, done, not landed |
| 004 CLI/Avalonia review and qualification | none | Not started; gated prerequisites merged (Trackdub-gated #273 SAM3 tracker, #286 reviewed face/overlap tools) |

This plan slots after #1075 lands and does not block on 004.

## The pitch in one paragraph

Trackdub already restores pan, badly: `ResolveClipPanGainsAsync` in
`PreviewRangeRenderer` computes one static pan per clip from L/R RMS of the
full original mix over a 0.2 s window at the clip's center. That signal is
contaminated by music and effects, cannot move within a line, and says
nothing about where the speaker is. The Metrika work produces exactly the
clean signal this needs: a reviewed, shot-local face track for the speaker,
with real PTS. Pan the dubbed voice to where the reviewed face is, bounded
and smoothed, center when there is no reviewed target. It is a small
consumer of infrastructure already built, it degrades to today's behavior,
and it is the kind of detail that makes a dub feel produced instead of
generated. It also unblocks the acoustic matching overhaul, which wants
shot identity and speaker association at mix time.

## Why now, and why not wait for 004

- 003 done means reviewed targets across shots exist as data. Pan consumes
  published tracks and associations; it does not need the Avalonia review
  surface to function, only to be convenient. Waiting for 004 couples a
  small audio feature to the largest remaining UI/qualification plan.
- Qualification in 004 decides the default detector. Pan is detector-
  agnostic: it reads whichever reviewed track 001-003 published. If 004
  later changes the default from BlazeFace to Metrika Small, pan inherits
  better tracks for free.
- The one real dependency is 003 landing on main. Building pan on an
  unlanded branch stacks two reviews and makes both harder to land. Land
  003 first, then pan is a clean, reviewable diff against main.

STOP condition for starting: #1075 not merged to main. Do the fixture work (Phase 0)
in the meantime; it needs no code from 003.

## Current state, verified on main 7ed12a3

- `RestoreOriginalPan` toggle, default off, in `MixPlan` and project mix
  settings. Off means constant-power center for every clip.
- On means: per clip, read 0.2 s of original mix centered on the clip,
  L/R RMS, balance = (R-L)/(R+L), constant-power gains, cached per segment.
  One value for the whole clip, applied in `MixTakeIntoOutput` as fixed
  left/right multipliers.
- Failures and silence fall back to center, silently. No receipt records
  what pan a clip got or why.
- `MixSpeechClip` carries no speaker id and no shot id. The renderer cannot
  know whose face to follow until that plumbing exists. Domain has
  `TranscriptSegment.SpeakerId` and the VisualTracking types
  (`VisualTrack.ShotId`, reviewed associations); they are dropped before
  the mix plan.

## Weak spots inherited from landed work (reviewed 2027-01-01)

Full review: `metrika-weak-spots-before-pan-acoustic.md`. The ones this
plan must absorb:

- Nothing reaches the mix plan: `MixSpeechClip` has no speaker id, shot
  id, or track reference. Phase 1 plumbing is the shared prerequisite for
  this plan and acoustic matching; carry speaker id, shot id, and the
  binding/activity resolution outcome, not just a track id.
- Track sampling density is a caller policy (`SampleFps` or target-count
  per shot, #1056), not a pan-grade guarantee. Sparse tracks are no-track
  for pan purposes; the density floor is decided in Phase 0 and recorded
  in the receipt.
- No track quality signal beyond per-observation confidence, and 004
  qualification has not run. Fixture with default-detector (BlazeFace)
  tracks, record detector provider version in the pan receipt, and
  re-measure smoothing with real tracks before any default flip.
- Binding and activity can disagree (Confirmed binding, OffScreen or
  Uncertain activity). One resolution rule, owned in Domain, shared with
  acoustic pooling: pan only on Confirmed + Visible; Uncertain centers;
  Overlap pans by track. Consumers do not improvise their own rule.
- #1075's `MultiShotTargetValidator` is a batch-separation contract
  (1-64 targets, unique shots, non-overlapping). It is not the mix-time
  gate; dialogue overlaps and clip counts exceed it. Reuse per-target
  validation (`SelectReviewedTarget` shape) instead.
- Four PRs in this sequence report targeted suites green, full solution
  not green on the workstation, macOS/Linux FFmpeg unclaimed. Record one
  clean full-suite run (CI counts) before Phase 2 renderer work so pan
  regressions are distinguishable from baseline noise.
- #1056 deferred an end-to-end fake decoder/detector harness for
  `ProposeVisualTracksAsync`. Phase 1 builds that harness shape rather
  than mocking around it.
- Separation has receipts; mixing has none. Phase 2 designs one mix
  receipt shape covering pan and acoustic outcomes together.

## Design

### Signal chain

1. `MixPlanBuilder` resolves, per speech clip, the reviewed face track for
   the clip's speaker in the clip's shot, using 003's published association.
   No reviewed association, no track: clip is marked pan-source = none.
   Never infer from an unreviewed proposal, never pick a face by size or
   confidence. The Metrika plans' core rule carries over unchanged: a
   detection is a proposal, not identity.
2. The mix plan carries a pan curve per clip: timestamped balance values on
   the conditioning grid, or the track reference plus mapping parameters
   and the renderer derives the curve. Prefer carrying the derived curve:
   the plan is the receipt, renders are reproducible, and the renderer
   stays dumb. Curve values are balance in [-1, 1] before bounding.
3. Renderer interpolates the curve per sample (linear between grid points
   is fine at grid rates), applies bounded constant-power gains in
   `MixTakeIntoOutput`. Mono output ignores pan, as today.

### Mapping, the part that decides whether it sounds good

- Screen x of face center, normalized to [-1, 1], maps to balance through
  a soft curve, not linearly to the edges: balance = tanh(k*x) style
  compression, hard-bounded to ±0.35 to start. Full-range face following
  sounds like a demo. The bound is a fixture-tuned constant, swept in
  Phase 0, not a guess shipped as truth.
- Smoothing: one-pole low-pass on the balance curve, time constant swept
  around 250-400 ms. Track jitter must not become audible wobble; a face
  crossing frame should still read as movement.
- Occlusion and track gaps: hold last balance for gaps up to ~0.5 s, then
  ease to center. Never snap.
- Shot cuts: curve is shot-local by construction. At a cut, ramp from the
  previous clip's final balance to the new shot's initial balance over
  ~100 ms at clip start, or start at the new value if the gap between
  clips is long. Film sound cuts; it does not glide across edits, but a
  100 ms ramp avoids a click of spatial discontinuity mid-line.
- Off-screen speaker, voiceover, narration, reaction shot: no reviewed
  speaking target means center. This is the common case in dialogue
  coverage and it must be boring and correct.
- Overlapping dialogue: each clip pans by its own track independently.
  Two voices at different positions is a feature; the bound keeps it sane.
- Face size: not used for pan. Reserved as an optional distance cue for
  the acoustic matching overhaul (wet level), where it belongs.

### Fallback hierarchy

1. Reviewed face track: face pan.
2. No track, `RestoreOriginalPan` on: today's mix-RMS pan, unchanged.
3. Otherwise: center.

Every clip records pan source and curve summary (min/max/mean balance) in
the render receipt. Silent fallback is the bug pattern the acoustic-matching review
already flagged; do not repeat it here.

### Toggle semantics

Keep one user-facing control. `RestoreOriginalPan` on means "place voices
where they were," with face track preferred over mix-RMS automatically.
Renaming the setting is optional; changing its meaning silently is not.
Document the hierarchy where the toggle lives. Default stays off until
fixtures say otherwise; flipping the default is a Phase 3 decision with
evidence, not a launch assumption.

## Phases

### Phase 0: Fixtures and mapping sweep (can start before 003 lands)

Effort: S to M. Depends on: nothing.

- Fixture scenes, using default-detector tracks where real tracks are
  used at all (Small is unscored, 004 qualification pending; do not
  fixture against assumed Metrika quality): dialogue two-shot with speakers left/right, single
  speaker crossing frame, off-screen line over reaction shot, voiceover,
  loud-score scene where mix-RMS pan demonstrably fails. Source, stems,
  dubbed takes, and hand-authored face tracks are enough; real Metrika
  tracks replace hand-authored ones after #1075 lands.
- Render A/B: center vs mix-RMS vs face pan at several bounds
  (±0.25 / ±0.35 / ±0.5) and smoothing constants. Listening notes decide;
  metrics (balance curve variance, max slew rate) guard against wobble.
- Deliverable: chosen bound, curve shape, smoothing constant, and the
  minimum observation-density floor below which a track is no-track for
  pan, with the evidence recorded. These numbers are inputs to Phase 2,
  not defaults invented during it.

### Phase 1: Plumbing (after #1075 lands)

Effort: M. Depends on: #1075 merged to main.

- `SpeakerId`, shot id, and binding/activity resolution outcome into
  `MixSpeechClip` via `MixPlanBuilder`. This plumbing is shared with the
  acoustic-matching overhaul's pooling keys; build it once, here.
- The binding/activity resolution rule in Domain (Confirmed + Visible
  pans; Uncertain centers; Overlap pans by track), shared with acoustic
  pooling. Per-target validation only; #1075's batch validator is not
  reused as the mix-time gate.
- End-to-end fake decoder/detector harness (the #1056 deferral) for
  association resolution tests.
- Association resolution: clip -> reviewed track, with explicit
  no-association outcome. Unit tests for ambiguous, missing, and
  stale-association cases; stale means recipe/digest mismatch per 003's
  review binding, treated as no track.
- Pan curve derivation in Application (not Media): mapping, bounding,
  smoothing, gap handling, all pure and unit-testable against fixture
  tracks. Renderer receives curves, not tracks.

### Phase 2: Renderer

Effort: S to M. Depends on: Phase 1.

- Per-sample interpolated constant-power gains in `MixTakeIntoOutput`.
  Vectorize or precompute gain ramps per grid interval; do not regress
  the media-mixing performance work. Benchmark against the existing
  mixing benchmarks.
- Fallback hierarchy and per-clip pan receipts in render result and
  export receipt. One mix receipt shape covering pan and acoustic
  outcomes, designed here so acoustic matching reuses it. Receipt
  includes detector provider version and track observation density.
- Prerequisite: one clean full-suite run recorded (CI counts) before
  renderer changes, given the sequence's baseline-failure history.
- Tests: curve interpolation exactness, bound enforcement, gap hold and
  ease-to-center, cut ramp, mono ignores pan, no-track fallback order,
  polish/pan independence (pan works with acoustic matching off and vice
  versa), preview/export agreement.

### Phase 3: Calibration and default decision

Effort: S. Depends on: Phases 0-2, real tracks from landed #1075.

- Re-run fixtures with real Metrika tracks instead of hand-authored ones.
  Detector jitter is the thing Phase 0 could not measure; if real tracks
  wobble, smoothing constant moves, bound does not.
- Decide default on/off from listening evidence. If on, existing projects
  keep their saved setting; only new projects get the new default.
- Docs: mapping, bounds, fallback hierarchy, and the rule that unreviewed
  proposals never pan a voice.

## Non-goals

- Surround placement. Stereo balance only, matching the renderer contract.
- Distance simulation (level, EQ, reverb by face size). That is the
  acoustic matching overhaul; this plan hands it shot identity and stops.
- Automatic speaker identification. Association comes from review, per
  the Metrika plans. Pan never guesses who is speaking.
- Lip-sync or timing changes. Pan follows picture time; dubbed audio
  timing is untouched.

## Risks

- **Wrong association, wrong position.** A mis-reviewed track pans the
  voice to the wrong person, more noticeable than center. Bounded pan
  caps the damage; receipts make it diagnosable; review is the control.
- **Track jitter at grid rate.** Mitigated by smoothing, measured in
  Phase 3 with real tracks before any default flip.
- **#1075 landing slips.** Phase 0 proceeds regardless; Phases 1-2 wait.
  Do not stack on the unlanded branch to save a week and cost a review.
- **004 changes track quality.** Pan inherits it. If qualification
  rejects Metrika Small, BlazeFace tracks still pan; the feature does
  not depend on the qualification outcome.

## Definition of done

- A dubbed line follows its reviewed speaker's screen position, bounded
  and smoothed, and centers itself when there is no reviewed target.
- Mix-RMS pan is fallback only, and every clip's receipt says which
  source panned it.
- Fixture evidence, with real tracks, backs the bound, smoothing, and
  default. No constant in the chain is unmeasured.
- The acoustic matching overhaul can start: shot identity and speaker
  association reach the mix plan.
