# Acoustic matching post-processing overhaul

Written 2027-01-01 against Trackdub main `7ed12a3`. Every claim about current
behavior below was re-verified against source before writing; file references
are the evidence, not memory.

## Precondition

Face-tracked pan has landed before this work starts. That means:

- Reviewed shot-local face tracks (Metrika plan 002 output) are published and
  readable at mix time.
- `PreviewRangeRenderer` pans each dubbed clip by a time-varying curve derived
  from the reviewed target track, bounded, smoothed, center fallback.
- The mix-RMS pan in `ResolveClipPanGainsAsync` is either removed or demoted
  to fallback-when-no-track. This plan assumes it is no longer the primary
  signal and does not re-litigate pan. It only consumes two things pan leaves
  behind: the reviewed track (speaker position and face size over time) and
  the shot boundaries.

If face-tracked pan has not landed, STOP. Phase 3 depends on shot identity at
mix time, and doing this work first would build pooling keys that pan then has
to retrofit.

## Current state, verified

One toggle, `ApplyTimbrePolish` (default on, `MixPlan.cs:31`), gates two
effects in `PreviewRangeRenderer.RenderAsync`, applied per speech clip in this
order: spectral envelope match, then room-tone convolution, then pan, then
mix. The same renderer serves preview (`PreviewMixWorkflow`) and export
(`ExportStageHandler`), so preview and export agree. That part is good and
must stay true.

### Spectral envelope matching

`SpectralEnvelopeMatcher.TryApply` + `SpectralEnvelopeAnalyzer`:

- Reference: the accepted vocal stem (`MixPlan.VocalStemRelativePath`, set in
  `MixPlanBuilder` from `GetLatestAcceptedVocalStem`), read over the clip's
  own segment window only.
- Envelope: per-frame log magnitude, cepstral smoothing at lifter order 32,
  averaged over voiced frames (time-domain RMS gate 0.001 absolute).
- Transfer: ref/tts per bin, clamped to ±12 dB (`MaxGainDb = 12f`).
- Wet: 0.25 to 0.78, scaled UP with log-spectral distance between the two
  envelopes (LSD 0.3 to 2.5), capped down when reference voiced ratio < 0.25.
- STFT: 1024-point FFT, hop 256, Hann, center-padded. Sample-rate agnostic
  constants: at 16 kHz the window is 64 ms, at 48 kHz 21 ms. The lifter and
  window were presumably tuned at one rate and silently mean different things
  at the other.
- No loudness/RMS compensation after shaping. No pooling across segments,
  speakers, or scenes. `MixSpeechClip` carries no speaker id, so the renderer
  cannot pool even if it wanted to; `TranscriptSegment.SpeakerId` exists in
  Domain but is dropped before the mix plan.

### Room-tone convolution

`RoomToneConvolver.TryApply`, called from `TryApplyRoomToneReverbAsync`:

- Pre-roll: 0.3 s of the mix source (ambiance stem preferred, normalized
  original as fallback, per `SelectSourceAudioArtifact`) immediately before
  the clip.
- IR: the last 1024 samples of that pre-roll. That is 21 ms at 48 kHz, 64 ms
  at 16 kHz, of actual program material: music, effects, room noise, whatever
  was playing. It is not an impulse response and contains no decay estimate.
- Fixed 20% wet (`WetRatio = 0.20f`) regardless of scene, room size, or
  pre-roll content. L1-normalized, 32-sample fade-in, output truncated to
  input length, so the reverb tail is cut at clip end.
- `RoomToneFallbackImpulse` (512-sample synthetic decaying impulse) and
  `RoomToneAcousticMatchStats` (per-render outcome counters) exist and are
  referenced by nothing in src or tests. Verified by grep across both trees:
  only their own definitions match. When pre-roll is silent or short, the
  renderer returns the dry signal silently. No log, no receipt, no outcome
  recorded anywhere.
- All failures in both effects are swallowed to dry. Fail-soft is correct;
  fail-silent is not, in a codebase whose rule is explicit skip reasons.

### Tests

`RoomToneConvolverTests` (11 tests) and pan tests in
`PreviewRangeRendererTests` exist. No test exercises `ApplyTimbrePolish` end
to end through the renderer; grep for it in `Trackdub.Media.Tests` returns
nothing. The combined chain is unverified as a chain, and there is no
listening fixture or A/B measurement of what polish buys on a known room.

## Findings, ranked

1. **The IR is program material, not a room.** Convolving voice with 21 ms of
   ambiance imparts a comb-filtered smear of that snippet. It reads as
   "slightly less dry," which is why it survived, but it is not atmosphere
   matching and its effect varies with whatever the score was doing.
2. **Dead fallback and stats.** Intended behavior (fallback impulse, outcome
   accounting) was built and never wired. Silent dry fallback, no receipts.
3. **Wet scales the wrong way.** The more different the dub voice is from the
   original envelope, the harder the matcher pushes (up to 78% wet, ±12 dB
   bins). A close clone needs a nudge; a different voice shoved toward the
   original envelope loses identity and intelligibility. The reference also
   contains mic, room, and separation artifacts, not just timbre.
4. **Per-segment references make one speaker inconsistent.** Short lines,
   cross-language phoneme distribution differences, and per-clip transfer
   functions mean adjacent lines from the same actor in the same scene can
   carry audibly different EQ.
5. **The room is double-counted.** Vocal-stem envelope already contains the
   room's spectral signature; convolution adds a second, unmeasured helping.
6. **No level compensation.** Shaped clips can jump against unshaped
   neighbors; final peak normalization hides clipping, not level steps.
7. **Rate-dependent constants.** FFT size, lifter order, IR length, and fade
   are fixed sample counts, so the effect's character changes with sample
   rate. Nothing documents which rate they were tuned at.

## Naming

This feature is **acoustic matching**, not timbre polish. Michael confirmed
2027-01-01. Spectral matching nudges perceived timbre, but the chain places
the dub in the scene's acoustics (EQ toward the reference plus room), and
"timbre" implies speaker identity, which voice cloning owns. Phase 1 renames
`ApplyTimbrePolish` to `ApplyAcousticMatch` in code, settings, and UI
("Match scene acoustics"), with persisted project settings migrated.

## Weak spots inherited from landed work (reviewed 2027-01-01)

Full review: `metrika-weak-spots-before-pan-acoustic.md`. What this plan
absorbs, assuming face-tracked pan landed first:

- Pooling keys (speaker id, shot id, resolution outcome) arrive via pan
  Phase 1 plumbing into `MixSpeechClip`. If that plumbing carried only a
  track id, extend it here rather than re-deriving association.
- The binding/activity resolution rule is the Domain rule pan defined
  (Confirmed + Visible is the reviewed target; Uncertain is not).
  Acoustic pooling uses the same rule; a clip that centered for pan does
  not silently pool as a reviewed speaker for EQ.
- Association quality is unqualified: Small unscored, 004 pending,
  default detector BlazeFace. Pooling inherits that quality. Fixtures use
  default-detector associations, and pool receipts record detector
  provider version so bad pooling is attributable.
- The mix receipt shape comes from pan Phase 2 and already covers
  acoustic outcomes; extend its fields, do not invent a second format.
- Baseline test evidence across the Metrika sequence is targeted-suite
  green, full-suite not green locally. The clean full-suite run recorded
  before pan Phase 2 is the baseline this plan's renderer changes are
  judged against; if it does not exist, record it in Phase 0.

## Design principles for the overhaul

- Measure before tuning. No constant changes without a fixture that can show
  the difference. The current constants are unmeasured; replacing them with
  new unmeasured constants is not progress.
- Every clip gets an outcome receipt: applied (with parameters), skipped
  (with reason), or fallback (with reason). Silence is a bug.
- Pool by speaker and shot. The face-track work already establishes shot
  identity and reviewed speaker association; acoustic-matching pooling keys on the same
  identity, never on segment alone.
- Bounded and reversible. Polish is a nudge with a ceiling, default on only
  while it demonstrably helps on fixtures. Dry is always one toggle away and
  bit-identical to today when off.
- Preview and export stay on one renderer. No export-only path.

## Phases

### Phase 0: Fixtures and measurement harness

Effort: M. Depends on: nothing. Blocks: everything.

- Build a small fixture set: 3 to 5 short scenes with known acoustics (dry
  interior, reverberant interior, exterior, phone/radio voice if available),
  each with source, vocal stem, ambiance stem, and a dubbed take. Fixtures
  live outside Git if media licensing requires; hashes and recipes in Git,
  following the Metrika plan's private-media rule.
- A/B render tooling: render each fixture with polish off, current polish,
  and candidate polish; report per-clip LSD before/after, RMS delta, and
  outcome receipts. Listening notes recorded by a human; metrics alone do
  not pass a phase.
- Baseline report on current behavior, including how often each skip path
  fires on real material. This is the number every later phase is judged
  against.

STOP if fixtures cannot be assembled with known acoustics. Tuning blind is
how the current constants happened.

### Phase 1: Receipts and dead-code resolution

Effort: S. Depends on: Phase 0 baseline (so behavior change is measured).

- Wire `RoomToneAcousticMatchStats` into the renderer or delete it. Wire the
  fallback impulse or delete it. No third option; dead code that looks wired
  is worse than either.
- Per-clip outcome record surfaced in render result and export receipt:
  spectral applied/skipped + wet + LSD, room applied/skipped/fallback + wet,
  each skip with a reason enum. Follow the existing explicit-skip-reason
  convention.
- End-to-end renderer test with `ApplyTimbrePolish` on: fixture in, shaped
  audio out, receipts match. Plus polish-off bit-identity test.
- No audible behavior change in this phase except fallback firing where dry
  previously passed silently, and that change is measured against Phase 0
  before it ships. If fallback audibly hurts on fixtures, delete it instead.

### Phase 2: Spectral matching fixes

Effort: M. Depends on: Phase 1 receipts.

- Carry `SpeakerId` (and shot id, from the pan work) into `MixSpeechClip`.
  Domain already has both; this is plumbing through `MixPlanBuilder`.
- Pool reference envelopes by (speaker, shot), falling back to (speaker,
  scene) then (speaker) then segment, with minimum voiced-frame counts per
  pool level. One transfer function per pool, applied to every clip in it.
- Invert the wet curve's intent: wet is a confidence-weighted nudge with a
  ceiling, not a distance-chasing correction. Cap wet at a fixture-tuned
  ceiling (start the sweep at 0.5), and scale down, not up, when LSD is
  extreme, because extreme distance means different voice or bad reference,
  both cases where pushing hard destroys more than it fixes.
- Post-match RMS compensation to the dry take's RMS, bounded to ±3 dB so
  compensation cannot become a second effect.
- Make STFT parameters rate-aware: window duration in milliseconds, lifter
  order derived from it, documented tuning rate. Verify 16 kHz and 48 kHz
  fixtures produce comparable LSD reduction.
- Sweep `MaxGainDb` down from 12 on fixtures; ±12 dB per bin is a lot of
  authority for an averaged envelope. Ship the smallest cap that keeps the
  measured benefit.

STOP if pooled references do not beat per-segment on fixtures by LSD and
listening notes. Pooling is bookkeeping justified only by consistency;
measure the consistency (adjacent-line transfer-function variance) directly.

### Phase 3: Real room estimation

Effort: L. Depends on: Phase 2 (so room is not double-counted against a
moving EQ target), face-tracked pan landed (shot identity).

- Estimate the room from the ambiance stem per shot, not per clip: decay
  time from reverb-tail analysis of ambiance transients or speech offsets in
  the vocal stem, wet level from direct-to-reverberant ratio estimate.
  Bounded ranges, confidence recorded, dry fallback below confidence floor.
- Generate the IR parametrically: exponentially decaying noise, frequency-
  shaped by the ambiance stem's long-term spectrum, stereo-decorrelated
  pair so the reverb has width the mono voice does not. This replaces
  convolving with program material. The existing fallback impulse is the
  seed shape, parameterized by estimated decay instead of fixed.
- Wet level from the estimate, bounded (sweep 0.05 to 0.35 on fixtures),
  never fixed. Face size from the reviewed track may modulate wet within
  that bound (closer face, drier), only if fixtures show it helps; it is
  optional garnish, not core.
- Render the tail: convolution output extends past clip end into the mix
  instead of truncating. Renderer change: mix the wet tail at clip offset
  with its true length, ducking regions unchanged.
- Remove the pre-roll snippet path entirely once parametric IR beats it on
  fixtures. Keep the receipt fields so old and new renders remain
  distinguishable.

STOP if decay estimation is not reliable on fixtures (estimate variance
across clips in one shot larger than variance across shots). In that case
ship parametric IR with per-shot manual/profile presets (dry interior,
reverberant interior, exterior) chosen by confidence-gated classification or
user override, and record estimation as a follow-up. Do not ship an
estimator that guesses.

### Phase 4: Calibration, defaults, and controls

Effort: S to M. Depends on: Phases 2 and 3 measured.

- Decide the default from fixture evidence: polish on only if it wins on
  listening notes across fixture types, not just LSD.
- Expose strength as a bounded user control (off / subtle / standard) mapped
  to wet ceilings, in project mix settings beside the existing toggle.
  Existing projects migrate: toggle on becomes standard, off stays off.
  Export resume gating keys updated accordingly, following the
  `ExportResumeGating` pattern.
- Document the chain in `docs/`: what each stage does, what it estimates,
  what it refuses to do, and the fixture evidence for the defaults.
- Delete superseded code paths and constants. No parallel old/new polish.

## Non-goals

- Voice conversion or identity transfer. Acoustic matching nudges EQ and room;
  it does not make the dub voice into the original speaker. That boundary
  is also what keeps the wet ceiling honest.
- Dereverb of the original or ambiance. AFX profiles already cover source
  cleanup; this plan is about placing the dub in the scene.
- Surround/Atmos placement. Stereo only, matching the renderer's output
  contract. Face-track pan already owns position; this plan owns tone and
  room.
- Per-phoneme or time-varying EQ. Pooled static curves per shot are the
  design; time-varying shaping is a different project with different risks.

## Risks

- **Fixture bias.** Five scenes cannot represent all content. Mitigate with
  bounded effects and dry fallback; a nudge that is wrong is survivable, a
  transformation that is wrong is not.
- **Separation quality ceiling.** Reference envelopes inherit vocal-stem
  artifacts. Pooling averages some out; the wet ceiling bounds the rest.
- **Shot identity errors.** Pooling keys on reviewed association from the
  pan work; a wrong association now also mis-EQs. Receipts make it
  diagnosable; the review step is the control.
- **Scope creep into mixing generally.** Ducking, loudness matching, and
  media clips are adjacent and tempting. Out of scope; file separately.

## Definition of done

- Every clip in every render has a polish outcome receipt with parameters
  or a skip reason. No silent paths, no dead code.
- Same speaker, same shot: one transfer function, one room estimate,
  measured adjacent-line consistency better than the Phase 0 baseline.
- Fixture report shows polish beating dry on listening notes, or the
  default flips off with the evidence recorded.
- Polish off is bit-identical to pre-overhaul dry. Preview and export
  remain one renderer.
