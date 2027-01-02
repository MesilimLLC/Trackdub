# Acoustic matching post-processing overhaul

“Match scene acoustics” places dubbed speech in its environment while
preserving voice identity. Voice conversion, source dereverberation, pan
automation, ducking changes and surround rendering are outside this plan.

## Starting point

The following baseline describes main at `7ed12a3`, before the planned
[face-tracked pan work](face-tracked-pan-plan.md). Refresh it in Phase 0
and again when pan lands. Fixtures can start immediately. Production
integration builds on pan Phases 1–2 and does not require a change to the
pan default.

`ApplyTimbrePolish` defaults on. Preview and export share
`PreviewRangeRenderer`, which applies spectral matching, room convolution,
pan and mixing in that order. Range-local peak normalization can change
overall gain between partial previews and full exports.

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

## Implementation boundary

The [Phase 0, 1 and 2A specification](../specs/acoustic-matching-phases-0-2a.md)
defines the implementation and test contract. The [pan plan](face-tracked-pan-plan.md)
owns visual associations, timing evidence, pan automation and the shared
receipt. Keep Domain and `MixPlanBuilder` pure. Workflows load evidence and
prepare audio. The renderer consumes prepared parameters.

| Phase | Deliverable | Release boundary |
| --- | --- | --- |
| 0 | Reproducible measurements and exploratory listening | Start now |
| 1 | Clip receipts, compatibility and resume safety | Requires pan Phase 2 and Phase 0, preserve legacy PCM |
| 2A | Audio-only local EQ | Explicit opt-in, legacy room unchanged |
| 2B | Environment-aware pooling | Blocked on decisions below, separate opt-in |
| 3A | Calibrated profile DSP | Independent opt-in with explicit profile |
| 3B | Automatic estimation | Separate qualification and opt-in |
| 4 | Defaults and migration | Separate reviewed decisions by project cohort |

## Phase 2B — decisions required before specification

These are proposed constraints and test cases. Approve the identity model,
independent evidence sources, mapping tolerances and degraded-mode policy
before implementing pooling. Do not infer approval from the pan schema.

### Environment and voice identity

Introduce a stable, versioned environment-segment ID with time bounds and
provenance. Begin with conservative shot-derived segments where necessary.
Allow explicit splits inside a shot and verified links across reverse angles
in the same room. Keep segment IDs for provenance and use the resolved
environment ID for pooling. Never merge solely because the speaker matches.
Test a room change within a take and two angles of one conversation.

Group clean references by speaker and resolved environment. Qualify
synthesized support separately within that group by provider, model and
revision, voice or enrollment revision, language, sample rate, generation
settings affecting sound and render configuration. Include channel treatment
in compatibility checks. Derive a curve for each qualified combination.
A receiving take need not donate frames. Insufficient synthesized support
for one configuration cannot disqualify another.

### Evidence, permission and fallback

Treat pan §4.4 as the authoritative **visual** input per span. Never use
clip rollups, inferred face size or pan fallback to grant permission.
Resolve any additional permission separately with recorded provenance.

| Evidence | Contribution | Receiving proposal |
| --- | --- | --- |
| Confirmed visible | Only after clean audio checks | Qualified compatible pool |
| Confirmed overlap | Never | Compatible pool without self-contribution, otherwise dry spectral stage |
| Off-screen or no map | Never from visual evidence alone | Independently verified speaker and environment may receive a compatible pool |
| Uncertain or conflicting | Never | Withhold pooled EQ while conflict persists |

For clean single-speaker audio without a qualified pool, retain Phase 2A
local EQ, including no-map, uncertain and off-screen cases. Reject unsafe
overlap or bleed. Record the chosen path and evidence independently of
pan. No visual map is required for local correction.

Keep pan §6.1 loud failures when pan requires a selected map. For opted-in
pooling alone, propose optional visual loading. Discard unusable evidence,
warn with the precise cause and recovery guidance, then use safe audio-only
processing. Never use a mismatched map. Distinguish absent, unused, failed
and verified evidence. Align preview, export and snapshot gates in the
same change. Prevent degraded exports from masking repaired evidence on
resume. Test all toggle combinations with missing, valid and corrupt maps.

### Analysis and timing

- Read only eligible original sub-spans, intersected with environment bounds.
  Guard both boundaries. Reject clipping, bleed, competing speech, separation
  artifacts and robust span outliers. Use adaptive voiced masks, capped
  total weight per clip and matched phonetic or acoustic strata across
  languages. Qualify each side separately before deriving a bounded curve.
  Perturb overlap audio and prove no donor statistics change.
- Proposed mapping for uniform fitting maps source time `t` to
  `placedStart + (t - originalStart) * fittedDuration / originalDuration`.
  Reflow changes the origin. Truncation clips the retained interval without
  stretching discarded speech. Use actual fit metadata and piecewise speech
  anchors for nonuniform edits. Exclude uncertain boundaries from donors
  and withhold pooled correction where correspondence is unknown.
- Before coding, freeze window support and guard duration, fade length,
  minimum usable voiced interior after both fades, and allowable out-of-span
  residual in dB relative to dry speech plus an absolute silence floor.
  Measure leakage with impulses and discontinuities across sample rates.
  Skip pooled processing on spans too short for the guards and fades.
- Resolve preview dependencies from full-plan metadata. Analyze only the
  intersecting clips, their actual donors, relevant environments, prior
  tails and ducking history. Cache by fingerprint. Canonicalize membership
  by stable environment, speaker, configuration, segment and sample bounds
  before hashing, including eligibility and evidence versions. Reordering
  equivalent donors must preserve the hash. Editing an off-window donor
  must invalidate affected previews. Test against full-render slices.

## Environment authoring — separate product decision

Specify persistence, schema migration, revision history, editing, CLI and
UI authoring, validation, gap and overlap semantics and fingerprinting
before shipping editable ranges. Proposed precedence is speaker override,
then timeline assignment, then explicit project fallback. Reject conflicting
equal-priority assignments. Support simultaneous in-room and remote speakers.
Model telephone and radio as channel profiles independent of room selection.
No automatic ranges on migration. Profile DSP can be tested with fixture
assignments before this product work ships.


## Phase 3A — Render calibrated room profiles

Qualify dry, small interior, reverberant interior and exterior profiles
independently of automatic estimation. Run only for explicitly opted-in
projects with a defined profile or explicit dry choice. Keep legacy projects
on their existing convolution. A missing requested profile in candidate mode
must record a dry fallback. No silent replacement of existing project audio.

- Use deterministic early reflections and a shaped, decaying diffuse late
  field. Calibrate wet limits and decay per profile. Keep direct speech on
  the pan curve. Render a decorrelated stereo return and a tested mono
  equivalent. Use stable versioned seeds derived from environment and
  profile identity, independent of preview start and render order.
- Bound IR duration and memory. Include prior clips whose wet support
  intersects the requested range, even when dry speech has ended. Recreate
  the necessary convolution history, then crop to the requested frames.
  Keep ducking tied to dry regions. Let tails continue across camera cuts
  within a room, fade them at explicit environment changes and truncate at
  project end without extending export duration. Record the boundary action.
- Compare partial renders with full-render slices before range-local peak
  normalization using a declared sample tolerance. Test a take ending at
  10.0 s with a tail through 10.8 s and a preview starting at 10.2 s,
  overlapping tails, seeks, cuts, mono, stereo and repeated renders.
- Compare dry, legacy, EQ-only, room-only and combined renders to detect
  excessive coloration. Start with reduced EQ authority when a wet room
  is active. Compare unchanged, reduced and bypassed EQ under blinded
  joint calibration. Freeze profile-specific limits before promotion.
  Verify direct-path alignment and compensated group delay independently
  of intentional early reflection delays.

## Phase 3B — Qualify automatic estimation separately

**Optional after 3A.** Estimate decay from isolated events and clean speech
offsets. Reject score, stationary noise, overlap and separation artifacts.
Do not derive the room filter from the long-term ambiance spectrum. Use
direct-to-reverberant estimates only if independently validated.

Compare estimates to known synthetic decay and wet levels, report error,
coverage and false acceptance on contaminated and dry controls, then test
held-out real scenes blind against manual profiles. Record evidence count,
confidence, rejection reason and selected profile. Explicit overrides win.
Below threshold use an approved environment preset or dry. If qualification
fails, ship 3A alone. Defer face-area modulation and distance simulation.

## Phase 4 — defaults and migration

Require broader held-out coverage and independent blind listening beyond
the exploratory scenes. Compare combined processing with dry and legacy
by fixture class. Require preservation, alignment and resource gates.
Decide new-project defaults separately from existing-project upgrades.
Strength (off, subtle, standard) must never implicitly select a new algorithm.
Keep supported legacy modes until an explicit migration and rollback plan
is approved. Publish evidence, limitations and skip reasons for each release.
