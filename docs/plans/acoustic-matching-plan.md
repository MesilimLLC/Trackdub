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
prepare audio. Preview, export and resume share the
[preparation workflow](../specs/acoustic-matching-phases-0-2a.md#shared-preparation-workflow).
Resume compares fit recipes before rendering. Preview and export materialize
the same transforms and finalize pan against measured audible bounds.
`PlanMixAsync` freezes identity for resume; `MaterializePreparedMixAsync`
materializes only the requested dependency closure. Pan Phase 2 exports are
not reusable through shared preparation until acoustic Phase 1 supplies V2
identity and fit receipts. Invalidate preparation and resume together
after upstream mutations. Preserve pre-fit ducking through Phase 2A.
Record the actual stretch engine and force retry after unexpected
substitution. Preview keys cover the requested dependency closure.
Export resume uses full-plan identity. Session invalidation covers upstream
publications and capability changes. Restart rebuilds content identity.
Keep planned ducking and measured audible bounds separate.

| Phase | Deliverable | Release boundary |
| --- | --- | --- |
| 0 | Reproducible measurements and exploratory listening | Start now |
| 1 | Clip receipts, compatibility and resume safety | Requires pan Phase 2 and Phase 0, preserve legacy PCM |
| 2A | Audio-only local EQ | Explicit opt-in, legacy room unchanged |
| 2B.1 | Environment, speech-time, evidence and eligibility contracts | Dormant production contracts and lab resolver, no mode exposure or audio behavior change |
| 2B.2 | Pooled EQ and measured quality gates | Explicit opt-in after Phase 0 qualification |
| 3A | Calibrated profile DSP | Independent opt-in with explicit profile |
| 3B | Automatic estimation | Separate qualification and opt-in |
| 3C | Environment authoring and project workflows | Separate product decision |
| 3D | [Speaker distance and acoustic perspective](../specs/acoustic-matching-phase-3d.md) | Opt-in after producer, driver and old-reader gates. Only qualified manual attenuation with rooms off may precede 3A. Recorded perspective also requires 3B. |
| 4 | Defaults and migration | Separate reviewed decisions by project cohort |

## Phase 2B.1 — Implement resolved data contracts

The [Phase 2B.1 specification](../specs/acoustic-matching-phase-2b1.md)
resolves environment and synthesis identities, speech-time mapping, evidence
states, donor and receiver eligibility, optional visual loading, receipt
semantics, fingerprints and preview dependency closure. Implement these
contracts and their deterministic resolver tests in the lab or fixture
harness. Phase 2B.1 may ship the immutable data types, resolver, assignment
import validation, receipt/fingerprint serializers and auxiliary loader as
dormant production code, but production workflows must not select
`PooledEqV1`, invoke the auxiliary loader, consume span plans in the renderer,
or write schema 3 receipts until Phase 2B.2. Do not expose a project mode or
change rendered audio in this phase.

Explicit environment assignments need a producer before 2B.2. Phase 2B.1
therefore includes a minimal reviewed assignment import through CLI/API:
validate the complete revision, require a reviewed decision ID for every
explicit assignment, atomically replace the selected revision, and retain
prior revisions for provenance. It does not include a visual editor,
automatic discovery, or migration-generated assignments. Phase 3C owns the
editing experience and broader project workflows.

Shot-derived environment IDs are provisional and unique per shot. They need
a measured context-consistency pass before pooling, since a shot can contain
an acoustic change. Explicit reviewed assignments can split a shot or link
shots. Pool eligibility always uses the resolved environment ID and channel
profile, never a clip-level shot rollup. Confirmed visible spans can donate
only after audio gates pass. Group candidate donors before checking
provisional context consistency. Freeze qualified pools before reception.
Confirmed overlap, off-screen, no-map and unavailable visual evidence cannot
donate. Independently identified recipients may receive only when their
environment, channel and complete synthesis key match an already qualified
pool in the same loaded revision. Without a usable map, only guarded
local EQ or dry is available in pooled mode.

Pan-required map failures remain fatal under pan §6.1. Optional acoustic
lookups degrade to recorded local-EQ or dry behavior and enter the resume
fingerprint. Keep pan and acoustic evidence states independent.

## Phase 2B.2 — Qualify and apply pooled EQ

Requires Phase 2B.1 and Phase 0 fixture evidence. Pair source and synthesized
frames independently, cap each clip's contribution, compare matched phonetic
or acoustic strata across languages and reject contaminated/outlier spans.
Use the exact pool key and per-span decisions from Phase 2B.1. A receiving
take does not need to donate frames. Choose one path per span under
[the span rules](../specs/acoustic-matching-phase-2b1.md#24-one-spectral-path-per-span).
Try qualified pooled EQ, then local EQ from that span alone, then dry.
Overlap excludes local EQ. Unmapped pieces remain dry in pooled mode,
including wholly unaligned takes. Require a qualified alignment producer
and enforce the Phase 0 maximum coverage loss for each fixture class
and language pair before enabling Phase 2B.2. Missing evidence blocks
qualification. Reserve transitions
before final local estimation. Resolve one failing run at a time by largest
interior deficit and recompute neighboring transitions. Preserve dry unity through transitions and
compensation. Mixed clips report `MixedPerSpan` and voiced fractions.

Phase 0 must set all audio support, contamination, stratum, contribution-cap,
boundary, fade, leakage, spectral, compensation and resource thresholds. It
must also qualify speech-alignment coverage and the provisional
shot-context consistency gate with synthetic and real context-change
fixtures. If alignment coverage or context consistency cannot be measured
reliably, pooled processing remains unqualified for the affected class.
Until then pooled curves are unqualified and disabled. No illustrative DSP
number in review notes becomes a product default.

## Phase 3C — Environment authoring — separate product decision

The Phase 2B.1 data contract fixes assignment shape, precedence, gaps,
conflicts, speaker scope, provenance and fingerprint behavior, and provides
the minimal reviewed CLI/API import needed to produce explicit assignments.
A separate product decision is still needed for user-facing editing,
revision-history UX, migration UX and broader project workflows. Do not invent an
implicit project-wide room fallback. Support simultaneous speaker
assignments. Telephone and radio remain channel profiles independent of room
identity. Do not generate automatic persistent assignments during migration.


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
fails, ship 3A alone.

## Phase 3D — Speaker distance and acoustic perspective

The [follow-up specification](../specs/acoustic-matching-phase-3d.md)
defines optional face-area modulation, calibrated camera and microphone
range, and distance simulation. Manual attenuation alone may
ship before 3A after reviewed import, envelope and direct-only qualification.
All other rendering requires 3A. Recorded perspective also requires 3B.
Before enabling any driver, including early Manual, prove older readers
reject enabled projects before opening or rewriting them. The 3C editor
is independent of the reviewed import path.

## Phase 4 — defaults and migration

Require broader held-out coverage and independent blind listening beyond
the exploratory scenes. Compare combined processing with dry and legacy
by fixture class. Require preservation, alignment and resource gates.
Decide new-project defaults separately from existing-project upgrades.
Strength (off, subtle, standard) must never implicitly select a new algorithm.
Keep supported legacy modes until an explicit migration and rollback plan
is approved. Publish evidence, limitations and skip reasons for each release.
