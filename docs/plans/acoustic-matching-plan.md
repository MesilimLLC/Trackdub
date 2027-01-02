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

## Shared contracts and ownership

The [face-tracked pan plan](face-tracked-pan-plan.md) owns visual association,
pan automation, visual loading, and the shared receipt. Its sections 4.4,
6 and 7 govern this work. Keep speaker identity, camera shot and acoustic
environment separate. A reverse angle can share a room. The same speaker
can move rooms or switch to a telephone.

- Use `MixVisualAssociationResolver` once through the pan plumbing.
  `MixPlanBuilder` stays synchronous and pure. Workflows supply the verified
  revision, `ExpectedSourceSha256` and `AudioStartOffsetFromVideoOrigin`.
  Prepare acoustic analysis from the full mix plan before selecting the preview window.
  Keep file reads and signal analysis outside Domain. The renderer consumes
  prepared curves and room parameters without inspecting tracks or bindings.
- Use the original pre-reflow transcript interval for association and vocal
  reference reads. Keep the pan plan's half-open span boundaries and timebase
  conversion. Map spans to the actual take timeline after reflow and tail
  fitting using the same mapping as pan. Bound and report extrapolation.
  Exclude extrapolated audio from reference analysis.
- Switch only on `VisualAssociation.Spans[*].AcousticPooling`. Clip status,
  clip-level eligibility (including `MixedPerSpan`), face size and the chosen
  pan fallback are diagnostic only. Preserve per-span shot IDs even when the
  clip's aggregate shot ID is null.

| Span eligibility | Add paired frames to pool | Receive pooled EQ |
| --- | --- | --- |
| `ContributeAndReceive` (confirmed visible) | Yes, after quality checks | Yes |
| `ReceiveOnly` (confirmed overlap) | Never | Yes, if a qualified pool exists |
| `NotEligible` (including off-screen or uncertain) | Never | Never |

Process each span of a `CrossShot` clip independently. Never use overlap
audio to build a local substitute when its pool is missing. With no spans
or an ineligible span, skip pooled EQ and record why. A separately selected
room profile can still apply without visual evidence.

## Phases

### Phase 0 — Establish the baseline

**Can start now.** Freeze dry and current renders, source revision, input
hashes, render options and reproducible recipes. Keep restricted media
outside Git. Use the pan fixture schema and runner where available. Keep
temporary baseline instrumentation out of the production receipt format.
Record observed skip rates and mark unobservable paths as unmeasured.

- Pair synthetic speech fixtures with known impulse responses, including a
  dry control, with three to five real scenes covering dry and reverberant
  interiors, exterior and filtered dialogue. Include vocal and ambiance
  stems, original mix and dubbed takes. Reserve held-out examples.
- Include score and HVAC contamination, separation artifacts, silence,
  short lines, overlap, off-screen speech, rapid cuts, a continuous line
  across shots, reverse angles in one room and one speaker in different rooms.
- Render dry, frozen legacy and candidate with identical pan and mix inputs.
  Randomize and level-match listening copies. Keep raw renders for loudness,
  true peak, clipping, mono fold-down, tail energy and decay error checks.
  Record wall time, peak memory and repeated-preview cost.
- Measure level-normalized log-spectral distance (LSD) over a common band
  with fixed units, framing and voiced masks. Report adjacent-line variation
  in **output** band levels on matched phonetic material and deviation from
  the corresponding reference. Reusing a curve alone cannot pass this test.
- Before tuning, publish acceptance margins for preservation, consistency,
  estimation error, latency and memory from baseline repeatability and
  product budgets. Record blind human judgments of scene fit, naturalness,
  intelligibility and speaker identity by fixture class, including ties.
  Retain listener counts and disagreements. Do not tune without fixtures
  or select defaults from LSD alone.

### Phase 1 — Receipts, compatibility and resume safety

**Requires Phase 0 and pan Phase 2.** Preserve current audio for both toggle
states. Delete the unused synthetic fallback and redundant counters once
their callers have been checked. Keep dry output on insufficient evidence.

- Extend `MixRenderReceipt` and its `MixClipAcousticReceipt`. Keep the
  existing spectral and room fields, with `Disabled`, `Applied`, `Skipped`
  or `Fallback`, stable reason codes, actual wet values and measured LSD
  before/after where available. Leave unavailable measurements null.
  Add ordered span details for mixed outcomes, pool key, eligibility,
  voiced counts, gain limits, compensation, profile, confidence, seed and
  tail truncation as applicable. Preserve pan's detector versions and
  rollups. Include tail-only contributors. Test preview and persisted export.
- Rename `ApplyTimbrePolish` to `ApplyAcousticMatch` (“Match scene
  acoustics”) across project settings, saved plans, contracts, snapshots,
  CLI/TUI and desktop consumers. Read both legacy JSON casings, preserve
  explicit false, prefer the canonical field on conflict and write only the
  canonical name. Retain legacy CLI aliases. Test old projects, manifests
  and public callers. Keep `DubbedSpeechDriverRenderer` explicitly dry.
- Extend `MixRenderReceipt.ComputeInputFingerprint` and
  `ExportResumeGating.MixReceiptInputFingerprintKey` from this phase.
  Preserve pan inputs and add an acoustic pipeline version and effective
  strength. As each feature lands include its active inputs, covering
  stem/source and take content hashes, render format, original and fitted
  intervals, voice configuration, ordered pool membership and profile
  settings. Hash deterministic inputs available before rendering.
  Bump the version for changed DSP, estimation or seed rules.
- Keep the synchronous baseline in `DubbingExecutionSnapshot`, complete
  the fingerprint asynchronously in `DubbingPipelineEngine` before resume
  assessment and persist the same value in `ExportStageHandler`. Keep
  `StageArtifactResumeEvaluator` pure. Rerun on missing required inputs
  or mismatched fingerprints. Preserve pan's legacy manifest rule for
  unchanged behavior. Require a fresh render when a legacy manifest cannot
  establish equivalence after an enabled DSP change.
- Test both resume entry points with unchanged and individually mutated
  inputs. Test disabled, applied, missing prerequisite and processing
  failure paths through the renderer. Preserve the input to a failed stage,
  propagate cancellation and distinguish failures from deliberate skips.

### Phase 2A — Bound the spectral correction

**Requires Phase 1.** Measure isolated per-segment EQ first. Keep the pan-only
visual load gate until Phase 2B.

- Remove overall level from both voiced envelopes before estimating spectral
  shape. Use duration-based windows and hops, rate-aware cepstral smoothing
  and a documented tuning rate. Compare 16 and 48 kHz on the common band.
- Sweep smaller gain limits from the legacy ±12 dB and wet ceilings starting
  at 0.5. Reduce authority with sparse evidence or extreme mismatch. Test
  these hypotheses against the frozen baseline. Select the smallest effective
  correction. Bound dry-relative RMS compensation to ±3 dB initially and
  measure headroom before normalization. Skip unstable or silent inputs.
- Retain this candidate as the control for Phase 2B. Require listening and
  preservation gates before promotion.

### Phase 2B — Pool paired envelopes by reviewed span

**Requires Phase 2A and pan Phases 1–2.** This is the first visual consumer
in acoustic matching. In one change expand the preview, export, lab and
snapshot gates to `RestoreOriginalPan || ApplyAcousticMatch`, including
revision and cached offset fingerprint inputs. Keep pan automation
independent. With both off, perform no visual load or probe.

With no selected revision use pan's null revision and zero offset defaults.
With a selected revision follow pan §6.1 for missing, corrupt or mismatched
maps and probe failures. Fail preview and export with the specified causes
and recovery guidance naming both controls. Test all four toggle combinations
with absent, valid and broken revisions.

- Group eligible vocal frames by `(SpeakerId, span.ShotId)`. Pair with
  voiced synthesized frames from the corresponding mapped spans. Keep
  incompatible synthesized voices or render configurations separate within
  the key. Use stable ordering, minimum voiced duration on both sides and
  documented weighting so long lines cannot dominate unchecked.
- Derive one smoothed, bounded transfer curve and wet setting per qualified
  pair of envelopes. Apply it to eligible receiving spans, including overlap.
  Crossfade within eligible boundaries and fade to dry inside the eligible
  side of a gap. Never leak correction into an ineligible span.
- For insufficient evidence use the measured Phase 2A local correction only
  on clean contributing spans, otherwise stay dry with a reason. Do not
  borrow a speaker-wide or unverified cross-shot curve.
- Test mixed eligibility, overlap-only pools, reflow, shortened takes and
  previews starting mid-span. Alter an overlap reference and verify the
  pool is unchanged. Promote pooling only if held-out output consistency
  improves over 2A without a listening or preservation regression.

### Phase 3A — Render calibrated room profiles

**Requires a measured spectral baseline.** Qualify this independently of
automatic estimation. Replace program-snippet convolution with selectable
dry, small interior, reverberant interior and exterior profiles. Start dry
when no qualified profile is available. Store explicit environment ranges
on the project timeline so adjacent shots can share a profile. A shot
boundary alone neither selects a new room nor resets a tail.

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
  excessive coloration. Retire snippet convolution when the replacement
  passes listening, preservation and resource gates. Keep the legacy
  baseline as fixture output only.

### Phase 3B — Qualify automatic estimation separately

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

### Phase 4 — Defaults and release

**Requires qualified spectral and room behavior.** Use one effective
strength setting (off, subtle, standard). Derive `ApplyAcousticMatch` from
strength for existing consumers. Migrate explicit on to standard and off
to off. Preserve historical defaults for legacy documents missing the field.
Test round trips, old aliases and resume invalidation for strength changes.

Enable by default for new projects only if blind comparisons favor the
combined result across fixture classes and preservation gates pass.
Otherwise default off. Publish the evidence, limits, skip reasons and
resource costs. Remove superseded production paths.

## Definition of done

- Every rendered speech contributor has truthful stage and span outcomes
  in the shared receipt. Visual evidence failures follow the pan contract.
- Dry output is bit-identical to the pre-change dry path for identical
  range, format and pan inputs. Preview and export share one renderer,
  prepared parameters and pre-normalization samples within tested tolerance.
- Approved curves use only eligible evidence. Held-out measurements and
  listening results justify each enabled feature and the selected default.
- Legacy settings, lip-sync isolation, resume invalidation and range tests
  pass. Record targeted tests and the full-suite baseline with any failures
  distinguished from regressions. Unqualified estimation remains disabled.
