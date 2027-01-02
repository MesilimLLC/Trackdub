# Acoustic matching specification for Phases 0, 1 and 2A

**Status — proposed implementation contract.** The [roadmap](../plans/acoustic-matching-plan.md)
owns subsequent decisions. This specification stops at opt-in, clip-local
spectral correction. It introduces no visual dependency, shared speaker
pool, environment editor or replacement reverb. The [pan specification](../plans/face-tracked-pan-plan.md)
owns visual loading, pan, receipt transport and the base resume fingerprint.

## 1. Delivery and rollout

| Phase | Dependency | Deliverable | Audio contract |
| --- | --- | --- | --- |
| 0 | Current renderer | Reproducible fixture runner and frozen evidence | No production change |
| 1 | Phase 0 and pan Phase 2 | Compatible settings, measured clip receipts and resume checks | Exact legacy on/off output |
| 2A | Phase 1 and frozen acceptance margins | Explicit local EQ candidate | Change spectral stage only for opted-in runs |

Keep enablement separate from algorithm selection. Introduce a versioned
acoustic mode in project mix settings, execution options and saved plans.
Missing mode means `Legacy` for both new and old projects. Offer `LocalEqV1`
only by explicit selection through the same preview and export options.
Reject unknown modes with actionable validation. Switching off bypasses
both effects regardless of stored mode. Switching back on restores the
chosen mode. The lip-sync driver always runs with both effects disabled.

| Enabled | Effective mode | Spectral stage | Room stage |
| --- | --- | --- | --- |
| No | Off | Bypass | Bypass |
| Yes | Legacy | Existing matcher | Existing snippet convolution |
| Yes | LocalEqV1 | Qualified local EQ or bypass | Existing snippet convolution |

A spectral skip passes unchanged speech to the room stage. A room skip
preserves the spectral result. Keep the order EQ, room, pan, mix. Neither
a successful benchmark nor a version bump changes project selection.
Require a separate reviewed promotion decision for new-project defaults
and a separate migration decision for existing projects. Retain the legacy
path while any supported selection depends on it.

## 2. Phase 0 — evidence before tuning

Use an offline Trackdub.Tools fixture command sharing the pan lab's media
resolution and render path when available. Allow a fixture manifest,
output directory, mode list and fixed randomization seed. Run without
visual tracking or model inference on supplied artifacts. Hash and verify
inputs before rendering. Fail the run on missing or mismatched inputs.
Keep private media and listening keys outside Git.

Each manifest records fixture ID, split, media rights and recipe, artifact
hashes and roles, original segment intervals, rendered take placement and
duration, language, voice configuration, sample rate, channels, pan and
mix settings, and known clean speech or impulse response where available.
Freeze both the current revision and the post-pan pre-Phase-1 baseline.
Compare builds with identical pan inputs. Preserve raw pre-normalization
samples, final PCM, exact options, revision, stage measurements, elapsed
time, peak memory and a machine-readable per-fixture report. Mark missing
legacy observations unmeasured. Never infer success from a toggle.

1. Generate dry and known-response cases at 16 and 48 kHz, mono and stereo.
   Include impulses, aligned speech, gain-only changes, silence, clipping,
   sparse speech, bleed, competing speech, filtering, separation artifacts,
   boundary contamination, shifted starts and shortened takes.
2. Use three to five real scenes for exploration and rejection only. Include
   cross-language dialogue and off-screen speech. Separate calibration and
   held-out scenes by source and speaker. Freeze a broader independent set
   with declared class coverage, listener counts and uncertainty criteria
   before any default decision. Missing coverage blocks promotion.
3. Compare dry, legacy and candidate. Also capture isolated spectral output
   before the room stage. Randomize blind, level-matched listening copies
   and retain ties, disagreement, naturalness, identity, intelligibility and
   scene-fit scores by class. Keep raw signals for level and timing checks.
4. Freeze the evaluation mask, shared frequency band below both Nyquist
   limits, window/hop durations, magnitude floor and bin weighting. Compute
   LSD as RMS of level-centered log-magnitude differences in dB on the
   same bins and voiced regions before and after. Label legacy internal
   natural-log scores separately. Measure output band variation on matched
   phonetic material, short-term loudness, peak and true peak, clipping,
   mono fold-down, runtime, cache reuse and memory. Do not reward a lower
   LSD that fails preservation or listening checks.
5. Commit a versioned threshold table before candidate tuning. Include
   units, direction, minimum observations, acceptable regressions per
   class, confidence rule, baseline repeatability and resource budgets.
   Missing thresholds or insufficient evidence yield **unqualified**.
   Keep held-out results out of threshold selection.

## 3. Phase 1 — compatible control and truthful evidence

### Settings and public API

Use `ApplyAcousticMatch` as the canonical setting and “Match scene acoustics”
as the UI label. Preserve `DubbingSessionOptions.ApplyTimbrePolish` with its
existing public bool getter and init accessor forwarding to the same value.
Keep existing public constructor signatures, named arguments and record
deconstruction shapes. Add new members without changing positional arity.
Retain CLI aliases and TUI behavior. Defer compiler obsolescence warnings
until a reviewed deprecation window so warning-as-error clients still build.

Read both legacy JSON casings. Canonical wins regardless of property order.
Explicit false survives. Missing enablement retains the historical true.
Write only the canonical setting to new documents. Normalize legacy keys
before snapshot comparison. Exercise settings mappers, saved mix plans,
requests, SDK, CLI, UI, export manifests and lip synthesis. Compile an old
source caller with warnings as errors and run a prebuilt old client against
the new assemblies. Review any public API baseline delta.

### Visual gate and receipt scope

Extend the shared receipt with a visual evidence state independent of
eligibility. Use the following table for **all acoustic modes through 2A**.

| Pan | Selected revision | Visual evidence | Revision and offset inputs |
| --- | --- | --- | --- |
| Off | Any | `NotLoaded` | null and rational 0/1, no read or probe |
| On | None | `NoVisualMap` | null and rational 0/1, no read or probe |
| On | Valid | `Loaded` | Verified revision and cached audio origin offset |
| On | Selected but unusable | Pan §6.1 failure | No successful render or reusable receipt |

Do not synthesize `NotEligible` from a disabled loader. Preserve pan's
diagnostic association fields when present. Mark acoustic scope `Clip`.
No span claims applied EQ, wet values or pooling in these phases. Retain
visual diagnostics separately from actual DSP outcomes.

Extend `MixClipAcousticReceipt` inside `MixRenderReceipt`. Record requested
and effective algorithm, stage status, stable reason, actual wet fraction,
LSD units and before/after values, voiced support, gain and compensation
bounds, applied compensation and any limiting. Unavailable values are
null. Preserve old receipts as historical data without inventing measurements.

| Status | Required interpretation | Examples |
| --- | --- | --- |
| Disabled | Explicit bypass by control or policy | ToggleOff, LipSyncDriver, deliberate dry profile |
| Applied | Requested processing executed successfully | Local EQ with a valid reference, legacy room convolution |
| Skipped | Enabled stage did not run and no substitute ran | Missing stem, insufficient clean frames, processing error passing stage input through |
| Fallback | Requested path unavailable and a defined alternative was selected | Future pooled EQ replaced by local EQ, missing room profile resolved to explicit dry fallback |

For fallback record the requested path, cause and actual replacement.
Dry fallback contributes no wet signal. A deliberate dry choice is disabled.
A failed substitute records a skip and both causes. Do not report a local
application as fallback merely because visual data was absent in 2A.
Remove unused fallback impulse and counter helpers after confirming no callers.
Propagate cancellation. Preserve existing stage inputs on recoverable DSP
failure. Never turn pan's required evidence errors into DSP skips.

### Fingerprint and resume

Extend `MixRenderReceipt.ComputeInputFingerprint` once for both execution
snapshot and manifest. Retain pan's version and options rules. Normalize
inactive revision and `AudioStartOffsetFromVideoOrigin` as above. Include
effective acoustic mode, algorithm and calibration versions, active settings,
sample rate and channels, stable clip IDs, original and fitted intervals,
take and reference content identities, and the selected legacy room source
and pre-roll window when used. Distinguish absent artifacts from unknown
hashes. Reuse verified artifact hashes. Never key by path alone.

Extend pan §7.3's little-endian encoding with ordinal field order, invariant
numbers, exact rational offsets, explicit nulls and stable tie breakers.
Sort unordered dependencies by stable IDs and interval, retaining real
multiplicity. Preserve order where it changes audio. Exclude diagnostics,
wall time, cache hits and inactive candidate settings. Existing
`ExportResumeGating` keys still cover format, enablement, pan, loudness
and target LUFS, source/speech/ducking/background gains, subtitle options
and encoder. Continue comparing them alongside the receipt fingerprint.

Capture the synchronous baseline in `DubbingExecutionSnapshot`. Complete
active dependencies asynchronously in `DubbingPipelineEngine` before
resume assessment. Persist the same value in `ExportStageHandler`.
Keep both `StageArtifactResumeEvaluator` entry points free of probes and
analysis. Fail closed on missing required hashes, missing snapshot key,
fingerprint mismatch or an unprovable candidate selection. Preserve pan
§7.3 legacy manifest behavior only for equivalent legacy output. A failed
transient DSP read must not make a degraded export reusable as a success.

## 4. Phase 2A — local spectral candidate

1. Retain the original transcript interval independently of placement.
   Read only its usable vocal-stem samples. Analyze the actual fitted take.
   Exclude boundary padding and partial windows. Use audio-only evidence
   for every clip, including no-map, off-screen and uncertain cases.
2. Estimate a local noise floor and select voiced frames adaptively on
   each side. Reject clipping, low support, competing speech, bleed and
   separation artifacts using versioned, fixture-calibrated checks. Record
   each rejection reason. Unknown cleanliness fails qualification.
3. Compare distributions without assuming simultaneous phonemes across
   languages. Stratify voiced frames by shared coarse spectral shape
   (for example low/high spectral tilt and centroid bins fixed in Phase 0).
   Match bin mass to the smaller supported fraction on either side,
   normalize weights and cap individual frame influence. Reject insufficient
   common support. Compare against unweighted and gain-only controls on
   cross-language fixtures. Do not tune solely for reference similarity.
4. Remove broadband level from each envelope. Compute the smoothed
   reference-minus-take curve in dB, bound gain and blend with the dry
   signal. Sweep limits below the legacy ±12 dB and start wet-ceiling
   trials at 0.5. Reduce authority for weak support or extreme mismatch.
   Pin window and hop in time, FFT rounding, quefrency cutoff, padding,
   overlap-add normalization and wet law in the versioned candidate.
5. Bound RMS compensation to ±3 dB initially, skip near-silence and limit
   boost to available headroom. Preserve sample count and alignment.
   Compensate algorithmic delay before cropping. Test an impulse through
   a forced known curve and aligned speech through the full path. Require
   zero direct-path sample lag at both rates, check group delay over the
   passband against the frozen tolerance, and verify no drift at clip ends.
   Measure the direct path separately from reflected energy.
6. For preview, inspect plan metadata for the requested window. Materialize
   intersecting takes, required reference windows, room pre-roll and prior
   dry activity needed for ducking only. Analyze complete participating
   clips so seeking does not change their curves. Cache by active dependency
   fingerprint with bounded memory. Compare cold/warm and full-render
   slices before range normalization. Assert unrelated audio is never read.

## 5. Merge and qualification checks

- **Phase 0** — reproduce hashes and metrics on repeat runs, reject tampered
  fixtures and verify that missing observations cannot pass gates.
- **Phase 1** — assert exact PCM parity against the post-pan baseline for
  both toggle values. Cover all visual table rows, both acoustic states,
  migration precedence, client compatibility, stage failure and cancellation.
  Check preview and persisted export receipts. Mutate each active input
  separately and verify invalidation in both resume paths. Mutate inactive
  revision, offset and candidate settings and verify reuse with zero probes.
- **Phase 2A** — exercise the mode matrix, missing and contaminated references,
  off-screen speech, reflow, end fitting, 16/48 kHz, mono/stereo, alignment,
  bounded gain and blind preservation gates. Reopen an existing enabled
  project and verify unchanged legacy PCM until explicit opt-in. Switching
  back restores legacy output. A candidate can remain experimental without
  qualifying for promotion.

Extend `PreviewRangeRendererTests`, matcher tests, `MixPlanBuilderTests`,
`ExportResumeGatingTests`, `ExportStageHandlerTests`, SDK snapshot and
lip-driver tests. Record focused runs, full-suite baseline and remaining
failures separately from listening evidence.
