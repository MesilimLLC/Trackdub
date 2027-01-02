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

Keep enablement separate from algorithm selection. The project mix setting is
the persisted source of truth. At a project-bound run boundary, an omitted
per-run override inherits the project value; an explicit override applies to
that invocation and is not persisted unless a separate project-settings
update is requested. The owning entry point resolves project settings plus
any explicit run override before constructing `DubbingSessionOptions`; the
options passed into the engine are effective values, not unresolved
preferences. Direct SDK callers may set the effective values on
`DubbingSessionOptions` without a project. A saved mix plan is a derived
snapshot, not an override. Rebuild it when its setting snapshot differs from
the current effective option. Missing project mode means `Legacy`, including
for new projects. `LocalEqV1` requires explicit selection. Unknown mode
values fail validation. Switching the enable toggle off bypasses both effects
regardless of mode. The lip-sync driver always runs with both effects
disabled.

Apply these resolution rules to project settings, per-run options and saved
`mix-plan.json` snapshots. `ApplyAcousticMatch` and `AcousticMatchMode` are
canonical. `ApplyTimbrePolish` is a read-compatible legacy alias for the
enablement value. A run override wins for that run; it does not write back to
project settings. A saved plan records the resolved enablement and mode that
created it, plus the project-settings revision used for the snapshot. It
cannot override newer project or explicit per-run values. Rebuild the plan
when any effective snapshot value differs.

| Enabled | Effective mode | Spectral stage | Room stage |
| --- | --- | --- | --- |
| No | Off | Bypass | Bypass |
| Yes | Legacy | Existing matcher | Existing snippet convolution |
| Yes | LocalEqV1 | Qualified local EQ or bypass | Existing snippet convolution |

The stable configured mode enum is `AcousticMatchMode { Legacy = 0,
LocalEqV1 = 1, PooledEqV1 = 2 }`. `PooledEqV1` is reserved for Phase 2B.2;
Phase 2A rejects it as unsupported. The effective receipt enum adds
`Off = 0` and uses `Legacy = 1`, `LocalEqV1 = 2`, `PooledEqV1 = 3`.

A spectral skip passes unchanged speech to the room stage. A room skip
preserves the spectral result. Keep the order EQ, room, pan, mix. Neither
a successful benchmark nor a version bump changes project selection.
Require a separate reviewed promotion decision for new-project defaults
and a separate migration decision for existing projects. Retain the legacy
path while any supported selection depends on it.

For JSON, `ApplyAcousticMatch` is canonical and `ApplyTimbrePolish` is a
legacy alias. If both are present, canonical wins independent of property
order. Each spelling may occur at most once under ordinal case-insensitive
property-name matching; any present value must have the required JSON type.
Both distinct canonical and legacy properties may be present. Explicit
`null`, wrong JSON types or duplicate spellings are invalid. Project settings
with no enablement use the historical `true` default. A project-bound run
request with no override member inherits the project value. A standalone
`DubbingSessionOptions` uses its historical `true` default when the member is
missing. Saved `mix-plan.json` with no member is read as a legacy snapshot
with `true`, then rebuilt if it differs from current effective settings. New
JSON writes only `ApplyAcousticMatch`.

`AcousticMatchMode` accepts one exact, case-sensitive enum string. Missing
project mode or missing standalone `DubbingSessionOptions` mode means
`Legacy`. A project-bound run request with no mode override inherits the
project mode. A saved plan with no mode is a legacy snapshot. Explicit
`null`, numbers, other JSON types, unknown strings and duplicate property
names under ordinal case-insensitive matching are invalid. If project and
run values are both supplied, the run value wins for that invocation.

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
   Add known-transfer recovery cases by applying a deterministic, known
   spectral curve to clean speech. Recovery of that curve within a tolerance
   frozen before tuning is a hard Phase 2A gate. Include narrow and broad
   curves and channel filtering so stratification cannot pass by dropping
   the bins where the known effect occurs.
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
   class, a maximum false-skip rate by fixture class, confidence rule,
   baseline repeatability and resource budgets. A false skip is a labeled
   usable example rejected or left unverified by the candidate gate.
   Missing thresholds or insufficient evidence yield **unqualified**.
   Keep held-out results out of threshold selection.

### Phase 0 observation and read contract

Add an optional `IAcousticStageObserver` seam around the production renderer.
It reports read-only sample views for `DryTake`, `AfterSpectral`,
`AfterRoom`, `AfterPan`, `RangePreNormalize` and `FinalRange`, each tagged
with clip/span ID, sample rate, channel layout, frame origin and frame count.
Views are valid only during the callback. Observers cannot mutate buffers or
change control flow. With no observer, the render path must do no capture,
copy or callback work. A standalone acoustic fixture command uses this seam
before the pan-lab exists and writes isolated spectral artifacts.

The same fixture harness installs an `IAudioRangeReadObserver` at artifact
range reads. It records artifact role/hash, requested half-open source frame
range, actual guarded read range and owning dependency. The preview test
asserts the actual reads are inside the dependency closure plus explicitly
declared STFT/resampler support. Checking only the planner's dependency list
does not satisfy the no-unrelated-read requirement.

### Audio-quality evidence and false-skip policy

Quality records identify evidence source, source revision, metric version,
measurements and the shared `AudioQualityState` enum with `Qualified`, `Rejected`, `Insufficient` or
`Unverified`. `Insufficient` means measured support fell short.
`Unverified` means evidence was unavailable or unreliable. Use these evidence sources:

- Sample inspection provides finite-value, clipping/saturation, true-peak,
  voiced-activity and local-noise measurements.
- Accepted transcript intervals provide positive overlap evidence when
  different speaker IDs overlap. Transcript non-overlap is not proof that
  bleed or an untranscribed speaker is absent.
- Existing separation receipts may provide versioned per-speaker confidence,
  residual or bleed measurements when the producer actually records them.
  Missing metadata stays `Unverified`; do not invent a confidence score.
- Boundary contamination uses exact stem/source alignment, segment bounds,
  available pre/post speech regions and the candidate's declared analysis
  support. Unavailable context remains unverified.

Hard measurable vetoes include non-finite samples, clipping beyond the
calibrated limit, known competing-speaker overlap and known separation
failure. Candidate audio proxies for bleed or artifact detection require
labeled fixture and held-out evidence for both detection and false-skip rate.
Do not declare a stem clean solely because it is a vocal stem. Unknown
competing-speech or separation evidence excludes a pooled donor. For local
EQ, unknown evidence is recorded and admitted only if the versioned local
gate passes its Phase 0 false-skip and listening budgets. If a class lacks
labels or exceeds its predeclared false-skip budget, that gate is
unqualified. Phase 2A must skip safely for that class until better evidence
is available.

## 3. Phase 1 — compatible control and truthful evidence

### Shared preparation workflow

Pan Phase 2 establishes two shared Application operations:
`PlanMixAsync` and `MaterializePreparedMixAsync`. Acoustic Phase 1 extends
the first with V2 identity. Preview, pipeline resume and export (including
direct handler calls) use the same two steps. `PrepareMixAsync` is only a
convenience wrapper for render paths that do not need a resume decision.
Pan Phase 2 also makes preview adopt the existing export tail-fitting policy
before acoustic Phase 1 measures PCM parity; that preview behavior change is
part of the post-pan baseline, not an acoustic Phase 1 change.

For enabled pooled mode, apply the [alignment entry-point rules](acoustic-matching-phase-2b1.md#alignment-production-and-acceptance)
before either operation, including direct calls. Preview never waits for
provider work. Export waits before attempting resume.

`PlanMixAsync` resolves effective settings, loads
required or auxiliary visual evidence once, probes/caches offset, invokes
the pure `MixPlanBuilder`, builds fit recipes, fingerprint inputs and
dependency closure. `MaterializePreparedMixAsync` revalidates frozen inputs,
materializes fits, composes speech maps, finalizes pan curves, performs
acoustic analysis/span resolution and returns `MaterializedMix`. The
renderer consumes prepared curves/plans and performs no evidence loading or
eligibility resolution. Preview/export workflows delegate to these
operations rather than loading visual evidence independently.
`DubbedSpeechDriverRenderer` bypasses shared preparation entirely and does
not acquire tail fitting, pan or acoustic matching.

Bind each plan to a project-state generation. Before evaluating export
resume, including a cached verdict, compare the current generation and
effective settings with the plan. Every upstream mutation (including a
replacement take) invalidates the prepared plan, materialization, cached
verdict and snapshot digest together. In `InvalidateAfterStateChange`,
advance the generation and restore `INCOMPLETE:2` under V2. Replan lazily
against fresh state before the next export check. Publish the new digest
only if that generation is still current. Recheck before accepting a hit.
Apply the stale-input retry budget below to races. Generation is an
in-memory freshness check and stays out of the content fingerprint.

The Application session owns the generation. The stage loop calls
`ResumeAssessment.InvalidateAfterStateChange` after upstream writes.
Project editors, imports and artifact publishers notify the same session
invalidation handler after commit, before exposing the new snapshot. It
evicts preview/direct preparations and calls the same method on active
assessments. Cover source or stream replacement, timing/offset corrections,
stem acceptance, transcript, translation, speaker/binding and visual edits,
environment/channel assignments, TTS takes and fit inputs, alignment
publication or withdrawal, timeline media, gains, ducking, render settings,
algorithm/calibration updates and stretch capability changes. Revalidate
external identities before cached verdicts too. Failed writes publish nothing.

On restart discard generations, plans and verdicts. Rebuild identity from
current persisted revisions, verified content and capabilities before
consulting any persisted result. V1 resets to `INCOMPLETE:1` and always
rerenders exports, even with a complete six-input digest. V2 resets to
`INCOMPLETE:2` and requires the full persisted receipt checks below.

Freeze ducking regions after reflow and before fitting. Preserve those
regions, gains and lead/tail inputs through Phase 2A in every path, including
a shortened take. Hash the exact regions consumed. Changing ducking after
fitting requires a separate reviewed audio change.

The persisted `mix-plan.json` snapshot contains resolved settings/revisions,
planned clips, placement/reflow decisions and fit recipes. It does not
persist raw visual observations, finalized pan curves, speech maps, acoustic
span plans or curves. `PreparedMixPlan` additionally carries frozen evidence
identities, fingerprint inputs and dependency closure in memory.
`MaterializedMix` carries fitted artifacts, finalized pan curves, acoustic
span plans/curves and receipt outcomes. A reused snapshot must be replanned
against current effective settings and revisions before rendering.

1. **`PlanMixAsync` before resume.** Freeze effective settings, accepted revisions and
   verified input identities. Resolve missing durations from metadata, retain
   original transcript bounds, then use the pure builder for reflow. Compute
   a deterministic fit recipe per take from its original hash and frame count,
   placement, source end, overhang, target duration, tempo, fitter policy,
   stretch backend ID/version/artifact digest, runtime identity,
   deterministic-mode settings and backend settings, including a no-fit
   decision. Resolve
   visual inputs once under the active loading policy. Build the full-plan
   digest from these dependencies. No fitted file or EQ analysis is needed
   to decide resume. Missing required metadata leaves the digest incomplete.
2. **`MaterializePreparedMixAsync` on a render miss.** Use the same recipe for preview and export.
   Reuse a verified fit or run `TailOverhangFitter` once per required take.
   Record original and measured fitted frames/rates, transform, fit result
   and output hash against the recipe in `FitResults` on the render receipt.
   Compose speech anchors, finalize absolute-time pan curves and cut links
   from actual audible bounds, then resolve acoustic spans and render. A
   preview includes dependencies of incoming ramps and transitions, even
   outside the window. Read only the requested dependency closure. Keep
   stage paths and run IDs out of identity. Never reflow a fitted take again.

Name the V2 array `PlannedDuckingRegions`. Schema 2+ receipts expose it
through `FingerprintInputs` and carry `MeasuredAudibleStartFrame` and
`MeasuredAudibleEndFrame` on each fit result (paired nullable Int64 output
frames, half-open, absent without audible output). A shorter measured
interval never rewrites planned ducking.

Resolve stretch capability before hashing. For fit candidates include
`CapabilityDigest` in the recipe. Hash discovery-policy version, resolved
FFmpeg binary digest and version, sorted available stretch filters and
their runtime versions/digests, and selection policy using V2 encoding.
Refresh discovery before reuse, including after installation or removal
of Rubber Band. A changed digest invalidates generation and fit lookup.
Discovery errors are retryable and cannot establish absence. A supported, deliberately
selected `atempo` recipe is reusable. Carry `AudioTimeStretchResult.Engine`
and `UsedFallback` through the fitter and compare the actual engine with
the frozen choice. A planned capability fallback is valid when the engine
matches. If Rubber Band fails at runtime and FFmpeg succeeds with a different
engine, reject that output, retain the original under the failure policy,
record `UnexpectedFitBackend` and force `RetryRequired`. Never cache the
substitution. A subsequent explicit backend selection creates a new recipe.
Even on rejection record the returned `ActualEngine` and `UsedFallback`
with `FailedOriginalRetained` and null measured fitted fields. Discard the
substituted file. Only the attempt receipt/log may retain diagnostics.
No diagnostic, fit or render cache accepts the rejected substitution.
Atomically cache successful fit bytes with a manifest containing recipe
and capability digests, actual engine, fallback flag, measured hash, frame
count and rate. Verify both artifacts and copy these fields on hits.
Missing or inconsistent metadata forces a miss.

Export resume requires the full-plan V2 digest. Preview uses the same V2
encoder on a projection of the dependency closure, plus half-open output
range and normalization scope. Include global controls and all inputs that
can change closure membership, placement or audio, including off-window
fit, pan-link, candidate donor and ducking dependencies. Recompute the
closure on a generation change. An unrelated take outside that closure
can change export identity without evicting the preview. Verify cached
hashes on use. Never hash or decode unrelated audio to fill a preview key.
Missing closure inputs forbid preview reuse. Missing full-plan inputs leave
the export digest null and prevent export reuse even on a preview hit.
Keep preview cache metadata separate from export receipts. Retryable
results cannot populate either cache.

#### Preview cache key

```csharp
public sealed record PreviewMixCacheKey(
    int ProjectionVersion,
    MixReceiptFingerprintInputV2 ProjectedInputs,
    string MembershipSha256,
    long OutputStartFrame,
    long OutputEndFrame,
    PreviewNormalizationScope NormalizationScope);
```

Hash the V2 encoding in declaration order prefixed by the length-prefixed
UTF-8 string `PreviewMixCacheKey`. Projection version starts at 1. Encode
the half-open range at mix rate and scope as `None`, `RangePeak` or
`FullOutput`. For projection version 1, `FullOutput` seeds the entire
`Controls.OutputExtent`. Include every possible peak contributor across
that extent (speech, beds, timeline media, effect tails and their transitive
dependencies). Compute the peak from the full pre-normalization mix, apply
the resulting gain and return only the requested slice. A separate peak
artifact cannot replace any dependency in this version. The wider reads
are part of the declared closure. `None` and `RangePeak` seed only the
requested interval.
Keep root scalars and singleton settings unchanged, including visual
states, revisions, render format and all global controls.
`Controls.OutputExtent` stays full-plan. Project any nested per-item
evidence hashes and mix order to surviving entries, retaining relative order.

Recompute membership from current metadata before lookup. Seed with
intersecting placements, media and tails using conservative fit bounds.
Follow reflow dependencies, previous audible pan links, duck triggers
and lead/tail windows, complete participating clips, reference and room
windows, alignment, assignment and candidate pool dependencies to a fixed
point. Include potential off-window donors before quality rejection.
Unknown bounds require conservative inclusion or a cache miss.

Filter only `Artifacts`, `SpeechClips`, `AcousticReferences`, `TimelineMedia`,
`PlannedDuckingRegions`, `AcousticSpans`, `Pools` and their member lists to
that closure in canonical order. Include only referenced artifact hashes.
`MembershipSha256` hashes the V2-encoded sorted list of dependency edges
(owner ID, role, dependency ID, nullable source and output intervals,
fit-recipe digest or null, candidate key or null), ordered by those fields
with nulls last and duplicates retained. Use these wire types and rules.

- `OwnerId` and `DependencyId` are non-null strings of 64 lowercase ASCII
  hex characters. Encode them as length-prefixed V2 strings and compare
  ordinally. Each ID is SHA-256 over a V2 tuple in the order given here.
- The sole seed owner is `RangeRootId = H("PreviewRangeRootV1",
  OutputStartFrame, OutputEndFrame, NormalizationScope)`. Use Int64 mix
  frames and the exact scope name as a string. Use the requested range
  even for `FullOutput`. The wider seed set changes the edges.
- For any dependency use `H("PreviewNodeV1", CollectionName, Item)`.
  CollectionName is the exact V2 root array field name. Item is the
  canonical projected member, including only its retained nested entries.
  Build closure before assigning IDs. Omit edges and cache keys from Item.
  Reference the same ID when that node owns another edge. Identical members
  share an ID and retain every edge occurrence.
- Role is the ordinal string naming the dependency collection. Encode each
  interval as two nullable Int64 frame bounds (both present or both absent)
  and each optional digest as a nullable lowercase hex string. Compare
  intervals start then end, numerically. Never use paths or enumeration
  indices as IDs. Use the same one-byte nullable tags as the span IDs
  (zero for absent, one followed by the payload for present).
Exclude rejected nonmembers' hashes and generation counters.

#### Receipt scope and stale inputs

Receipt scope is explicit. Pan balance statistics are range-scoped.
Acoustic clip/span decisions, span records and voiced fractions are
clip-scoped for every clip intersecting the dependency closure, using the
full evaluated clip rather than only the preview overlap. Preview/export
slice comparison therefore compares audio, pan automation and acoustic
decisions, not range-scoped pan summary statistics.

A planned bypass uses the original take. A failed stretch that leaves the
original in use records the failure and forces retry. Propagate cancellation.
Freeze the project-settings revision, accepted transcript/visual/environment
revisions and verified artifact hashes in step 1. Revalidate them before
materialization and again before rendering. If they change, discard the stale
prepared plan/materialization and replan at most twice; a third change
returns a structured `MixPreparationStaleInputs` failure with
`RetryRequired` disposition rather than looping or writing a reusable
manifest. Verified fit artifacts already in the content-addressed cache may
remain cached; partial render outputs and uncommitted manifest/receipt files
are deleted or left unreferenced according to the existing atomic-write
rules. Cache derived artifacts by recipe and verify their hashes before
reading. A changed fitted-output hash for an identical recipe and
backend/runtime identity invalidates dependent caches, marks the result
`RetryRequired`, and disables reuse of that recipe until reproducibility is
re-established. If the recipe's backend/runtime identity is unavailable on
the current machine, planning produces a different recipe only through an
explicit supported-backend selection; otherwise materialization fails
`RetryRequired` with `FitBackendUnavailable`. It never silently substitutes
another backend under the same recipe. Preserve the existing
export fit policy as the baseline. Preview adopts it in pan Phase 2 before
acoustic Phase 1 PCM parity is measured.

### Settings and public API

Use `ApplyAcousticMatch` as the canonical setting and “Match scene acoustics”
as the UI label. `DubbingSessionOptions` is currently a non-positional record
with a parameterless construction shape. Preserve the existing public
`ApplyTimbrePolish` bool getter and init accessor. Implement both properties
over one `_applyAcousticMatch` field initialized to `true`. The generated
record copy operation copies that single field, and synthesized equality and
hashing compare the effective field once. If C# code initializes both
properties, the last init setter executed wins. The JSON converter has
canonical-key precedence instead, independent of JSON property order. Keep
the old property accessor names and init metadata for source and binary
compatibility. Do not add either setting to a positional parameter list.
Use the same JSON converter for `DubbingSessionOptions` wherever it is
serialized. It reads the legacy and canonical aliases with canonical
precedence and writes only `ApplyAcousticMatch`; reflection serialization
that emits both aliases is not a supported wire format.

`MixPlan` is a non-positional record with an explicit public constructor.
Phase 1 preserves its existing constructor signature, the
`ApplyTimbrePolish` parameter name, and public property. Add
`ApplyAcousticMatch` over the same backing value, and include the resolved
`AcousticMatchMode` and source settings revision as non-positional snapshot
properties. Its `with` copies and synthesized equality compare the shared
enablement value once. If C# initializes both aliases, the last init setter
wins; JSON canonical-key precedence is independent of order. Use the same
canonical JSON read/write rules above for `MixPlan`; new files write only
`ApplyAcousticMatch`. `MixPlanBuilder` receives resolved values and never
resolves project settings itself.

Retain CLI aliases and TUI behavior. Exercise settings mappers, saved plans,
requests, SDK, CLI, UI, export manifests and lip synthesis. Compile an old
source caller with warnings as errors and run a prebuilt old client against
the new assemblies. Review the public API baseline.

### Visual gate and receipt scope

Extend the shared receipt with a visual evidence state independent of
eligibility. Use the following table for **all acoustic modes through 2A**.

| Pan | Selected revision | Visual evidence | Revision and offset inputs |
| --- | --- | --- | --- |
| Off, mode Legacy or LocalEqV1 | Any | `NotRequested` | null and rational 0/1, no read or probe |
| On | None | `NoRevision` | null and rational 0/1, no read or probe; per-clip association is `NoVisualMap` |
| On | Valid | `Loaded` | Verified revision and cached audio origin offset |
| On | Selected but unusable | Required pan failure | No successful render or reusable receipt |

`VisualEvidenceState` is a render-level field. `VisualAssociationStatus` and
`VisualPoolingEligibility` on each clip are nullable. With `NotRequested` or
`AuxiliaryUnavailable`, leave them null. With `NoRevision`, the requested
resolver reports `NoVisualMap` and visual pooling is `NotEligible`. With
`Loaded`, preserve the exact pan resolver values. Never synthesize
`NotEligible` from a loader that was not requested. Mark acoustic scope
`Clip`. No span claims applied EQ, wet values or pooling in these phases.
`VisualEvidenceState` describes the pan visual loader. Phase 2B.1's optional
pooled lookup has a separate `MixAcousticVisualEvidence.State`, so both
evidence outcomes can be represented independently.
The persisted evidence states are `NotRequested`, `NoRevision`, `Loaded`,
`AuxiliaryUnavailable` and `LegacyUnspecified`. A required pan failure is a
structured failed-stage result with no reusable `MixRenderReceipt`.

### Receipt schema and acoustic Phase 1 fields

Pan Phase 2 introduces `MixRenderReceipt.SchemaVersion = 1` and the
render-level visual evidence state above. Acoustic Phase 1 writes
`SchemaVersion = 2`. Pan curve math and spectral algorithm versions are
independent fields and version counters. Schema 2 also adds render-header
`FingerprintFormatVersion`, `AcousticPipelineVersion`, `ReuseDisposition`,
the canonical `FingerprintInputs` record and its `InputFingerprint` digest.
Increment the acoustic pipeline version when DSP, calibration interpretation,
quality gates or acoustic eligibility semantics change with identical inputs.

Schema 2 adds these exact `MixClipAcousticReceipt` fields, with unavailable
measurements null and enums serialized by stable names. Reason codes are
stable machine codes, never localized or raw exception messages. Durations
and measurements are finite `double?`; frame counts are nonnegative
`long?`; version identifiers and reason codes are `string?`.

The persisted root receipt is versioned by schema. Readers normalize it into
one in-memory superset; writers emit only the fields required by the schema
being written:

| Root field | Schema 1 | Schema 2 | Schema 3 |
| --- | --- | --- | --- |
| `SchemaVersion`, `FingerprintFormatVersion` | Required, `1`/`1` | Required, `2`/`2` | Required, `3`/`2` |
| `PanPipelineVersion`, `VisualMapRevisionId`, `PanMappingOptionsSha256` | Nullable, normalized when pan is off | Same | Same |
| `AcousticPipelineVersion` | Absent, reads null | Nullable; required when acoustic matching is enabled | Same |
| `VisualEvidenceState`, `AudioStartOffsetFromVideoOrigin`, `OutputChannelCount`, `RestoreOriginalPan`, `ApplyAcousticMatch` | Required | Required | Required |
| `InputFingerprint` | Required string; digest or `INCOMPLETE:1` sentinel | Nullable digest; null when incomplete | Same |
| `FingerprintInputs` | Absent, reads null | Nullable `MixReceiptFingerprintInputV2`; required for reuse | Same |
| `ReuseDisposition` | Absent, reads null and never reusable | Required | Required |
| `FitResults` | Absent, reads null | Required array, possibly empty | Same |
| `AcousticVisualEvidence` | Absent, reads null | Absent, reads null | Nullable; non-null only for an auxiliary pooled lookup |
| `Clips` | Required | Required | Required |

Each schema 2 `FitResults` entry is a `MixFitResultReceipt` with `ClipId`,
`SegmentId`, `RecipeDigest`, `Decision` (`Bypass`, `Compress` or
`Truncate`), `Status` (`Reused`, `Materialized`, `Bypassed` or
`FailedOriginalRetained`), `OriginalTakeSha256`, `OriginalFrameCount`,
`OriginalSampleRate`, nullable `MeasuredFittedSha256`,
`MeasuredFittedFrameCount`, `MeasuredFittedSampleRate` and `Tempo`,
paired nullable Int64 `MeasuredAudibleStartFrame` and
`MeasuredAudibleEndFrame` (half-open output mix frames after placement
and clipping, including bypass or original retained, null if inaudible),
`BackendId`, `BackendVersion`, `BackendArtifactDigest` (planned), nullable
`ActualEngine` and `UsedFallback` from the stretch result (preserved on
cache hits, null without a result), and nullable
`FailureClass` and `ReasonCode`. Frame counts here are audio sample frames
at the stated sample rate, never STFT frames.

| Field | Meaning |
| --- | --- |
| `RequestedMode` | Configured mode, including when disabled |
| `EffectiveMode` | `Off`, `Legacy`, `LocalEqV1` or `PooledEqV1` actually selected; Phase 2A rejects pooled mode |
| `Scope` | `Clip` for Phase 1; `None` when disabled |
| `SpectralStatus`, `SpectralReasonCode`, `SpectralFailureClass` | Applied, skipped, fallback or disabled with stable reason and failure class |
| `SpectralAlgorithmVersion`, `SpectralCalibrationVersion` | Exact algorithm and frozen calibration identifiers |
| `ReferenceVoicedFrameCount`, `TakeVoicedFrameCount` | Frames accepted by each voiced mask |
| `ReferenceVoicedSeconds`, `TakeVoicedSeconds` | Accepted support duration for each side |
| `SpectralWetRatio`, `SpectralLsdBeforeDb`, `SpectralLsdAfterDb` | Applied wet and measured dB-domain LSD |
| `RequestedRmsCompensationDb`, `RmsCompensationDb`, `PreRoomHeadroomDb`, `CompensationLimitReasonCode` | Desired and applied compensation, available headroom and limiting cause |
| `GainLimitApplied`, `AppliedGainMinDb`, `AppliedGainMaxDb`, `LimitReasonCode` | Whether and how the curve was bounded |
| `RoomToneStatus`, `RoomToneReasonCode`, `RoomToneFailureClass`, `RoomToneAlgorithmVersion`, `RoomToneCalibrationVersion`, `RoomToneWetRatio` | Independent room stage outcome and provenance |
| `FallbackFromMode`, `FallbackToMode`, `FallbackReasonCode` | Requested path, actual replacement and stable cause; all null without fallback |

The receipt enum and nullability contract is:

```csharp
public enum EffectiveAcousticMatchMode
{
    Off = 0,
    Legacy = 1,
    LocalEqV1 = 2,
    PooledEqV1 = 3,
}

public enum AcousticFailureClass
{
    Deterministic = 0,
    Retryable = 1,
}

public enum AcousticProcessingScope
{
    None = 0,
    Clip = 1,
    Span = 2,
}

public sealed record MixClipAcousticReceipt(
    AcousticMatchMode RequestedMode,
    EffectiveAcousticMatchMode EffectiveMode,
    AcousticProcessingScope Scope,
    MixAcousticStageStatus SpectralStatus,
    string? SpectralReasonCode,
    AcousticFailureClass? SpectralFailureClass,
    string? SpectralAlgorithmVersion,
    string? SpectralCalibrationVersion,
    long? ReferenceVoicedFrameCount,
    long? TakeVoicedFrameCount,
    double? ReferenceVoicedSeconds,
    double? TakeVoicedSeconds,
    double? SpectralWetRatio,
    double? SpectralLsdBeforeDb,
    double? SpectralLsdAfterDb,
    double? RequestedRmsCompensationDb,
    double? RmsCompensationDb,
    double? PreRoomHeadroomDb,
    string? CompensationLimitReasonCode,
    bool? GainLimitApplied,
    double? AppliedGainMinDb,
    double? AppliedGainMaxDb,
    string? LimitReasonCode,
    MixAcousticStageStatus RoomToneStatus,
    string? RoomToneReasonCode,
    AcousticFailureClass? RoomToneFailureClass,
    string? RoomToneAlgorithmVersion,
    string? RoomToneCalibrationVersion,
    double? RoomToneWetRatio,
    AcousticMatchMode? FallbackFromMode,
    AcousticMatchMode? FallbackToMode,
    string? FallbackReasonCode);
```

`RequestedMode` is always the configured enum, including while disabled.
`EffectiveMode` is `Off` when disabled. In that case `Scope` is `None` and
stage outcomes are `Disabled`; stage measurement, version, limiting and
fallback fields are null. For an enabled stage that did not run, retain its
status and stable reason/failure class while stage measurements stay null.
For a stage that ran, report actual measurements; a limiter reports
`GainLimitApplied = false` when checked but not needed, and `true` with
limits/reason when applied. `Scope` is `Clip` through Phase 2A and `Span` for
Phase 2B pooled spectral outcomes. Room-tone stays clip-scoped.

`MixRenderReceipt` also adds render-wide `ReuseDisposition` with
`Reusable`, `RetryRequired` and `IncompleteInputs`. Schema 2 writes the
`FingerprintFormatVersion = 2` canonical record described below.

For schema 2, spectral and room stages are clip-scoped. Phase 2B.1 adds
span-level evidence in schema 3 without reinterpreting these clip fields.
Schema 1 reads as schema 2 with `RequestedMode = Legacy`, effective mode
`Off` or `Legacy` derived from the old enable flag, and `Scope = None` or
`Clip` to match. Preserve `SpectralStatus`, map the schema 1 stable
`SpectralReason` to `SpectralReasonCode`, and map `SpectralWet` to
`SpectralWetRatio`. Preserve historical LSD with its original units in the
source receipt. Populate `SpectralLsdBeforeDb` and `SpectralLsdAfterDb` only
for a documented match to the Phase 0 metric. Legacy natural-log distances
or unknown units leave those fields null. Preserve `RoomToneStatus`, map `RoomToneReason` to
`RoomToneReasonCode` and `RoomToneWet` to `RoomToneWetRatio`.
Set algorithm/calibration versions, voiced support, compensation, limits,
failure classes and fallback fields null because schema 1 did not record
them. Preserve existing schema 1 visual state and clip values. When
`RestoreOriginalPan` is false, normalize pan version, options hash and map
revision to null and offset to 0/1. When pan is active, preserve its schema 1
header values as historical diagnostics; they do not make its V1 digest
reusable.
If a historical schema 1 receipt lacks `VisualEvidenceState`, use
`LegacyUnspecified`; do not infer that the map was loaded from `NoVisualMap`
or `NotEligible`. Keep its format 1 digest as historical data, set
`FingerprintInputs = null` and `ReuseDisposition = IncompleteInputs`, and
force one rerender before reuse. New writes use schema 2 and format 2.
Receipts without any schema 1 mix receipt remain ordinary legacy manifests.
Schema 2 reads as schema 3 with `SpanEvidenceState = LegacyUnspecified` and
an empty span array; it does not claim that no spans were eligible. New
schema 3 writes use `NotRequested` when pooled span resolution did not run
and `Captured` when it ran and recorded every evaluated span.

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

Every skipped stage has a stable reason and a `Deterministic` or `Retryable`
failure class. Missing artifacts, measured insufficiency, and
known conflicts are deterministic when their complete inputs are hashed.
Transient reads, artifact-store outages and environment-dependent DSP
failures are retryable. Cancellation has no reusable receipt. A manifest with
a retryable stage outcome uses `ReuseDisposition = RetryRequired`; the
resume evaluator must reject it even when the fingerprint matches. If any
required content hash is unavailable without a retryable cause, use `IncompleteInputs`. A deterministic
skip can be reused only when its evidence and active mode are complete in the
fingerprint.

### Fingerprint and resume

Use one versioned `MixReceiptFingerprintInputV2` record and one hash routine
for `DubbingExecutionSnapshot`, preview, `ExportStageHandler` and
`ExportManifest.MixReceipt`. The record is created by a shared application
builder from resolved effective options and the frozen plan with fit recipes.
Domain owns its immutable primitive value types and deterministic canonical
encoding. `MixRenderReceipt.ComputeInputFingerprint(input)` is the only hash
entry point. Format version 2 supersedes the six-input pan fingerprint. A
manifest with only the older fingerprint is readable for history but must
rerender once before it can be reused.

The root record has this exact field shape; nested records are immutable
Domain value types:

```csharp
public sealed record MixReceiptFingerprintInputV2(
    int FingerprintFormatVersion,
    bool ApplyAcousticMatch,
    AcousticMatchMode? EffectiveAcousticMode,
    int? AcousticPipelineVersion,
    bool RestoreOriginalPan,
    int? PanPipelineVersion,
    string? PanMappingOptionsSha256,
    Guid? VisualMapRevisionId,
    MixVisualEvidenceState PanVisualEvidenceState,
    RationalValue AudioStartOffsetFromVideoOrigin,
    MixRenderFormatFingerprintInput RenderFormat,
    MixRenderControls Controls,
    MixAcousticConfiguration? AcousticConfiguration,
    ImmutableArray<MixArtifactFingerprintInput> Artifacts,
    ImmutableArray<MixSpeechClipFingerprintInput> SpeechClips,
    ImmutableArray<MixAcousticReferenceFingerprintInput> AcousticReferences,
    ImmutableArray<MixTimelineMediaFingerprintInput> TimelineMedia,
    ImmutableArray<MixDuckingFingerprintInput> PlannedDuckingRegions,
    Guid? AcousticEnvironmentRevisionId,
    ImmutableArray<MixAcousticSpanFingerprintInput> AcousticSpans,
    ImmutableArray<MixPoolFingerprintInput> Pools,
    MixAcousticVisualEvidence? AcousticVisualEvidence);
```

`FingerprintFormatVersion` is exactly `2`. `EffectiveAcousticMode` and
`AcousticPipelineVersion` are null when matching is disabled; the enable bit
remains included so toggling changes the digest. When matching is enabled,
the effective mode and active pipeline version are required. The pan fields
are required only when `RestoreOriginalPan` is true; otherwise pan version,
options hash and map revision are null, `PanVisualEvidenceState` is
`NotRequested`, and offset is exactly 0/1.
`AcousticVisualEvidence` is null except when pooled mode requests optional
visual input. It contains the selected revision (nullable), typed visual
evidence state, stable unavailable cause and failure class (when unavailable),
and verified offset (nullable unless loaded), as defined in the Phase 2B.1
specification.

`AcousticEnvironmentRevisionId` is null and `AcousticSpans` is empty unless
pooled mode is active. In pooled mode, `AcousticSpans` contains one entry for
every planned evidence interval, including intervals without a pool, so an
assignment or mapping change cannot escape invalidation merely because no
pool was formed. Each `MixAcousticSpanFingerprintInput` contains clip and
span IDs; source bounds and nullable predicted output bounds with uncertainty; speaker
evidence revision and digest; environment assignment IDs, scope,
channel-profile key and provenance; visual status and visual pooling
eligibility; speech-map kind, status and anchor digest; nullable pool-key
digest; synthesis-key digest or missing-field reason; alignment producer identity, artifact hash or absence, and coverage gate version; and quality-gate version and evidence digest. These are inputs
available before materialization. Use source-based IDs and explicit unknown
bounds where necessary. Measured coverage and any later splits reference
their planned parent in the receipt. Qualified donors, contribution/receive/
local decisions, selected path, curve identity and downgrades are realized
outcomes recorded only in the receipt, never in the fingerprint. Use the [planned interval identity rules](acoustic-matching-phase-2b1.md#planned-interval-identity)
for field types, ID derivation and null ordering.

`Controls` contains source, dubbed speech, background and ducking gains,
loudness policy and target, output extent, normalization policy and mix
order. `AcousticConfiguration` is null when disabled. Otherwise include
active spectral and room algorithm versions, calibration IDs and content
hashes, effective parameters, gate versions and quality evidence revisions
and hashes (including transcript overlaps and separation evidence). Record
explicit absence for optional evidence. Include selected visual content
hashes in Artifacts when available and required for a loaded revision.

The full-plan digest describes the requested render before materialization.
Use original take hashes, fit recipes and source anchors. Include every
potentially compatible pooled candidate that could affect eligibility, only
in pooled mode; candidate membership is determined from identity,
environment, voice-key and mapping inputs, not from post-analysis donor
qualification. Record actual fitted hashes, qualified/selected donors,
eligibility decisions, mapped bounds and realized curves as receipt results. Preview projects the same inputs under the shared preparation rules.

The V2 record covers all mix-affecting inputs:

| Record section | Canonical contents |
| --- | --- |
| Versions and controls | Fingerprint format version; active pan and acoustic pipeline versions; resolved enablement and mode; output sample rate, channel layout and mix format |
| Pan evidence | When pan is enabled, options hash, map revision, visual evidence state and exact rational audio offset. When disabled, pan version, options hash and revision are null, evidence is `NotRequested`, and offset is 0/1 |
| Source artifacts | Verified hashes for normalized source, original mix, vocal stem and ambiance stem when their contents affect the render |
| Speech takes | Stable clip/segment IDs, original intervals, planned placement, gain/fade inputs, original take hash and fit recipe |
| Acoustic references | Exact source sample windows, source/stem alignment, resampler version, analysis rate, channel layout and spectral aggregation rule; legacy room-convolution source hash and exact pre-roll sample window when active |
| Background and timeline media | Content hashes, stable IDs, source ranges, placement, gain, channel mapping and loop/trim behavior for background, ambiance and media clips |
| Ducking | Ordered duck regions, source/trigger identity, start/end and lead/tail, mix gain and algorithm version |
| Environment, spans and pools | When pooled mode is active, environment revision/assignments, every planned interval's evidence/mapping inputs, scope, channel-profile revision, speaker evidence, speech-map anchors, potentially compatible candidate membership and synthesis keys |

Nested value contracts are fixed as follows. `MixRenderFormatFingerprintInput`
contains sample rate, output channel layout, sample encoding and mix-format
version. `MixArtifactFingerprintInput` contains a stable artifact role, a
`Present`/`Absent` state and SHA-256. `Present` requires a verified hash;
`Absent` requires a null hash. A required artifact whose hash is unknown
returns an `Incomplete` build result and produces no fingerprint record.
Unknown is never serialized as absent or as a null hash. Speech-clip values
contain stable clip and segment IDs, original half-open intervals,
planned start/duration, gain/fade inputs, original take identity and fit
recipe. The nested fit recipe includes `CapabilityDigest` as a nullable
lowercase SHA-256 hex string in the canonical input and `RecipeDigest`.
Require it whenever backend selection affects fitting. Encode null for a
bypass independent of capability. Discovery failure for an active fit
leaves identity incomplete and retryable. Include synthesis keys or typed missing-field reasons only for
pooled mode. Acoustic-reference values contain the
exact planned half-open source-frame interval, source/stem alignment, resampler
version, analysis rate, channel layout, downmix/aggregation rule and declared
filter support. When legacy room convolution is active, include its source
artifact identity and exact half-open pre-roll frame interval here.
Timeline-media values contain stable ID, verified artifact
identity, source interval, placement, gain, channel mapping and loop/trim
behavior. Ducking values contain trigger/source identity, ordered start/end,
lead/tail, gain and algorithm version. Pool values contain the canonical
pool-key digest, environment and assignment revisions, scope, channel-profile
revision, speaker evidence revisions, speech-map anchors, ordered
potentially compatible candidate membership and gate/algorithm versions.
They do not contain qualified-donor or selected-path outcomes. Collections
preserve multiplicity; their required ordering is specified below.

This record covers background, ambiance, media-clip and ducking-region
content. Existing export gating separately covers downstream container,
subtitle and encoder choices. Reuse verified artifact hashes where available.
A path, revision label or declared dependency without a verified content
hash is insufficient. Missing required hashes prevent reuse under the precedence below.

Canonical encoding uses ordinal field order, explicit nulls, invariant
numbers, exact rational offsets and deterministic collection ordering. Sort
artifacts by stable role; speech clips by clip ID then segment ID; reference
windows by clip ID, source start frame, end frame and artifact role; timeline
media by stable media ID then timeline start and source range; duck regions by
timeline start, end and trigger ID; pools by pool-key digest, with members by
the planned interval order and then evidence version. Keep
all repeated entries. Preserve order where it changes audio. Encode GUIDs as
RFC 4122 bytes, integers and IEEE-754 finite doubles little-endian, strings
as UTF-8 with a byte-length prefix, and rational values as signed numerator
plus positive denominator. Explicit nulls have a distinct tag from empty
values. Exclude timestamps, warnings, cache hits, raw exception text and
inactive DSP settings.
`PanMappingOptionsSha256` and pan pipeline version are null whenever pan is
off. Changing inactive pan defaults does not invalidate reuse. A pooled mode
may independently include its active visual evidence state, revision and
offset.

`DubbingExecutionSnapshot.CaptureExecutionSnapshot` stores the reserved
`INCOMPLETE:2` sentinel until the complete input record is resolved. This
sentinel is not a hash and can never match. `DubbingPipelineEngine` replaces
it with the complete V2 digest before resume assessment. `PreviewMixWorkflow`
uses the same builder and record. Every direct `ExportStageHandler` call
uses that builder, including calls outside `DubbingPipelineEngine`. If the
record cannot be completed, the handler may render but marks the manifest
non-reusable. On a complete build, `ExportManifest.MixReceipt` stores the same complete canonical
record and digest. `StageArtifactResumeEvaluator` remains pure and accepts
reuse only for a complete V2 digest matching the snapshot and a reusable
receipt.

Reject unknown or unsupported configured modes before preparation, even
when disabled. This is an explicit downgrade-compatibility decision: an older
build must not silently render a project configured for a newer acoustic
algorithm merely because the enable toggle is currently off. Classify every skip and fallback cause. Reduce all fit,
auxiliary, span and stage outcomes in this order. Any retryable cause wins
(`RetryRequired`), otherwise missing inputs yield `IncompleteInputs`, otherwise
use `Reusable` only after successful completion. Independently store null
inputs and digest whenever incomplete. Never resume a missing or invalid
receipt, including a legacy manifest without a digest.

## 4. Phase 2A — local spectral candidate

### Signal contract

The matcher reads the original vocal-stem interval and the complete rendered
take. The take's natural duration is preserved. No source-to-take affine
stretch is inferred from the ratio of transcript and TTS durations. If an
actual time-stretch was performed, its explicit fit metadata is recorded;
otherwise the local spectral estimator compares whole eligible voiced-frame
distributions and does not claim temporal phoneme alignment.

Reference and take are converted to the candidate's explicit analysis sample
rate by a deterministic anti-aliased polyphase windowed-sinc resampler. Equal
rates bypass resampling. Its coefficient version, delay and crop convention
are part of the algorithm version. Source read intervals are half-open and
converted to integer frames with floor at the start and ceil at the end,
then bounded by the declared analysis guards. Resampling may read only its
declared filter support beyond the semantic interval.

For mono references, analyze the mono channel. For stereo references, compute each channel's STFT
and average channel powers before estimating the envelope. Do not time-domain
downmix, since that can cancel out-of-phase speech. Unsupported reference layouts skip with a stable reason.
Preserve the renderer's existing mono take decode, even for stereo
take files. Analyze and correct that mono signal, pass mono through room
processing and apply pan once for stereo output. Mono output ignores pan.
Stereo take preservation requires a future channel and pan contract.

All matching, LSD and known-transfer tests use the same versioned common
band. Its lower edge is the greater of the configured lower edge and the
lowest reliably resolved analysis bin. Its upper edge is the lesser of the
configured upper edge and the highest valid bin below both signal Nyquist
limits. Edge-bin exclusions, window/hop durations, FFT rounding, cepstral
cutoff, padding, voiced mask and weighting are frozen in the calibration.
Numerical band edges and support thresholds remain subject to Phase 0.

### Evidence and transfer estimation

1. Use the Phase 0 quality evidence contract. Audio proxies must have labeled
   support and a false-skip budget. Known overlap, clipping and measured
   separation failure veto the affected frames. Missing separation metadata
   remains unverified for pooling. Audio-only local EQ is eligible only when
   its own versioned gate meets held-out false-skip and listening budgets.
2. Select voiced frames independently on each side. Estimate the source
   noise floor from annotated or detected non-speech intervals with recorded
   provenance. When no usable interval exists, mark the noise estimate
   unverified and apply the measured local gate. Record exact accepted frame
   support and every rejection reason.
3. Compare distributions without simultaneous phoneme assumptions. Compare
   the selected stratification against both unweighted and gain-only
   controls. Stratification based on channel-dependent features passes only
   if the known-transfer recovery gate succeeds, including a channel-filtered
   reference and a take with different spectral tilt.
4. Remove broadband level independently from both envelopes. Derive the
   smoothed reference-minus-take curve in dB over the shared band. Constrain
   the curve's adjacent-bin slope per octave using a calibration parameter.
   Use the same frequency grid and curve for all frames in a clip.
5. Wet blending interpolates the correction in dB. For each bin, multiply
   the estimated curve by wet, convert that dB gain to linear amplitude and
   apply it to the complex STFT coefficient before overlap-add. Do not
   crossfade a processed waveform against dry audio. The wet ceiling, gain
   bounds, slope bound, smoothing and wet law are versioned calibration
   parameters. No value is chosen before Phase 0 measurement.
6. A known-transfer fixture is a hard gate before tuning or promoting the
   candidate. Measure recovered-vs-known gain error over supported bins,
   impulse alignment, passband group delay and end-to-end speech preservation
   at both sample rates and channel layouts. Freeze tolerance and minimum
   support before comparing candidate stratification methods.

### Level and timing behavior

Compute level compensation as one constant for the entire clip from the
complete accepted voiced-frame set. Form the union of accepted voiced sample
intervals, count each sample once, and calculate ordinary RMS over that
union for both dry and EQ output. Do not use a moving window or duplicate
overlapping STFT samples in the RMS sum. Apply the
compensation after spectral EQ and before room convolution, pan, mix and
range peak normalization. Desired compensation is dry voiced RMS minus EQ
voiced RMS in dB, constrained by the calibrated compensation bounds and the
remaining pre-room true-peak headroom. Define headroom as the configured
pre-room true-peak ceiling minus the EQ output's measured true peak using a
versioned oversampled reconstruction. Record requested and applied gain and
whether headroom limited it. Room and final-mix peak checks remain separate.

Preserve take length and direct-path timing. Compensate known resampler and
STFT algorithmic delay before crop. Test impulses with forced curves and
aligned speech through the full spectral path. Freeze maximum direct-path
lag and group-delay tolerance from Phase 0. Reflective room tails are not
part of the spectral stage's direct-path alignment metric.

Before parameter sweeps, add acceptance tests for deterministic resampling
and exact frame boundaries, stereo anti-cancellation, common-band selection,
bounded curve slope, dB wet interpolation, constant voiced-window RMS
compensation and pre-room headroom limiting. For preview, inspect plan
metadata, materialize intersecting takes and required reference windows,
include only declared resampler/STFT support, prior room tails and prior dry
activity needed for ducking. Analyze complete participating clips so seeking
does not change their curves. Cache by the preview closure key,
verify cold/warm equivalence, and use range-read instrumentation to prove
unrelated audio is never read.

## 5. Merge and qualification checks

- **Phase 0** — reproduce hashes and metrics on repeat runs, reject tampered
  fixtures and verify that missing observations cannot pass gates.
- **Shared preparation** — compare preview, direct export and pipeline export
  for missing durations, successful compression, bypass, stretch failure
  and cancellation. Verify a resume hit performs no stretch. Compare fitted
  hashes, pan links and pre-normalization samples on the same slice. Vary
  range alone and require only the preview key to change. Exercise combined
  retryable and incomplete outcomes and legacy LSD without known units.
- Replace a take after a preflight hit and require a fresh export decision.
  Verify planned atempo reuse, runtime substitution rejection, unchanged
  pre-fit ducking and preview reuse after an unrelated take changes.
- Exercise every mutation source, restart with stale persisted content,
  V1 non-reuse, filter installation/removal, rejected engine diagnostics
  and fit manifest loss. Compare projection bytes across entry points.
  Mutate range, normalization scope and off-window dependencies separately.
  Verify measured compression cannot rewrite planned ducking. Round-trip
  audible bounds and vary only the capability digest. Pin range-root and
  member ID vectors under reordered inputs. An off-range peak changes
  FullOutput identity and gain even with a cached peak artifact. Confirm
  RangePeak excludes that contributor when otherwise unrelated.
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
