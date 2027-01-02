# Acoustic matching Phase 2B.1 data and eligibility contract

**Status — implementation contract.** This specification fixes the data model,
resolution rules and eligibility behavior for pooled acoustic EQ. It does not
choose audio-quality thresholds, filter limits, fades or other DSP values.
Those values must be measured under the [Phase 0 specification](acoustic-matching-phases-0-2a.md).
The roadmap remains the authority for release sequencing.

Phase 2B.1 ships dormant production data contracts, the deterministic
resolver, assignment-import validation, receipt/fingerprint serializers and
the auxiliary visual loader, exercised through the lab and fixture harness.
Production workflows must not expose `PooledEqV1`, invoke the auxiliary
loader, consume span plans in the renderer, or write schema 3 receipts until
Phase 2B.2.
Production readers may accept schema 3 for forward compatibility and lab
fixtures, but production writers continue to emit schema 2 and project
settings reject `PooledEqV1` selection until Phase 2B.2. Phase 2B.2 may apply a pool only after Phase 0 has qualified its
audio evidence and numerical limits. A shot-derived environment never claims
that two shots share a room.

The effective algorithm mode is versioned independently from the existing
enable toggle:

| Mode | Spectral stage | Room stage |
| --- | --- | --- |
| `Legacy` | Existing segment matcher | Existing snippet convolution |
| `LocalEqV1` | Qualified audio-only local EQ or dry skip | Existing snippet convolution |
| `PooledEqV1` | Qualified pool, then eligible local EQ fallback, then dry skip | Existing snippet convolution |

Missing mode continues to mean `Legacy`, including for existing projects.
`LocalEqV1` and `PooledEqV1` require explicit opt-in. `PooledEqV1` is a
reserved mode until Phase 2B.2 qualifies it. Phase 2B.1 exposes only the
resolver plan in the lab and does not allow the project to select this mode.
Once exposed, a selected but unsupported mode fails validation and never
silently falls back to `Legacy`. The enable toggle off bypasses both stages
for every supported mode. Phase 2B does not change room processing.

## 1. Identities and immutable inputs

### 1.1 Speech identity

The pool speaker key is the stable project speaker ID carried by the accepted
transcript or a reviewed speaker assignment. Preserve the identity source and
revision. Valid provenance is an accepted transcript speaker assignment
revision or a reviewed speaker-identity binding revision. Preserve the
assignment ID. If both sources exist and disagree, identity is conflicted.
Missing, disputed or conflicting identity is unresolved. A face-track ID,
clip ID, provider name, or matching voice sound alone is not a speaker
identity.

The synthesized voice key is a versioned canonical tuple:

| Field | Canonical value |
| --- | --- |
| Provider | Stable provider ID plus provider revision, or a versioned provider immutability attestation ID |
| Model | Stable model ID plus immutable version or artifact digest |
| Voice | Stable voice or enrollment ID plus its revision |
| Language | Canonical BCP 47 language tag used for synthesis |
| Sample rate | Synthesized take sample rate in Hz |
| Channel layout | Canonical synthesized channel layout |
| Generation settings | SHA-256 of canonical, sound-affecting generation options |
| Pre-EQ render path | Versioned digest of transformations before acoustic EQ |

The pool key is exactly

`AcousticPoolKey = (SpeakerId, EnvironmentId, EnvironmentScope, ChannelProfileKey, SynthesizedVoiceKey)`.

Take content hashes identify donor membership and invalidate caches. They are
not a substitute for the synthesis key. A recipient with the same complete
key can use the qualified curve without donating enough frames of its own.
If any key field is unavailable or differs, there is no compatible pooled
curve.

The key is complete only when every field is known. Generation settings are
the effective sound-affecting settings after provider defaults are resolved
by the provider adapter; unknown defaults make the key incomplete. Missing
provider, model, voice or generation identity cannot match another missing
value. Such takes may use eligible local EQ or dry output, but cannot donate
to or receive from a pool.

### 1.2 Environment assignments

Persist assignments as a versioned `AcousticEnvironmentRevision` containing
ordered `AcousticEnvironmentAssignment` records. The revision has a stable
revision ID and schema version. Each assignment has:

| Field | Contract |
| --- | --- |
| Assignment ID | Stable ID within the revision |
| Speaker ID | Required stable project speaker ID; assignments are speaker-specific |
| Environment ID | Required for `Assign`; null for `ExplicitUnknown`. Equal IDs explicitly identify a shared context |
| Environment scope | `Room` or `ChannelOnly` for `Assign`; null for `ExplicitUnknown` |
| Channel profile key | Stable profile ID, revision and kind (`Direct`, `Telephone`, `Radio`, `Other` or `Unknown`) for `Assign`; null for `ExplicitUnknown` |
| Source interval | Half-open interval `[start, end)` on normalized source-audio time |
| Provenance | `ExplicitReviewed` or `ShotDerivedProvisional` |
| Resolution | `Assign` or `ExplicitUnknown`; the latter blocks provisional filling |
| Replaces shot-derived | Whether an explicit assignment replaces provisional coverage for the speaker/shot interval it governs |
| Evidence reference | Distinct reviewed decision ID for explicit entries; source revision and shot ID for shot-derived entries |

For `Room` scope, the environment ID identifies a room or acoustically
consistent space, while the channel profile identifies the recording path.
For `ChannelOnly` scope, the environment ID identifies the channel context
itself. Telephone and radio use this scope when the physical room is unknown.
Channel-only contexts never imply a room or reverberant response. `Unknown`
scope or channel kind may be recorded for diagnosis but cannot qualify pooled
EQ. Channel profile IDs and revisions must match exactly.

Assignments never use a speaker-wide room default. No implicit nearest-shot,
nearest-segment or gap filling is allowed. A gap resolves to unknown. Multiple
speakers can have overlapping assignments. One speaker can have more than one
environment assignment in the same shot.

An explicit reviewed assignment takes precedence over a shot-derived
provisional assignment over its own interval. The remainder of the shot
remains provisional unless the explicit assignment sets
`ReplacesShotDerived` for that speaker and shot or an `ExplicitUnknown`
assignment covers the remainder. `ExplicitUnknown` is a reviewed statement
that the environment is not established; it blocks provisional filling and
cannot qualify pooled EQ. Equal-priority overlapping assignments with
different environment, scope or channel values resolve as conflict. Exact
duplicate assignments are de-duplicated deterministically. Adjacent
compatible intervals may share an environment ID but retain distinct segment
provenance.

Phase 2B.1 provides the minimal producer for explicit assignments: a
reviewed CLI/API import that validates the complete revision, requires a
distinct reviewed decision ID on every explicit assignment, atomically
selects the new revision, and retains prior revisions. Revisions are stored
as immutable project artifacts with a selected-revision pointer; import
validates speaker IDs, environment/scope/channel values, interval bounds,
provenance and equal-priority conflicts before the pointer swap. Concurrent
imports use compare-and-swap on the selected revision and fail without
partial selection when it changes. Rollback is selecting a retained prior
revision, which changes the fingerprint and forces replanning. It provides
no visual editor, automatic discovery, or migration-generated assignments.
Phase 3C owns editing UX and broader project workflows.

Initially, derive a provisional `Room` environment ID deterministically from
the project ID, visual-map revision and shot ID. Speaker remains a separate
pool-key field. Environment IDs and assignments are project-scoped.
Do not coalesce these IDs across shots. This permits candidate pooling within
an individual shot while keeping reverse angles in separate pools until an
explicit reviewed assignment links them. An explicit assignment can split a
shot or assign the same environment ID across shots. A provisional ID alone
does not prove that acoustics stay constant inside the shot. Before any
provisional pool qualifies, require a measured context-consistency gate over
its donor spans. If context changes or the gate is unmeasured, reject the
provisional pool. The ID and its provisional source remain visible in plans
and receipts.

The mapping is immutable for a render. Its revision participates in the
fingerprint. Environment authoring UI and automatic discovery have separate
product decisions, described in the roadmap. The provisional
context-consistency gate must be qualified on synthetic and real fixtures
containing known within-shot acoustic changes, stable-room controls, and
performance/content variation. If those fixtures cannot distinguish context
change from voice or content, provisional pools remain unqualified.

### 1.3 Source-to-output speech time map

Resolve picture and source evidence against the original, pre-reflow transcript
interval. Do not read a vocal reference from a shifted placement timestamp.
Map eligible source sub-intervals onto the actual fitted dubbed speech with a
versioned `SpeechTimeMap` supplied with the prepared render. Its anchors are
produced from accepted transcript word timings composed with a versioned
take-alignment artifact, such as provider word timestamps or forced
alignment, and then with the recorded fit transform. The alignment artifact
revision and hash participate in the fingerprint. Reflow translates only
the output origin. It does not scale speech duration. Use the
[shared preparation workflow](acoustic-matching-phases-0-2a.md#shared-preparation-workflow).
`TailOverhangFitter` compresses the take. Preserve original and measured
fitted durations, tempo, backend and alignment metadata. Compose the
source-to-take anchors with the recorded take-to-fit transform, then add
placement. Use measured duration ratios only for a verified uniform fit.
A tempo request alone cannot establish source correspondence. Reserve
`Truncated` for actual removal of samples. A naturally longer or shorter
TTS take is not a time-stretch. Map it with validated word/phonetic alignment
anchors when available. Without those anchors, mark correspondence
`Unmapped`; do not scale the original interval to the TTS duration.

Application owns `ISpeechAlignmentProvider.ResolveAsync`. Given accepted
source timings, reviewed or versioned source-to-translation links, original
take hash, language pair and take timing revision, return an immutable
alignment artifact or `Unavailable`, `Invalid` or `RetryableFailure`.
Record producer/version, input hashes, paired anchor IDs, timebases,
uncertainty and provenance. Target timestamps alone cannot link languages.
Planning reads existing artifact metadata only. Produce new alignments
upstream and invalidate the plan when published. Materialization composes
validated anchors with the measured fit. Missing correspondence leaves
affected pieces dry. Transient failures also force retry. Phase 2B.2 requires
a qualified producer for each enabled fixture class and language pair.
Measure unmapped voiced duration and coverage loss against standalone local EQ.
Zero voiced support yields null coverage and `AlignmentNoVoicedSupport`.
Reserve `AlignmentCoverageBelowGate` for defined coverage below the floor.

#### Alignment production and acceptance

In Phase 2B.2 the Application alignment coordinator schedules work after
take acceptance or a change to any key input for enabled pooled projects.
On first opt-in, project reopen and explicit retry it reconciles missing
work upstream. Apply these entry-point rules before `PlanMixAsync` for
both direct calls and pipeline workflows.

- Preview snapshots published artifacts for its candidate dependencies.
  The coordinator queues or joins missing eligible work without waiting
  for provider completion. It reports `Pending` as a scheduling state.
  While correspondence is pending, render affected spans dry with
  `AlignmentPending`. Exclude pending donors and select remaining paths
  normally. Show a non-blocking alignment-pending warning and mark the
  preview `RetryRequired` with no cache insertion. Keep already published
  evidence usable. Publication triggers normal generation invalidation.
  A subsequent preview uses the new evidence.
- Export awaits reconciliation of all active candidate dependencies
  before planning or assessing resume. Expose alignment progress and
  cancellation. Await one attempt per missing key per invocation, sharing
  in-flight work. Consume terminal outcomes under the rules below. Never
  spin on a transient failure or reuse a pending preview as export.
- Cancellation detaches the caller immediately and cancels provider work
  when no session job or other caller needs it. A cancelled caller returns
  no render or reusable receipt. Never publish partial provider output.
  Session-owned preview jobs may complete for a still-current key.
  Terminal `Unavailable` or `Invalid` outcomes have no pending warning.
  A transient failure remains retryable.

For preview, use the same conservative metadata closure as the preview
key, including full-output contributors when requested. Recheck the
generation after scheduling. Pending work bypasses cache lookup and
insertion. For dry spans awaiting alignment, `AlignmentPending` with
failure class `Retryable` takes precedence over `UnmappedSpeech`.
Use `AlignmentRetryableFailure` for transient errors and reserve
`UnmappedSpeech` for terminal missing correspondence.

Phase 2B.1 exercises this only in the lab. Coalesce requests by SHA-256
of the V2-encoded tuple in this order, prefixed by `SpeechAlignmentV1`:

- source audio hash, accepted source timings and transcript revision/hash,
  translation revision/hash and correspondence link digest,
- segment ID, original take hash, timing metadata digest or explicit absence,
  source and target language tags and timebases,
- provider ID, implementation/model digest, settings digest, anchor schema
  and uncertainty model version.

Keep placement and fit out of this pre-fit artifact. Verify cache key,
artifact digest and monotonic anchors before reuse. The coordinator calls
`ResolveAsync` on misses within the requested candidate closure. Transient provider or storage errors produce
`RetryableFailure` upstream. Carry the attempt outcome to planning, force
`RetryRequired` for degraded output and retry on the next reconciliation.
Missing prerequisites yield `Unavailable`, malformed anchors yield `Invalid`.
Planning only reads metadata and outcomes. It never starts alignment.
Propagate cancellation. Publish verified immutable bytes first, then
atomically bind the revision only if the key is still current. Discard
stale completions. A changed binding or withdrawal advances session
generation and invalidates preparation before resume. Identical hits do
not advance it.

Phase 0 freezes `MaxCoverageLossFraction` per fixture class and ordered
language pair before tuning. On the same held-out takes and voiced mask,
divide voiced duration corrected by standalone local EQ but dry in pooled
mode by all voiced duration corrected by standalone local EQ. Aggregate
durations within each cell. Count unmapped and downgraded dry intervals.
Newly corrected audio cannot cancel losses. Phase 2B.2 requires each
enabled cell to meet its frozen maximum and minimum evidence budget.
An absent threshold, zero denominator, insufficient evidence or excess
loss blocks that cell. Report numerator, denominator, loss and reasons.

The map contains the clip ID, source-audio timebase, output-mix timebase,
ordered source/output anchors, mapping kind, and per-piece mapping status.
Each anchor records nominal source and output positions, source and output
uncertainty, provenance and alignment-artifact revision. Piece uncertainty
is at least the larger endpoint uncertainty plus the versioned interpolation
error model; it never shrinks merely because anchors are dense. Anchors are
finite and strictly increasing in both time domains. The map represents the
clip after tail reflow and take fitting.

Frame domains are explicit everywhere: source bounds are sample frames at
the normalized source rate, output bounds/guards/fades are sample frames at
the output mix rate, and STFT counts use `AnalysisFrameCount` at the declared
hop. Receipt and fingerprint fields carry those domains in their names or
record definition; an unqualified frame count is invalid.

Alignment coverage is measured as mapped voiced take duration divided by
total voiced take duration, with anchor count and uncertainty distribution
reported per clip and fixture class. Phase 0 freezes the minimum coverage
and maximum uncertainty for pooled qualification. The gate is clip-scoped:
below it, no span in that clip may donate or receive pooled EQ, with reason
`AlignmentCoverageBelowGate`. Guarded span-local EQ remains available where
its own span is safely bounded. In pooled mode a wholly unmapped clip stays dry,
even when standalone local EQ could process it. Use the alignment outcome reason above.

| Mapping kind | Rule |
| --- | --- |
| Translation | Preserve source duration and shift output placement during reflow |
| Uniform fit | Affine map only for a recorded uniform time-stretch transform |
| Piecewise fit | Interpolate only between explicit adjacent anchors |
| Truncated | Map only retained source intervals; discarded source has no image |
| Unmapped or uncertain | No reference contribution or pooled application on the affected piece |

All intervals are half-open. Do not extrapolate beyond anchors, interpolate
across a discontinuity, or stretch discarded speech into retained output.
If fit metadata cannot establish correspondence, mark the piece unmapped.
Invalid, non-monotonic, overlapping or conflicting maps fail closed for
both pooled and local processing on affected pieces in pooled mode.
Standalone Phase 2A retains whole-clip estimation. Pan follows the
pan specification.

## 2. Evidence records and eligibility

Visual evidence, speaker identity, environment resolution, audio cleanliness
and speech-time mapping are independent inputs. Store each result and its
reason. Never collapse “not requested” into “not eligible,” or “unknown” into
“clean.” Eligibility is evaluated per mapped span, not from clip-level
`MixedPerSpan`, `ShotId`, pan source or pan fallback.

### 2.1 Evidence state

| Evidence | States |
| --- | --- |
| Visual load | `NotRequested`, `NoRevision`, `Loaded`, `AuxiliaryUnavailable`, `LegacyUnspecified` |
| Visual span | Existing pan resolver status and exact span bounds |
| Speaker identity | `Verified`, `Missing`, `Conflict` with source and revision |
| Environment | `Resolved`, `Unknown`, `Conflict` with assignment IDs and provenance |
| Provisional context | `Consistent`, `Inconsistent`, `Unmeasured`, or `NotRequired` with gate version |
| Speech time map | Mapping kind and `Mapped`, `Truncated`, `Uncertain` or `Unmapped` per piece |
| Audio quality | `Qualified`, `Rejected`, `Insufficient`, `Unverified` with metric version and measurements |
| Synthesized voice | Complete `SynthesizedVoiceKey` or a stable missing-field reason |

The pan plan's `VisualAssociationResolver` owns visual statuses. Acoustic
code consumes per-span `span.VisualPoolingEligibility` and preserves it. In
particular, `ConfirmedVisible` and `ConfirmedOverlap` never imply clean
audio. Map visual pooling eligibility only as visual permission:
`ContributeAndReceive` allows
donor consideration, `ReceiveOnly` forbids donation while allowing recipient
consideration, and `NotEligible` grants neither permission from visual
evidence. A separately verified identity and explicit environment can still
qualify an off-screen recipient within the loaded revision. Never use the diagnostic
clip-level `MixedPerSpan` rollup as a gate.

### 2.2 Reference contribution

Use three stages before selecting receivers.

1. Begin with the metadata candidates from §4.3. Apply the independent
   requirements below without the provisional consistency test. Group
   survivors by exact pool key as candidate donors. Freeze their guarded
   evidence before evaluating group consistency.
2. Compare candidate evidence within each provisional group. Reject the
   group on inconsistent or insufficient evidence. Explicit reviewed
   groups record `NotRequired` for this test alone.
3. Only after provisional context checks, compute stratum weights and clip caps
   over survivors, normalize within each surviving key and test aggregate support. Freeze
   each passing pool before §2.3. Neither receipt decisions nor receiver
   downgrades feed back into this process.

A span may contribute source-reference and paired take evidence only when all
of the following are true:

1. Visual evidence is loaded and that exact span is `ConfirmedVisible`.
   `ConfirmedOverlap`, off-screen, uncertain, conflict and absent visual
   evidence never contribute.
2. Speaker identity is verified and non-conflicting.
3. A resolved environment scope and known channel-profile key cover the same
   source sub-interval. A provisional shot environment may contribute only within
   that shot's own key and after the provisional context-consistency gate
   passes. The gate compares versioned room/context evidence across candidate donor
   spans after controlling for speaker, channel and phonetic strata. If the
   available evidence cannot distinguish context from voice or content, its
   state is `Unmeasured` and the provisional pool is rejected.
4. `SpeechTimeMap` maps the source sub-interval to the actual fitted take,
   and the clip passes the alignment coverage/uncertainty gate.
5. The reference and synthesized take independently pass their versioned
   clean-speech and support gates. Reject clipping, competing speech, bleed,
   separation artifacts, contaminated boundary frames, and outlier spans
   under gates calibrated on Phase 0 fixtures.
6. Both sides have comparable phonetic/acoustic-stratum support. Apply caps only in stage 3 above. Do not require frame-to-frame phoneme
   synchronization across languages.
7. The complete synthesized voice key is known.

Contributions are recorded as exact eligible source and output intervals,
quality-gate version, retained voiced support, stratum weights and clip-level
cap. Rejected frames never enter a pool. Unknown quality cannot contribute.
All numeric minimums, rejection cutoffs, guards and weight caps remain
unqualified until Phase 0 measurement.

### 2.3 Receiving a pooled curve

A mapped take span can receive a qualified pool curve only when all of these
hold:

1. Its speaker identity is independently verified, with no unresolved
   conflict. Off-screen status alone does not establish identity.
2. Its environment ID, scope and channel-profile key resolve to the pool key.
   For off-screen and `MissingSpeaker` spans this requires an explicit reviewed assignment. A
   shot-derived assignment is available only where the visual resolver
   supplied that shot's span, and its provisional context gate must pass.
3. Its complete synthesized voice key exactly matches the pool key.
4. The pool has independently qualified reference and synthesized support
   under Phase 0 thresholds.
5. The speech-time map identifies the output interval to process, and the
   clip passes the alignment coverage/uncertainty gate.

The recipient need not donate reference or synthesized frames and does not
need to pass donor clean-speech gates. It must have valid take samples and
alignment. This lets a confirmed-overlap span receive a curve without
contributing mixed reference audio. The overlap's speaker and environment
still have to be independently unambiguous for the received key.

All permitted cells still require the independent gates above. Explicit
reception requires independently verified speaker identity and an explicit
reviewed environment assignment. Missing coverage cannot override a conflict.

| Pan resolver status | Donate | Receive |
| --- | --- | --- |
| `ConfirmedVisible` | Eligible for evaluation | Evaluate |
| `ConfirmedOverlap` | Never | Evaluate, local EQ forbidden |
| `OffScreen`, `NoShot`, `NoBinding`, `MissingActivity`, `InsufficientTrackCoverage` | Never | Explicit reception only |
| `UnreviewedProposal`, `StaleBinding`, `StaleAssociation`, `Uncertain`, `AmbiguousIdentity` | Never | Deny until resolved |
| `MissingSpeaker` | Never | Only a reviewed speaker-identity binding plus explicit reviewed environment covering this span |
| `NoVisualMap`, `SourceMismatch`, absent or failed lookup | Never | Deny, preserve required pan failure policy |
| `PartialCoverage`, `CrossShot` | Clip summary only | Evaluate underlying spans individually |

Keep transcript identity as the visual resolver input. If it returns
`MissingSpeaker` without spans, partition the acoustic timeline using
independent binding and assignment boundaries and retain that status.
Only a unique, nonconflicting reviewed binding for the missing transcript
ID permits reception under all other §2.3 gates. Preserve both revision
IDs. Never synthesize visibility, donation or pan from that binding.

Unknown statuses grant no pooled permissions. Evaluate local eligibility
independently under §2.4, preserving all overlap and speaker-conflict vetoes.

Pools require qualified donors in the same render's loaded revision,
including eligible off-window donors. Apply the matrix above to coverage gaps.
A cached curve cannot replace current
donor evidence. Explicit assignments alone cannot create a pool. Pan-on
reuses the required lookup. Pan-off uses the optional lookup in §3.

### 2.4 One spectral path per span

These rules govern the Phase 2B.1 lab plan and Phase 2B.2 rendering.
Standalone `LocalEqV1` remains clip-scoped. Room convolution runs once
per clip after spectral processing. Dry below means unity spectral gain.

1. Partition at every change of evidence, mapping, speaker, environment,
   shot or channel. Map each shared edge once to the fitted timeline,
   recording nominal frame and earliest/latest plausible frames. Round
   nominal boundaries to nearest frame (ties to even), uncertainty outward.
   Cover output exactly once with half-open spans. Unmapped gaps stay dry.
   Exclude boundary uncertainty, analysis guards and filter support crossing
   an edge from estimation. Never use a rounded edge to infer continuity.
2. Evaluate donation independently under §2.2. Freeze qualified pools before
   selecting paths. A contaminated reference bars donation and local EQ but
   does not veto receiving. Apply §2.3 first. An eligible receiver selects
   exactly one compatible pooled curve even if its own reference is mixed.
3. Otherwise provisionally select local EQ only for a safely bounded span with
   clean single-speaker reference, valid take, sufficient common support
   and no speaker or competing-speech conflict. Unresolved environment or
   missing speaker ID alone permits this path. Check preliminary support using this
   span's guarded frames. Defer final estimation until §2.5 reserves transitions.
   Overlap always receives pooled EQ or stays dry. All other failures
   select dry. Never stack corrections or borrow a neighbor's local curve.
   Missing speaker ID does not by itself prove single-speaker audio: local
   EQ requires transcript non-overlap plus the versioned audio-quality gate
   to establish no known competing speech for that span; unknown competing-
   speech evidence follows the Phase 2A local false-skip policy.
4. Merge adjacent render runs only for verified continuous receiver identity
   (speaker, environment, scope, channel and voice key), identical path and
   identical curve identity, including wet policy. Local identities bind
   their exact estimation windows. Preserve all original evidence boundaries
   and decisions in receipts. Adjacency grants no eligibility.

Donation and receiving remain independent after path selection. Downgrading
a span's receiver run to dry does not remove an otherwise qualified donor
contribution from the frozen pool, and receiving a pool does not make the
span a donor.

### 2.5 Transitions and compensation

Use one time-varying log-gain envelope per bin. Between different processed
curves interpolate their wet-scaled dB corrections with complementary weights
centered on the nominal boundary. Widen the calibrated transition symmetrically
to contain the uncertainty interval. This transition replaces the endpoint
gains for its duration. Apply one gain per bin in a single spectral pass.
For processed-to-dry, finish at unity by the earliest plausible dry start.
For dry-to-processed, leave unity no earlier than the latest plausible dry
end and fade entirely inside the processed side. Dry-unity constraints win
over symmetric widening: clip or shift the transition wholly into the
processed side. If the processed run cannot contain the uncertainty-aware
transition, guards and minimum interior, downgrade it to dry. Keep dry
interiors at unity and bound STFT leakage against the frozen tolerance
before room.

Resolve transition conflicts deterministically in output sample frames.

1. Merge compatible pooled runs first. Give each provisional local run a
   distinct identity tied to its evidence interval. Reserve transitions
   from paths and identities before estimating final local curves. Treat
   different local windows as distinct even if their gains happen to match.
2. Freeze the current layout. For each processed run subtract the union of
   guards and reserved transitions from its extent. Use the longest
   contiguous remaining interior. Estimate local curves solely from their
   own remaining guarded evidence. Fail a run if its transitions cannot
   fit, its usable interior is below the frozen minimum or local support
   fails. Never shrink a required fade to rescue a run.
3. Among failing runs remove exactly one. Rank by greatest interior deficit
   (minimum required frames minus usable frames, floored at zero), then
   earliest output start, then ordinal stable span ID. A support-only
   failure with enough interior has zero deficit and uses those tie
   breakers directly. Mark that run dry
   permanently. Preserve original evidence and record the downgrade cause.
4. Rebuild affected transitions and re-estimate affected local curves
   before choosing another failure. Stop when all survivors pass. Each
   changing pass removes one processed run. A previously failing neighbor
   may now pass without ever having been downgraded. Pools remain frozen.

A local span squeezed between a pooled span and dry must fit both transitions
plus its interior or become dry.

Level-center each curve. Compute at most one bounded compensation scalar
per clip from the union of accepted processed interiors using Phase 2A RMS.
Use zero dB if support is insufficient. Multiply the scalar in dB by the
processing envelope (one across processed-to-processed transitions, zero
on dry) and check pre-room headroom on the enveloped output. Never compute
independent span boosts. If headroom fails, limit in this order: first
reduce positive compensation toward zero; then scale wet-scaled corrections
uniformly toward unity across all processed runs, down to the Phase 0
minimum wet; then skip spectral processing for the whole clip as dry with
reason `HeadroomExceeded`. Do not downgrade individual spans for headroom.
Record requested/applied compensation, wet scale and limiting reason on the
clip receipt and actual wet on each span receipt.
Freeze all numerical limits in Phase 0.

## 3. Auxiliary visual loading and fallback

Pan's loud failure contract remains unchanged whenever
`RestoreOriginalPan == true`. If the map is required by pan and unusable,
the render fails as specified in pan §6.1 and returns a structured stage
failure without a reusable mix receipt. `RequiredFailure` is an error-result
state, never a successful receipt's `VisualEvidenceState`.

When pan is off and pooled EQ is enabled and selected, visual data is
an optional donor enhancement. If a revision is selected, attempt verified
loading and the regional audio-origin probe needed to map its shots. On a
load, checksum, source-match or probe failure, discard all visual-derived
eligibility and use guarded span-local EQ or dry under §2.4. Record `AuxiliaryUnavailable`, the typed cause and the
degraded stage outcome in preview and export receipts. Emit the structured,
non-blocking warning `AcousticVisualEvidenceUnavailable` with the typed cause
and recovery hint. Do not turn this into a successful visual-pooled result
or reuse the failed map. If no revision is selected, record `NoRevision`
without probing.

The stable optional-load cause enum is `AcousticVisualUnavailableCause`:
`RepositoryMissing`, `RevisionNotFound`, `InvalidStructure`,
`ChecksumMismatch`, `SourceMismatch`, `TransientReadFailure` and
`AudioOriginProbeFailure`. `NoRevision` is a normal evidence state and has no
cause. `AuxiliaryUnavailable` requires one cause and its
`Deterministic`/`Retryable` class. Map the first five causes to
`Deterministic`; map the last two to `Retryable`. The structured warning has
exact fields `Code`, `Cause`, `FailureClass`, `RevisionId` and
`RecoveryAction`; `Code` is always `AcousticVisualEvidenceUnavailable`, and
`RecoveryAction` is one of `RestoreRepository`, `SelectOrRebuildRevision`,
`RebuildVisualMap`, `VerifySourceBinding` or `RetryOperation`. Map repository
missing to restore, revision not found to select/rebuild, invalid structure
or checksum mismatch to rebuild, source mismatch to verify binding, and
transient I/O or probe failure to retry. The warning is non-blocking and
contains no raw exception text.

```csharp
public enum AcousticVisualUnavailableCause
{
    RepositoryMissing = 0,
    RevisionNotFound = 1,
    InvalidStructure = 2,
    ChecksumMismatch = 3,
    SourceMismatch = 4,
    TransientReadFailure = 5,
    AudioOriginProbeFailure = 6,
}

public enum AcousticVisualRecoveryAction
{
    RestoreRepository = 0,
    SelectOrRebuildRevision = 1,
    RebuildVisualMap = 2,
    VerifySourceBinding = 3,
    RetryOperation = 4,
}

public sealed record MixAcousticVisualEvidence(
    MixVisualEvidenceState State,
    Guid? RevisionId,
    AcousticVisualUnavailableCause? Cause,
    AcousticFailureClass? FailureClass,
    RationalValue? VerifiedAudioOffset);

public sealed record AcousticVisualEvidenceUnavailableWarning(
    string Code,
    AcousticVisualUnavailableCause Cause,
    AcousticFailureClass FailureClass,
    Guid RevisionId,
    AcousticVisualRecoveryAction RecoveryAction);
```

Use one immutable `MixAcousticVisualEvidence` value in the render receipt and
the V2 fingerprint input. Its fields are `State`, `RevisionId`, `Cause`,
`FailureClass` and `VerifiedAudioOffset`. When pan supplies required evidence, reuse its resolver result without
another lookup. The auxiliary field is null in that case and whenever
pooled mode is inactive. For auxiliary requests, `NoRevision`
requires null revision/cause/failure/offset; `Loaded` requires a revision and
verified offset with null cause/failure; `AuxiliaryUnavailable` requires the
selected revision and typed cause/failure class with null offset.
`LegacyUnspecified` is read-only for historical receipts and cannot qualify
donors or support pooled reuse. `NotRequested` is represented by a null
receipt field, not by a value whose state could be mistaken for a failed
lookup. A non-null `MixAcousticVisualEvidence` with
`State = NotRequested` is invalid and must fail receipt validation.

Corrupt content, source-hash mismatch and invalid map structure are
`Deterministic` until their hashed revision/source inputs change. A missing
repository/configuration is deterministic for the current application
configuration. Transient file I/O and audio-origin probe failures are
`Retryable`. A retryable auxiliary failure sets `ReuseDisposition` to
`RetryRequired`, even when local EQ produced an otherwise valid file. A
deterministic degraded result may be reused when its revision, state and
cause are fingerprinted. Repairing the map changes the evidence state and
forces a rerender. Cancellation propagates and writes no reusable manifest.

If pan is off and pooled EQ is not selected, do not read visual data or probe
the offset. If both features are off, do neither. Keep cancellation distinct
from an auxiliary failure.

The optional-load outcome is a fingerprint input. `AcousticVisualEvidence`
contains the selected revision ID, typed evidence state, cause and failure
class when pooled mode requests visual data. Include the verified offset only
on success. A repair from
`AuxiliaryUnavailable` to `Loaded` must invalidate the degraded export.
Raw exception text, timing and transient diagnostics are not fingerprint
inputs. Preserve the pan fingerprint's existing inputs and gate.

## 4. Plan, receipt and cache contracts

### 4.1 Prepared span plan

Application resolves immutable inputs and prepares the dependency closure.
Domain stays pure. The renderer does not load maps, inspect project state,
assign environments or infer identity.

Each prepared acoustic span contains:

- stable clip and span IDs, half-open source and output intervals, and map
  status;
- verified speaker identity or typed missing/conflict reason;
- resolved environment scope and channel-profile key, environment revision,
  assignment IDs, provenance and provisional flag;
- exact visual span status and visual evidence state;
- donor and receiver eligibility decisions with stable reason codes;
- complete synthesis key or missing-field reason;
- local-reference dependency and, when available, canonical pool key;
- measured audio-gate inputs and gate version, without hard-coded numeric
  thresholds in the data type.

Expose separate `ContributionDecision`, `ReceiveDecision` and
`LocalEqDecision` values, each with `Eligible`, `Ineligible` or `Unresolved`
and a stable reason code. Local EQ requires §2.4's clean pair and absence of
conflict. It can proceed without verified identity or environment.
A pool can be resolved even when a specific recipient is
ineligible, and a local EQ can be eligible when no pool is resolved.

Eligibility is a resolver result. The renderer consumes it and cannot
upgrade a denied or unresolved span.

#### Planned interval identity

Use the shared V2 encoder and lowercase SHA-256 hex for IDs. Partition
each clip on sorted distinct source-frame evidence boundaries before fit.
Create one parent per nonempty atomic interval, retaining all coincident
evidence references. Reserve one additional null-source parent per clip
for output gaps without a source image. Include it even if unused.
Compute `PlannedSpanId` from the ordered tuple
(`PlannedSpanV1`, project ID, clip ID, segment ID, normalized source rate,
source start, source end). The first field is a literal domain tag.
For the single reserved parent the exact tuple is
`("PlannedSpanV1", ProjectId, ClipId, SegmentId, NormalizedSourceRate, null, null)`.
Use the clip's normalized source clock even for an output-only gap.
Placement, predictions, measured splits and eligibility do not change it.

For both ID tuples encode each nullable source bound independently as
one byte `0x00` for null with no payload, or `0x01` followed by a signed
little-endian Int64 for a known frame. Reject half-null pairs. The reserved
pair therefore contributes exactly two zero bytes. A known start at frame
zero includes its presence byte and eight payload bytes. Use V2 strings
for tags and lowercase parent digests, canonical GUID bytes for project,
clip and segment IDs, Int32 rates in Hz and Int64 nominal output frames.

In `MixAcousticSpanFingerprintInput` use `PlannedSpanId` and nullable
Int64 `SourceStartFrame`, `SourceEndFrame`, `PredictedOutputStartFrame`,
`PredictedOutputEndFrame`, `EarliestPredictedOutputStartFrame` and
`LatestPredictedOutputEndFrame`. Source and nominal output pairs are
independently all-present or all-null. Unknown uncertainty bounds are
null together. Unknown nominal output requires null uncertainty bounds.
Known half-open intervals have positive length. Sort ascending by clip ID,
predicted start, predicted end, source start, source end and planned ID.
For each nullable field known sorts before null. Compare frames numerically,
GUIDs by canonical bytes and strings ordinally. Apply the same ordering
within candidate pools, then evidence version, preserving multiplicity.

Every measured child carries one required `PlannedParentSpanId`. Split at
parent boundaries before merging render runs. Hash (`MeasuredSpanV1`,
parent ID, source start/end, output rate, nominal output start/end) for
`SpanId`. For output-only children hash
`("MeasuredSpanV1", PlannedParentSpanId, null, null, OutputRate, OutputStartFrame, OutputEndFrame)`
using the reserved parent's digest and the same two null tags. Distinct
output gaps have distinct nominal bounds. Keep child IDs stable across path changes. Emit each child once
in output order, never count the parent again. Intersect the independent
voiced mask with each disjoint child interval for fractions. Merged runs
retain all child IDs, use the first child in output order for ties and
propagate a downgrade to each member only. Keep distinct sibling runs
independent. Repartitioning changes affected child IDs without changing
their planned parent. Unused parents contribute no duration.

### 4.2 Receipt

Write `MixRenderReceipt.SchemaVersion = 3`. Keep the schema 2 clip-level
acoustic fields defined by the Phase 1 spec. Add the render-level
`MixAcousticVisualEvidence` above and acoustic span records in deterministic
output order. Each span record includes evidence states, identity and environment source,
mapping result, donor and receiver decisions, pool key digest, exact donor
intervals and rejection reasons, independent reference/take support,
phonetic-stratum summaries, curve/profile version, status, and any applied
parameters. Do not emit raw audio or sensitive text. Use stable enum reason
codes. Preserve `null` for unmeasured values.

For processed spans report actual wet and gain limits, measured before/after
LSD using the Phase 0 units, compensation, delay correction, and boundary
transition summary. Keep thresholds and algorithm versions explicit. A
clip-level rollup is diagnostic only and never drives DSP.

Schema 3 adds `SpanEvidenceState` and an ordered `Spans` collection to each
clip acoustic receipt. `SpanEvidenceState` is `NotRequested`, `Captured` or
`LegacyUnspecified`. `Captured` includes one record per evaluated span,
including ineligible and rejected spans. An empty captured array means the
resolver ran and found no spans. `NotRequested` means resolution did not run.
Schema 2 migration sets `LegacyUnspecified` and an empty array. It must not
be interpreted as zero spans or denied eligibility.

Schema 3 stores auxiliary association status and visual pooling eligibility
on each acoustic span, independent of nullable pan clip fields. Preserve
the evidence source (required pan or auxiliary), load state and null status
when no association ran. Each span records `RequestedPath`, `ActualPath`
(`Pooled`, `Local`, `Dry`), status, reason, failure class, evidence states,
pool and curve digests or local curve digest (null for dry), wet authority,
voiced support, source sample-frame bounds, output sample-frame bounds and
boundary uncertainty, left/right guard and fade durations in output sample
frames, and compensation envelope.
Keep measured fitted boundaries and final membership in the receipt.

Schema 3 adds these exact clip-level acoustic fields:
`SpanEvidenceState`, nullable `RequestedSpectralPath`, nullable
`ActualSpectralPath` (null for mixed or disabled, `Dry` for uniform skips),
nullable `PooledVoicedFraction`, `LocalVoicedFraction` and
`DryVoicedFraction`, and ordered `Spans`. `AcousticSpectralPath` is
`Pooled`, `Local` or `Dry`. A uniform pooled-to-local fallback therefore
records `RequestedSpectralPath = Pooled`, `ActualSpectralPath = Local`,
`SpectralStatus = Fallback`, and the stable reason; the schema 2 mode
fallback fields remain null because the configured mode did not change.

Each `MixClipAcousticSpanReceipt` contains `ClipId`, `SpanId`, `PlannedParentSpanId`,
paired nullable Int64 `SourceStartFrame`, `SourceEndFrame`, required Int64
`OutputStartFrame`, `OutputEndFrame`, paired nullable Int64
`EarliestOutputStartFrame`, `LatestOutputEndFrame` (null for unknown uncertainty),
`RequestedPath`, `ActualPath`, `Status`, `ReasonCode`, nullable
`FailureClass`, `VisualEvidenceSource`, nullable
`VisualAssociationStatus`, nullable `VisualPoolingEligibility`,
`SpeakerIdentityState`, `EnvironmentState`, nullable `EnvironmentId`,
nullable `EnvironmentScope`, nullable `ChannelProfileKey`,
`SpeechMapKind`, `SpeechMapStatus`, `ContributionDecision`,
`ReceiveDecision`, `LocalEqDecision`, nullable `PoolKeyDigest`, nullable
`CurveDigest`, nullable `WetRatio`, `ReferenceVoicedSeconds`,
`TakeVoicedSeconds`, `LeftGuardOutputFrames`, `RightGuardOutputFrames`,
`LeftFadeOutputFrames`, `RightFadeOutputFrames`,
`CompensationEnvelopeDigest`, and nullable measured LSD fields. Source
frames use the normalized source rate; output/guard/fade frames use the
output mix rate. For unmapped output with no defensible source interval, leave both source
bounds null and retain the known output range. Unmapped output records `Skipped / Dry` with
the alignment outcome reason from §1.3 and no curve. Keep span scope even if all output is dry.
Use these authoritative results for the following acceptance fixture.

| Span | Requested | Status / actual | Reason |
| --- | --- | --- | --- |
| A | Pooled | Applied / Pooled | Verified matching receiver and qualified pool |
| B | Pooled | Fallback / Local | EnvironmentUnresolved, clean guarded pair with sufficient support |
| C | Pooled | Skipped / Dry | ContaminatedReferenceNoQualifiedPool |

Schema 3 adds `MixedPerSpan = 4` to `MixAcousticStageStatus` for spectral use for differing actual paths.
For pooled requests, pooled always maps to Applied, local to Fallback and
dry to Skipped. Preserve a downgrade reason such as `InsufficientInterior`
alongside the original eligibility outcome.
Keep the configured pooled mode as the clip policy, set scope to `Span`,
and leave nonuniform clip measurements and fallback fields null. Uniform
paths retain their common status. Report pooled, local and dry fractions
of all voiced take frames using the same independent take mask, counting
each frame once by nominal span ownership, including fades. With no voiced
frames report null fractions and zero support. Room status stays independent.

### 4.3 Fingerprints and preview dependencies

Populate the canonical `MixReceiptFingerprintInputV2` record defined by the
Phase 0–2A specification. There is one record and one encoding. Phase 2B.1
fills `AcousticEnvironmentRevisionId`, one `AcousticSpans` entry per planned
evidence interval before measured fit and analysis, and `Pools` for candidate pool membership, and increments
`AcousticPipelineVersion`; it does not introduce a second hash format or
builder. Include only inputs active in the selected mode:

- mode and acoustic algorithm/gate versions;
- environment revision and canonical assignment IDs, stable speaker and
  environment IDs, environment scope, channel-profile key, source interval
  and provenance;
- source anchor and uncertainty inputs, mapping version, fit recipe and
  planned truncation state;
- candidate membership sorted by pool key then the planned interval rules, retaining multiplicity;
- verified artifact hashes for source, vocal stem, take, background, ambiance
  and media clips, plus the synthesis key and mix format;
- exact reference sample windows, source/stem alignment, resampler and
  downmix rule, plus the assignment and provisional-context gate versions;
- all active background, ambiance and media-clip content identities and
  ducking-region inputs from the canonical record, even when they are not
  direct donors;
- optional visual revision, typed load outcome and verified audio offset
  only when pooled mode requested auxiliary visual evidence;
- effective profile and sound-affecting parameters when room processing is
  active. Mix gains, media placement and ducking-region inputs use the same
  canonical fields defined in the Phase 0–2A record.

Reuse the artifact store's verified hashes. Do not hash paths, raw error
messages, list insertion order, unselected modes or inactive DSP settings.
Sort unordered inputs deterministically and preserve order where it changes
audio. Existing export-gating keys remain independently checked. If an
active required hash is missing, the canonical builder returns `Incomplete`
and that export cannot be marked reusable.

Prepare preview dependencies from plan metadata by closure: requested output
spans, takes intersecting those spans, each compatible pool's potentially compatible candidates,
guarded local windows, whole participating clips for compensation,
source reference intervals for those donors, environment assignments covering
them, prior room tails and prior dry activity needed by ducking. Analyze each
donor over its complete eligible interval so a seek cannot alter the curve.
Do not analyze unrelated dialogue across a feature. Use the shared preview closure projection
from the Phase 1 specification and invalidate every affected pool when a donor,
assignment, mapping or evidence input changes. Assert actual reads with
Phase 0's range-read observer. Its allowed interval includes only declared
STFT and resampler support beyond the half-open semantic interval.

## 5. Thresholds explicitly left to measurement

This contract intentionally leaves values for the following Phase 0 gates
unset:

- minimum clean reference and take voiced support;
- provisional shot-context consistency support and rejection cutoff;
- contamination, bleed, clipping and outlier rejection cutoffs;
- phonetic/acoustic stratum width, common-support floor and per-clip weight
  cap;
- boundary guard, fade duration, minimum effective span, tolerated leakage;
- spectral gain, wet ceiling, level compensation and delay/group-delay
  tolerances;
- runtime and memory budgets.

Do not use illustrative numbers as defaults. A missing measurement means the
corresponding pooled path is unqualified and falls back to eligible local EQ
or dry output with an explicit receipt.

## 6. Required contract tests

- Resolve shot-derived IDs deterministically, preserve reverse-angle
  separation, honor explicit links and within-shot splits, and return unknown
  for gaps or equal-priority conflicts.
- Keep overlapping speakers independent. Keep telephone/radio channel-only
  contexts separate from room IDs. Reject unknown scopes or channel profiles
  for pools, and never apply a room profile to a channel-only context.
- Check missing transcript identity with either, both and conflicting
  reviewed inputs. Verify no donation or pan changes. Split a planned
  parent, shuffle null predictions and downgrade one child. Assert stable
  bytes, parent links, sibling identity and fractions.
- Pin parent and child encoding vectors for null pairs, frame zero and
  multiple output gaps. Reject half-null bounds.
- Hold a provider open and verify preview returns pending dry audio while
  direct and pipeline export wait. Cancel one waiter without cancelling
  another, then verify publication invalidates the pending preparation.
- Verify provider deduplication, stale publication, retry and restart.
  Distinguish zero voiced support from low coverage. Test loss at and
  above the frozen limit, missing thresholds and empty baselines.
- Exercise every visual row in §2.3, per-span mixed eligibility and clip
  rollups that disagree with individual spans.
- Prove `ConfirmedOverlap` contributes no source or take frames while it
  can receive a qualified compatible curve without recipient donor support.
- Prove off-screen reception requires independent identity, explicit
  environment, matching voice key and a qualified same-revision pool.
  Missing or failed maps cannot resurrect cached pools.
- Exercise A/B/C, verify fractions and mixed status, then give C verified
  compatibility with A and require pooled reception without donation.
  Mutate A and C audio and verify B's estimated curve stays identical.
  Check uncertain edges in both directions, dry unity including compensation,
  overlap, leakage, short B downgrade, short pooled merge and seek parity.
- Reject contamination, clipped/short/bleed/outlier fixtures using configured
  test thresholds, while the product values remain unset until Phase 0.
- Test multilingual strata, donor caps and deterministic results under input
  reordering. Change overlap audio and prove donor pool inputs are unchanged.
- Map translation, uniform fit, piecewise fit, reflow, truncation, discontinuity,
  uncertain anchors and unknown correspondence. No extrapolation is allowed.
- Test pan-required fatal failures separately from auxiliary acoustic
  failures, including revision repair invalidation and cancellation.
- Verify dependency closure, cold/warm cache equivalence, full-render slice
  agreement and invalidation when an off-window donor changes.
- Mutate an environment assignment or speech map on a local-only or dry
  span with no pool and require fingerprint invalidation.
- Verify explicit partial overlays, `ExplicitUnknown`, and
  `ReplacesShotDerived` against provisional remainder coverage.
- Verify wholly and partially unmapped output stays dry in pooled mode.
  Reject target timestamps without source links and report lost coverage.
- Verify candidate grouping precedes context checks and that insufficient
  provisional evidence rejects the group without changing explicit groups.
- Make A and B initially fail with B having the larger deficit. Removing B
  alone must rescue A when feasible. Reverse enumeration and test equal
  deficits, changed local windows and stable donor membership.
- Change an unrelated take outside the closure and retain preview reuse.
- Verify schema 3 uniform pooled-to-local fallback path fields and exact
  span-record serialization.
- Qualify alignment coverage and provisional context consistency on known
  context-change and stable-room fixtures before enabling pooled DSP.
- Verify alignment coverage below gate bars both donation and receiving for
  the clip while preserving eligible guarded local EQ.
- Verify headroom limiting order, uniform wet scaling, whole-clip spectral
  skip, and receipt fields.
- Verify dry-unity constraints win over symmetric transition widening.
