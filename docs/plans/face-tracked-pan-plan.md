# Face-Tracked Pan (Phases 0–2): Design Specification

> Written 2027-01-02 against `MesilimLLC/Trackdub` branch `main` at commit `f3a2c29c5bdf3a0287c24ab31c706f96f168ab1a` (post-PR #1075).
> This specification operationalizes Phases 0–2 of [face-tracked-pan-plan.md](../plans/face-tracked-pan-plan.md) and coordinates its shared Domain plumbing and mix-receipt schema with [acoustic-matching-plan.md](../plans/acoustic-matching-plan.md).
> Status: **Proposed design specification awaiting user review before implementation planning (`writing-plans`).** No production code is modified by this document.

## 1. Purpose, Scope, and Verified Repository Truth

### 1.1 Purpose and Scope

Replace static, mix-contaminated L/R RMS stereo panning as the primary pan signal with a bounded, smoothed, shot-local pan curve derived from reviewed speaker-to-face-track associations published in the project's `VisualMapRevision`. This specification covers:

- **Phase 0**: Standalone Python fixture generator, parameter sweep harness, listening-notes template, and deterministic golden-vector exporter (`scripts/pan-sweep/`).
- **Phase 1**: Shared Domain visual association resolver (`MixVisualAssociationResolver`), exact clock-offset conversion with probe caching, `MixSpeechClip` plumbing, distribution-aware track quality gating, pure `double`-precision pan curve derivation (`PanCurveBuilder`), golden-vector parity tests, and the end-to-end fake decoder/detector harness deferred by PR #1056.
- **Phase 2**: Piecewise-linear constant-power gain-ramp rendering in `PreviewRangeRenderer`, unified `MixRenderReceipt` (shared with acoustic matching), explicit fallback hierarchy with loud visual-map load failure handling, general receipt-input export resume invalidation, `MediaMixingBenchmarks` coverage, and the C# `Trackdub.Tools pan-lab` command reusing the Phase 0 fixture schema for Phase 3 real-track recalibration.

Phase 3 (real-track calibration after listening evidence and any decision to flip `RestoreOriginalPan` default on) and the acoustic-matching DSP overhaul remain separate downstream work.

### 1.2 Verified Dependency Status

| Plan / PR | Merge Commit | Verified Status |
|---|---|---|
| 000 prerequisite (reviewed overlap rescue, face model catalog) — #1042 | `0459642` | Merged 2026-12-31 |
| 001 selectable Metrika Small — #1045 | `733ba13` | Merged 2026-12-31 (via #1042) |
| 002 shot-local track proposals — #1053 | `02101d3` | Merged 2027-01-01 |
| 002 stacked extension, target frame sampling — #1056 | `1efd986` | Merged 2027-01-01 |
| 003 multi-shot semantic orchestration — #1075 | `73be0ac` | **Merged 2027-01-02T03:55Z — Phase 1 STOP condition cleared** |
| 004 CLI/Avalonia review and qualification | none | Not started; non-blocking for pan Phases 0–2 |

**Verified CI baseline:** GitHub Actions `CI` run [`53245271784`](https://github.com/MesilimLLC/Trackdub/actions/runs/53245271784) on `main` (`22783e45`) succeeded across all 5 OS/arch runners (Windows x64, Windows ARM64, Linux x64, Linux ARM64, macOS) plus format, repository-boundary, audit-mirror, and controlled-matrix CPU budget checks. Per [global.json](../../global.json), .NET SDK `11.0.100` (`rollForward: latestPatch`) is required for building and testing C# projects (`Microsoft.Testing.Platform`). Phase 0 runs on Python 3 stdlib without a .NET 11 dependency.

### 1.3 Verified Source Map

All paths are relative to the repository root.

| Responsibility | Path and Key Symbols | Verified Behavior |
|---|---|---|
| Mix plan domain model | `src/Trackdub.Domain/Mixing/MixPlan.cs` (`MixPlan`, `MixSpeechClip`) | `RestoreOriginalPan` defaults to `false`; `ApplyTimbrePolish` defaults to `true`. `MixSpeechClip` carries no `SpeakerId`, `ShotId`, visual association, or pan curve. |
| Mix plan construction | `src/Trackdub.Application/Mixing/MixPlanBuilder.cs` (`MixPlanBuildRequest`, `MixPlanBuilder`, `ReflowTailOverrun`) | Synchronous, pure builder. Drops `TranscriptSegment.SpeakerId`. `ReflowTailOverrun` (lines 174–251) pulls overflowing trailing takes earlier by mutating `clip.StartSeconds`. |
| Tail overhang fitting | `src/Trackdub.Application/Mixing/TailOverhangFitter.cs` (`TailOverhangFitter`) | Compresses overflowing takes up to `1.25x` and mutates `TakeRelativePath` and `TakeDurationSeconds` after `MixPlanBuilder.Build` (line 143); does not mutate `StartSeconds`. |
| Mix plan persistence | `src/Trackdub.Application/Mixing/MixPlanStore.cs` (`MixPlanStore`) | Reads/writes `mix-plan.json` via `IArtifactStore`. |
| Mix renderer | `src/Trackdub.Media/Mixing/PreviewRangeRenderer.cs` (`ResolveClipPanGainsAsync`, `MixTakeIntoOutput`, `BuildConstantPowerPan`) | Lines 433–525 compute one static pan per clip from L/R RMS of a 0.2 s centered window in `OriginalMixAudioRelativePath`; silently falls back to center on error/silence. Lines 396–431 apply fixed `PanGains` multipliers. Line 180 writes output via `WavePcm16.WriteSamplesAsync(..., normalizePeak: true)`, scaling over the rendered range. |
| Renderer contract | `src/Trackdub.Contracts/IPreviewRangeRenderer.cs` (`IPreviewRangeRenderer`, `PreviewRangeRenderRequest`, `PreviewRangeRenderResult`) | Returns `(OutputPath, DurationSeconds, SampleRate, ChannelCount)` with no receipt. |
| Preview workflow | `src/Trackdub.Application/Transcripts/PreviewMixWorkflow.cs` (`PreviewMixWorkflow`) | Calls `MixPlanBuilder.Build`, persists `MixPlan`, invokes `IPreviewRangeRenderer`, returns `PreviewMixStageResult` (defined in `FutureStageContracts.cs:18-23`). |
| Export workflow & manifest | `src/Trackdub.Application/Transcripts/ExportStageHandler.cs`, `ExportManifestModels.cs` (`ExportManifest`) | Calls `MixPlanBuilder.Build`, optionally `TailOverhangFitter.FitAsync`, invokes `IPreviewRangeRenderer`, writes `ExportManifest`. |
| Export resume gating | `src/Trackdub.Application/Transcripts/ExportResumeGating.cs`, `StageArtifactResumeEvaluator.cs` (lines 630–682) | Gates on `RestoreOriginalPan` and `ApplyTimbrePolish` flags; does not track `VisualMapRevisionId`, pan mapping options, or audio origin offset. |
| Lip-synthesis audio driver | `src/Trackdub.Application/LipSynthesis/DubbedSpeechDriverRenderer.cs` (line 50) | Calls `renderer.RenderAsync` with `SourceGainDb = -200d, ApplyTimbrePolish = false, MediaClips = []` — does not yet explicitly clear `RestoreOriginalPan`. |
| Visual map domain types | `src/Trackdub.Domain/VisualTracking/VisualMap.cs` (`VisualSourceKey`, `VisualShot`, `VisualTrack`, `SpeakerVisualBinding`, `ActiveSpeakerSpan`, `VisualMap`, `VisualMapRevision`) | `VisualSourceKey.SampleRangeCovering` (lines 31–35) establishes floor-start / ceil-end rounding. `BindingStatus` has `Proposed`, `Confirmed`, `Rejected`, `Stale`. `ActivityStatus` has `Visible`, `OffScreen`, `Uncertain`, `Overlap`. |
| Conditioning resolver | `src/Trackdub.Domain/VisualTracking/VisualConditioningResolver.cs` (`SelectReviewedTarget`) | Lines 27–77 accept `Visible` and `Overlap` but collapse `OffScreen`, `Uncertain`, cross-shot, and speaker conflicts into `AmbiguousIdentity`. |
| Track proposal hashing | `src/Trackdub.Domain/VisualTracking/VisualTrackProposals.cs` (`VisualTrackProposalMetadata`, `VisualTrackProposalHashing`) | Canonical little-endian SHA-256 hashing for `SamplingPolicySha256`, `FamilyKey`, `TrackEvidenceSha256`, and deterministic `TrackId`. |
| Audio clock offset math | `src/Trackdub.Domain/VisualTracking/RegionalAudioTrim.cs` (`RationalValue`, `RegionalSourceAudioFormat`, `RegionalAudioTrim`) | Lines 156–158 compute exact `RationalValue AudioStartOffsetFromVideoOrigin` using checked `Int128` arithmetic. |
| Audio probe contract & DI | `src/Trackdub.Contracts/SemanticPrompts/IRegionalSourceAudioProbe.cs`; `src/Trackdub.Composition/CompositionRoot.Infrastructure.cs:446` | Already registered as singleton `FfmpegSemanticSourceDecoder`. |
| Visual map repository & DI | `src/Trackdub.Contracts/VisualTracking/IVisualMapRepository.cs`; `src/Trackdub.Composition/CompositionRoot.Infrastructure.cs:471` | Already registered as scoped `SqliteVisualMapRepository`. Validates `(ProjectId, MediaAssetId, Sha256)` on read (lines 69–71). |
| Multi-shot batch validator | `src/Trackdub.Application/SemanticPrompts/MultiShotTargetValidator.cs` | 1–64 target SAM-Audio separation contract; explicitly **not** reused as the mix-time gate. |
| Enrolled overlap rescue | `src/Trackdub.Application/Transcripts/EnrolledOverlapRescue.cs` (`ConfirmedTrack`, lines 110–128) | Rejects `ActivityStatus.Overlap`, diverging from `SelectReviewedTarget`. |
| Audio extraction clock | `src/Trackdub.Media/Extraction/FfmpegAudioExtractionService.cs` (lines 88–104) | Extracts stream `0:a:0` directly to 48 kHz stereo PCM16 WAV (`NormalizedAudio`), preserving audio stream start origin rather than shifting to video `OriginPts`. |
| Microbenchmarks | `src/Trackdub.Benchmarks.Micro/MediaMixingBenchmarks.cs` | Benchmarks placed media-clip mixing; does not yet benchmark speech-take pan curve mixing. |
| Track proposal SDK tests | `tests/Trackdub.Sdk.Tests/VisualTrackProposalSdkTests.cs` | Exercises static helpers only (`BuildSamplingPlan`, `MergeFrames`, `BatchFrameRequests`); confirms #1056 deferred an end-to-end fake decoder/detector harness for `ProposeVisualTracksAsync`. |
| Clock offset impulse tests | `tests/Trackdub.Media.Tests/RegionalAudioClockOffsetTests.cs` | Verifies exact impulse sample positions for delayed (`+0.100 s`) and negative-start (`-0.040 s`) audio streams. |

### 1.4 Verified Discrepancies Absorbed from `docs/plans/face-tracked-pan-plan.md`

1. **"Stale association" definition:** The roadmap prose refers to "recipe/digest mismatch per 003's review binding." In landed #1075, `MaskReviewEvidence` (`TrackerRecipeJson` / `TrackerRecipeSha256`) exists only for mask publication in `TrackdubSession.MaskPreparation.cs:42-49`, not on `SpeakerVisualBinding`. At mix time, staleness means: `VisualMap.Source` mismatch against `MediaAsset`, `BindingStatus.Stale`, tampered `VisualTrack.Proposal` (`TrackEvidenceSha256` / `TrackId` drift), or `AssociationEvidence.VisualProducerVersions` missing `track.ProviderVersion`.
2. **Conflated resolver outcomes and `Overlap` divergence:** `VisualConditioningResolver.SelectReviewedTarget` collapses `OffScreen`, `Uncertain`, cross-shot bindings, and speaker conflicts into `AmbiguousIdentity`, while `EnrolledOverlapRescue.ConfirmedTrack` rejects `Overlap`. Mix and acoustic consumers share a new Domain resolver (`MixVisualAssociationResolver`) with distinct receipt-grade status values.
3. **Reflow and tail-fitting timestamp shifts:** `MixPlanBuilder.ReflowTailOverrun` shifts `clip.StartSeconds` earlier and `TailOverhangFitter` shortens `clip.TakeDurationSeconds`. Visual association MUST query the original pre-reflow `TranscriptSegment` interval, while pan curves span the rendered clip interval with bounded, explicitly marked extrapolation outside the resolved association range.
4. **Independent consumers:** Resolve visual association when supplied to the builder. Through [acoustic Phase 2A](../specs/acoustic-matching-phases-0-2a.md), only pan requests visual data. Acoustic Phase 2B.1 is specified separately in [acoustic-matching-phase-2b1.md](../specs/acoustic-matching-phase-2b1.md). Its optional lookup and failure state extend the receipt fingerprint without changing pan's required-load contract.
5. **Cut-entry ramps must be baked in `MixPlanBuilder`:** Computing a 100 ms cut ramp from the previous clip inside `PreviewRangeRenderer` breaks preview/export agreement when a preview range starts mid-timeline. Because `PreviewRangeRenderer.cs:180` writes with `normalizePeak: true` over the rendered range, a partial preview and full export can differ by a global gain factor whenever a higher peak lies outside the preview window. Baking ramps into `MixPanCurve` guarantees **identical pan automation / gain curves** (identical stereo L/R balance ratios, and identical samples up to per-render peak-normalization scaling) for any preview window and full export.
6. **Export resume gating omits visual inputs:** `ExportResumeGating` checks `RestoreOriginalPan` and `ApplyTimbrePolish` only. Confirming a visual binding or changing pan mapping options would reuse a stale export unless export resume invalidation checks the receipt's input fingerprint.

---

## 2. Architecture and Layer Boundaries

Strict dependency direction is preserved:

```
Domain (nothing)
  ├── VisualTracking/MixVisualAssociationResolver.cs   (indexed resolver, status & pooling rules)
  └── Mixing/
        ├── MixPlan.cs                                 (optional trailing/init plumbing on MixSpeechClip)
        ├── MixPanCurve.cs                             (MixPanCurve, MixPanPoint, PanCurveMode)
        └── MixRenderReceipt.cs                        (unified receipt schema, CurrentPanPipelineVersion, ComputeInputFingerprint)

Contracts (Domain)
  ├── IPreviewRangeRenderer.cs                         (optional Receipt on PreviewRangeRenderResult)
  └── SemanticPrompts/IRegionalSourceAudioProbe.cs     (unchanged; wrapped by caching decorator)

Application (Contracts, Domain, Licensing)
  ├── Mixing/
  │     ├── PanMappingOptions.cs                       (immutable options + canonical SHA-256)
  │     ├── PanCurveBuilder.cs                         (distribution gate + 5-stage double pipeline)
  │     ├── AudioOriginOffsetCache.cs                  (bounded fingerprint-keyed probe cache)
  │     └── MixPlanBuilder.cs                          (sync, pure; consumes revision + offset + options)
  ├── Transcripts/
  │     ├── PreviewMixWorkflow.cs                      (consumer-gated revision load + cached offset; fails loudly)
  │     ├── ExportStageHandler.cs                      (consumer-gated revision load + cached offset + receipt)
  │     ├── ExportManifestModels.cs                    (optional MixReceipt on ExportManifest)
  │     └── StageArtifactResumeEvaluator.cs            (sync comparison against precomputed fingerprint key)
  └── LipSynthesis/DubbedSpeechDriverRenderer.cs       (explicitly sets RestoreOriginalPan = false)

Media (Application, Analyzers, Contracts, Domain)
  └── Mixing/PreviewRangeRenderer.cs                   (piecewise-linear ramp mix, fallback hierarchy, receipt)

Tools (Application, Domain, Infrastructure, Media)
  └── PanLabCommand.cs                                 (Phase 2 C# harness over Phase 0 JSON schema)
```

Key invariants:

- **`MixPlanBuilder` remains synchronous and pure.** It performs no disk I/O, database queries, or `ffprobe` calls. Callers (`PreviewMixWorkflow`, `ExportStageHandler`, `PanLabCommand`, tests) supply `VisualMapRevision?`, `ExpectedSourceSha256`, and `AudioStartOffsetFromVideoOrigin` — in Phases 0–2, workflows load the revision and probe the offset only when `RestoreOriginalPan == true`.
- **`PreviewRangeRenderer` remains stateless and dumb.** It never inspects `VisualMap`, shots, tracks, or bindings. It interpolates precomputed `MixPanCurve` points, applies the explicit fallback hierarchy, and populates `MixRenderReceipt`.
- **Single user-facing toggle.** `RestoreOriginalPan` remains the sole pan control and defaults to `false` until Phase 3 evidence justifies flipping it for new projects. Existing projects preserve their saved setting. Where the toggle lives in docs/CLI/UI help, document the hierarchy: reviewed face track when available; mix-RMS only when no visual map exists; center when a visual map exists and the clip cannot be resolved.
- **No inference code in UI or `MixPlanBuilder`.** Unreviewed detections never drive pan or acoustic pooling.

---

## 3. Clock Alignment, Seconds-to-PTS Conversion, and Probe Caching

### 3.1 Offset Definition and Sign Convention

`FfmpegAudioExtractionService` extracts `NormalizedAudio` from stream `0:a:0` starting at the audio stream's container start timestamp, while `VisualMap.Source` timestamps are anchored at the video stream's `OriginPts`.

Define `AudioStartOffsetFromVideoOrigin` identically to `RegionalAudioTrim.cs:156-158` using checked `Int128` arithmetic reduced via `RationalValue.TryCreate`:

```text
offset = (audioFormat.StartPts * audioNum / audioDen) - (source.OriginPts * videoNum / videoDen)
```

Sign convention (strictly identical in both directions):

- **Positive offset (`offset > 0`)**: audio stream starts *after* video origin (delayed audio). Audio second `0` occurs at video time `+offset` past `source.OriginPts`.
- **Negative offset (`offset < 0`)**: audio stream starts *before* video origin (negative-start audio). Audio second `0` occurs at video time `offset` (earlier than `source.OriginPts`).

Conversion formulas:

```text
Audio WAV seconds -> Video seconds from source.OriginPts:
    t_video = s_audio + offset

Video PTS -> Audio WAV seconds:
    s_audio = ((pts - source.OriginPts) * videoNum / videoDen) - offset
```

### 3.2 Worked Examples (Verified Against `RegionalAudioClockOffsetTests`)

Both examples use `source.OriginPts = 0`, video timebase `1/1000`, audio timebase `1/1000`, sample rate `48000 Hz`.

1. **Delayed audio (`+0.100 s`)** (`DelayedAudioStartOffsetsDecodeExactImpulsePositionsInExported48KhzWav`):
   - `audioFormat.StartPts = 100`, so `offset = +100/1000 = RationalValue(1, 10)`.
   - A transcript utterance at `s_audio = [0.100, 0.300)` (samples `[4800, 14400)` in the decoded WAV) maps to:
     - `t_video = [0.100 + 0.100, 0.300 + 0.100) = [0.200, 0.400)` → video `PTS [200, 400)`.
   - A face observation at video `PTS = 200` maps back to:
     - `s_audio = (200 * 1 / 1000) - 0.100 = 0.100 s` (sample `4800`).
2. **Negative-start audio (`-0.040 s`)** (`NegativeAudioStartOffsetsDecodeExactImpulsePositionsInExported48KhzWav`):
   - `audioFormat.StartPts = -40`, so `offset = -40/1000 = RationalValue(-1, 25)`.
   - A transcript utterance at `s_audio = [0.100, 0.300)` (samples `[4800, 14400)` in the decoded WAV) maps to:
     - `t_video = [0.100 + (-0.040), 0.300 + (-0.040)) = [0.060, 0.260)` → video `PTS [60, 260)`.
   - A face observation at video `PTS = 60` maps back to:
     - `s_audio = (60 * 1 / 1000) - (-0.040) = 0.100 s` (sample `4800`).

### 3.3 Seconds-to-PTS Rounding Rule and Shot-Boundary Sliver Guard

To align with `VisualSourceKey.SampleRangeCovering` (`VisualMap.cs:31-35`):

- Convert shifted `t_video_start` and `t_video_end` into video timebase ticks relative to `source.OriginPts` using `double` (finite-checked) before integer rounding:
  - `startPts = source.OriginPts + (long)Math.Floor(startTicks)`
  - `endPts   = source.OriginPts + (long)Math.Ceiling(endTicks)`
- Clamp both endpoints into `[source.OriginPts, source.OriginPts + source.DurationPts]`.
- If `endPts <= startPts` after clamping, or the original seconds interval is empty/non-finite, the clip resolves with status `NoShot`.
- **Sliver guard:** When intersecting `[startPts, endPts)` against disjoint `map.Shots`, discard any leading or trailing shot intersection strictly shorter than `max(1 tick, floor(BoundarySliverToleranceSeconds * videoDen / videoNum))` (default `BoundarySliverToleranceSeconds = 0.005 s`), **provided** at least one non-sliver shot intersection remains. This prevents floor/ceil rounding at an exact shot cut from slicing a single-shot line into `CrossShot`.

### 3.4 Probe Cost and Fingerprint-Keyed Caching

Probing `AudioStartOffsetFromVideoOrigin` via `IRegionalSourceAudioProbe` invokes `ffprobe` on the source container. Because the offset is an immutable property of the source file's bytes and stream identity (never project edits, transcript changes, or bindings), `AudioOriginOffsetCache` wraps `IRegionalSourceAudioProbe` as a thread-safe, bounded singleton (max 256 entries, LRU or FIFO eviction):

- **Cache key:** `(SourceSha256Lower, VideoStreamIndex, VideoTimeBaseNum, VideoTimeBaseDen, VideoOriginPts, AudioStreamSelector)`. Today `FfmpegAudioExtractionService` maps `0:a:0` and `FfmpegSemanticSourceDecoder.ReadAudioFormat` (`FfmpegSemanticSourceDecoder.cs:162-167`) enforces one unambiguous audio stream (so `AudioStreamSelector` is `"default:0:a:0"`, or the selected `AudioStreamIndex` once multi-audio track selection is added). Including audio stream identity prevents cache collisions when different audio tracks in the same container carry different start offsets.
- **Behavior:** On cache miss, invoke `IRegionalSourceAudioProbe.ProbeAsync`, compute exact `RationalValue` via checked `Int128` arithmetic (matching `RegionalAudioTrim.cs:156-158`), validate representability (fail loudly on overflow), store only successful probes (never cache transient errors), and return the `RationalValue`.
- **Interactive preview impact:** The first preview or export after process start probes once; subsequent interactive preview mix builds for the same media asset perform zero `ffprobe` invocations.
- **No source file available in unit tests:** `MixPlanBuildRequest` accepts `RationalValue? AudioStartOffsetFromVideoOrigin = null`, which defaults to `new RationalValue(0, 1)` only when a unit test builds directly without a workflow; production workflows (`PreviewMixWorkflow`, `ExportStageHandler`) always pass the probed/cached `RationalValue` when `VisualMapRevision` is non-null.
- **Receipt recording:** The exact `RationalValue` used for resolution is persisted on `MixRenderReceipt.AudioStartOffsetFromVideoOrigin` and participates in `MixRenderReceipt.InputFingerprint`.

---

## 4. Domain Visual Association Resolver and Shared Plumbing

### 4.1 Location and Prepared Index (`MixVisualAssociationResolver` / `MixVisualAssociationIndex`)

`src/Trackdub.Domain/VisualTracking/MixVisualAssociationResolver.cs` is the single authoritative Domain rule for visual association used by face-tracked pan and acoustic matching. The [Phase 2B.1 acoustic resolver](../specs/acoustic-matching-phase-2b1.md) combines those per-span visual statuses with separate identity, environment, time-map and audio-quality evidence. `MultiShotTargetValidator` (1–64 target SAM-Audio separation batch contract) is NOT reused as the mix gate.

To avoid `O(clips × tracks × observations)` validation and hashing on feature-length projects, `MixPlanBuilder.Build` constructs a prepared index **once per build**:

```csharp
MixVisualAssociationIndex.Prepare(
    VisualMapRevision revision,
    Guid? expectedProjectId,
    Guid? expectedMediaAssetId,
    string? expectedSourceSha256,
    VisualSourceKey? expectedSource = null)
```

`Prepare` executes `revision.Map.Validate()` **once**, verifies source identity **once**, recomputes each track's `VisualTrack.Proposal` hash and deterministic `TrackId` **once** (caching a per-`TrackId` integrity flag), sorts shots once, and indexes bindings, activity spans, and track observations by `ShotId`, `TrackId`, and `SpeakerId`. Each clip then resolves via `index.Resolve(speakerId, segmentStartSeconds, segmentEndSeconds, audioStartOffsetFromVideoOrigin, boundarySliverToleranceSeconds)` in `O(log shots + local_spans)` time. (A convenience static wrapper delegates directly to `Prepare` + `Resolve` for single-clip tests.)

Output: `MixVisualAssociationResult` containing the clip-level `MixClipVisualAssociation` rollup and ordered `ImmutableArray<MixVisualSpan>` (preserving per-span `Observations` in memory for `PanCurveBuilder`, without persisting raw observation arrays in `mix-plan.json`).

### 4.2 Source Verification and Staleness Rules

Executed once during `MixVisualAssociationIndex.Prepare` (and per-clip only for `SpeakerId` and `binding.AssociationEvidence`):

1. If `Revision is null`, no index is built; clips return `Status = NoVisualMap`, `VisualPoolingEligibility = NotEligible`, empty spans.
2. Call `Revision.Map.Validate()` once in `Prepare`.
3. **Mandatory source fingerprint (defense-in-depth layer):** Whenever `Revision` is non-null, `ExpectedSourceSha256` MUST be a valid 64-character ASCII hex string. Omission, blankness, mismatch against `map.Source.Sha256` (case-insensitive), `ExpectedProjectId` mismatch, `ExpectedMediaAssetId` mismatch, or `ExpectedSource` mismatch (when provided) yields `Status = SourceMismatch`. Workflows MUST always supply `mediaAsset.FingerprintSha256` and fail loudly at load time (Section 6.1); `SourceMismatch` inside the resolver is therefore unreachable in production workflows and exists strictly as defense-in-depth for direct library/test calls (where it centers cleanly).
4. Per clip, if `SpeakerId is null || SpeakerId == Guid.Empty`, return `Status = MissingSpeaker`. Preserve this result and center pan. Acoustic §2.3 permits reception only with a separately reviewed binding and explicit reviewed environment under all receiver gates. Donation stays forbidden.
5. **Per-track integrity check** (proposal hash/ID cached once per `TrackId` in `Prepare`; producer-version check evaluated per confirmed binding):
   - `track.ShotId == shot.Id` (guaranteed by `VisualMap.Validate()`, re-checked defensively).
   - If `track.Proposal is { } proposal`, recompute once during `Prepare`:
     - `evidenceSha = VisualTrackProposalHashing.TrackEvidenceSha256(track.Observations)`
     - `expectedId  = VisualTrackProposalHashing.TrackId(proposal.FamilyKey, evidenceSha)`
     - If `!string.Equals(evidenceSha, proposal.TrackEvidenceSha256, StringComparison.OrdinalIgnoreCase)` or `expectedId != track.Id`, mark that `TrackId` as `StaleAssociation` in the index.
   - If a confirmed `binding.AssociationEvidence is { } assoc` and `!assoc.VisualProducerVersions.Contains(track.ProviderVersion, StringComparer.Ordinal)`, classify that span as `StaleAssociation`.
6. **Binding status rules:**
   - Only `BindingStatus.Confirmed` bindings authorize track selection.
   - A span covered only by `BindingStatus.Stale` (with no confirmed binding) yields `StaleBinding`.
   - A span covered only by `BindingStatus.Proposed` and/or `BindingStatus.Rejected` (with no confirmed or stale binding) yields `UnreviewedProposal`.
   - Never select a track by proximity, face area, detection count, or confidence.

### 4.3 Shot-Sliced and Activity-Sliced Resolution

1. Convert the **original pre-reflow** `TranscriptSegment` range `[SegmentStartSeconds, SegmentEndSeconds]` to `[rangeStartPts, rangeEndPts)` using Section 3.3.
2. Intersect with `map.Shots` ordered by `Range.Start`, applying the sliver guard. Uncovered sub-intervals emit `NoShot` spans.
3. Within each shot slice, collect all boundary PTS from intersecting `Bindings` and `Activity` entries for the speaker or any confirmed track on that slice. Partition into maximal contiguous elementary sub-intervals `[a, b)`.
4. Resolve each elementary sub-interval `[a, b)`:
   - Multiple concurrent `Confirmed` bindings for `SpeakerId` referencing distinct tracks → `AmbiguousIdentity`.
   - Zero `Confirmed` bindings for `SpeakerId` covering `[a, b)`:
     - Only `Stale` bindings → `StaleBinding`.
     - Only `Proposed`/`Rejected` bindings → `UnreviewedProposal`.
     - Otherwise → `NoBinding`.
   - Exactly one `Confirmed` binding with `trackId`:
     - Run per-track integrity check (Section 4.2 step 5); failure → `StaleAssociation`.
     - Collect intersecting `Activity` spans where `a.SpeakerId == SpeakerId || a.TrackId == trackId`:
       - Any `Activity` assigning `trackId` to a different speaker, or assigning `SpeakerId` to a different track, or conflicting statuses on `[a, b)` → `AmbiguousIdentity`.
       - Zero matching `Activity` rows → `MissingActivity`.
       - `ActivityStatus.OffScreen` → `OffScreen`.
       - `ActivityStatus.Uncertain` → `Uncertain`.
       - `ActivityStatus.Visible` (single match for `(SpeakerId, trackId)`) → `ConfirmedVisible`.
       - `ActivityStatus.Overlap` (single match for `(SpeakerId, trackId)`) → `ConfirmedOverlap`.
5. Merge adjacent elementary spans with identical `(ShotId, TrackId, Status, DetectorProviderVersion)`.
6. Compute per-span metrics on `ConfirmedVisible` / `ConfirmedOverlap` spans using observations with `obs.Pts ∈ [span.Range.Start, span.Range.End)`:
   - `MeanFaceAreaFraction`: arithmetic mean of `obs.Width * obs.Height` in `double` (`null` if 0 observations). Stored **per span** so a cross-shot clip never blends two shots' face sizes into one value.
   - `DetectorProviderVersion`: `track.ProviderVersion`.
   - `StartSeconds`, `EndSeconds`: mapped back to audio WAV seconds using Section 3.1.

### 4.4 Shared Status Enum and Visual Pooling Eligibility

```csharp
public enum MixVisualAssociationStatus
{
    NoVisualMap = 0,
    SourceMismatch,
    MissingSpeaker,
    NoShot,
    NoBinding,
    UnreviewedProposal,
    StaleBinding,
    StaleAssociation,
    MissingActivity,
    AmbiguousIdentity,
    OffScreen,
    Uncertain,
    InsufficientTrackCoverage,
    ConfirmedVisible,
    ConfirmedOverlap,
    PartialCoverage,
    CrossShot,
}

public enum VisualPoolingEligibility
{
    NotEligible = 0,
    ReceiveOnly = 1,
    ContributeAndReceive = 2,
    MixedPerSpan = 3,
}
```

**Domain rule for acoustic reference pooling** (shared with `acoustic-matching-plan.md`):

- **Spans are authoritative for visual evidence.** Use per-span `span.VisualPoolingEligibility` even on `CrossShot` clips. Preserve each shot boundary and ID. The [Phase 2B.1 acoustic specification](../specs/acoustic-matching-phase-2b1.md) defines how these statuses combine with independent environment, identity, timing and audio-quality evidence. Visual eligibility alone cannot qualify audio or preclude audio-only local EQ.
- Per-span eligibility:
  - `ConfirmedVisible` → `ContributeAndReceive`.
  - `ConfirmedOverlap` → **`ReceiveOnly`**. May receive a qualified compatible curve. Never donate mixed reference audio.
  - All other span statuses (`OffScreen`, `Uncertain`, `InsufficientTrackCoverage`, and all unresolved statuses) → `NotEligible`.

### 4.5 Clip-Level Rollup and `MixSpeechClip` Schema

`MixClipVisualAssociation` summarizes the span list for persistence in `mix-plan.json` and consumption by acoustic matching:

- `VisualMapRevisionId` (`Guid?`)
- `Status` (`MixVisualAssociationStatus`):
  - If all spans share a single shot and identical status → that status.
  - If spans cover `>= 2` distinct non-null `ShotId`s → `CrossShot`.
  - Otherwise (single shot with a mix of `ConfirmedVisible`/`ConfirmedOverlap` and unresolved/`OffScreen`/`Uncertain`/`NoShot` spans) → `PartialCoverage` (or the dominant unresolved status when zero spans are confirmed).
- `VisualPoolingEligibility` (**display/diagnostic-only**; consumers MUST switch on per-span `span.VisualPoolingEligibility` and MUST NOT drop `MixedPerSpan` clips via a clip-level switch):
  - `ContributeAndReceive` when single-shot, single-track, and every span is `ConfirmedVisible`.
  - `ReceiveOnly` when single-shot, single-track, and every span is `ConfirmedVisible` or `ConfirmedOverlap` (with at least one `ConfirmedOverlap`).
  - `MixedPerSpan` (clip-level only, never emitted on a span) when multi-span or `CrossShot` and at least one span is `ContributeAndReceive` or `ReceiveOnly`.
  - `NotEligible` when zero spans are eligible.
- `ShotId` (`Guid?`): populated **only** when the clip intersects exactly one shot; **`null` on `CrossShot` or `NoShot`**.
- `TrackId` (`Guid?`): populated **only** when single-shot and every confirmed span shares one track; `null` otherwise.
- `DetectorProviderVersion` (`string?`): single version string when uniform across confirmed spans; deterministic ordinal-sorted, distinct, comma-joined string (e.g., `"blazeface@1.0,metrika-small@1.0"`) when multiple versions contributed across spans; `null` when zero confirmed spans exist. (Per-span exact `DetectorProviderVersion` lives on `MixVisualSpanSummary`.)
- `MeanFaceAreaFraction` (`double?`): populated **only** when single-shot and single-track (matching `ShotId` and `TrackId` so two shots are never blended); `null` on `CrossShot` or unresolved.
- `Spans` (`ImmutableArray<MixVisualSpanSummary>`): persisted lightweight summary (`StartSeconds`, `EndSeconds`, `ShotId`, `TrackId`, `Status`, `VisualPoolingEligibility`, `DetectorProviderVersion`, `MeanFaceAreaFraction`) — zero raw observation arrays stored on `MixPlan`.

Backward-compatible additions to `MixSpeechClip` (`src/Trackdub.Domain/Mixing/MixPlan.cs:129-139`) as optional `init` properties (preserving constructor compatibility and legacy `mix-plan.json` deserialization):

- `public Guid? SpeakerId { get; init; }` (always copied from `TranscriptSegment.SpeakerId`).
- `public MixClipVisualAssociation? VisualAssociation { get; init; }` (resolved by `MixPlanBuilder` whenever a caller supplies a `VisualMapRevision`, independent of `RestoreOriginalPan` so acoustic matching can reuse the builder later; in Phases 0–2, workflows supply a revision only when `RestoreOriginalPan == true` and omit it when `RestoreOriginalPan == false`).
- `public MixPanCurve? PanCurve { get; init; }` (populated only when `RestoreOriginalPan == true` and face tracking applies).

---

## 5. Distribution-Aware Track Quality Gate and Pan Curve Derivation

### 5.1 Numeric Precision Contract

To guarantee deterministic `1e-6` absolute parity between the Python Phase 0 harness (`scripts/pan-sweep/sweep_pan.py`) and C# `PanCurveBuilder`:

- **Both implementations compute every intermediate value in IEEE 754 `double` (`float64`)**: normalized face center, coverage/gap metrics, `tanh`, clamping, `exp(-dt / tau)` smoothing coefficient, cut ramps, extrapolation eases, and colinear pruning.
- `MixPanPoint(double TimeSeconds, double Balance, bool IsExtrapolated = false)` stores `double` values.
- Down-conversion to `float` happens **solely** when `PreviewRangeRenderer` computes `(LeftGain, RightGain)` at curve knots for inner-loop audio mixing.

### 5.2 `PanMappingOptions` and Canonical Hashing

Immutable record in `src/Trackdub.Application/Mixing/PanMappingOptions.cs`, with canonical little-endian `ComputeSha256()` following `VisualTrackProposalHashing` (`VisualTrackProposals.cs:65-85`):

| Property | Provisional Value | Phase 0 Sweep Range | Purpose |
|---|---|---|---|
| `MaxBalance` | `0.35` | `{0.25, 0.35, 0.50}` | Hard stereo balance ceiling in `(0, 1]`. |
| `CurveShape` | `SoftTanh` | `{SoftTanh, ClampedTanh}` | `SoftTanh`: `MaxBalance * tanh(k * x)`. `ClampedTanh`: `Clamp(tanh(k * x), -MaxBalance, MaxBalance)`. |
| `CurveSteepness` (`k`) | `1.5` | `{1.0, 1.5, 2.0}` | Slope of `tanh` around screen center `x = 0`. |
| `SmoothingTimeConstantSeconds` (`tau`) | `0.30` | `{0.20, 0.25, 0.325, 0.40}` | One-pole low-pass time constant: `alpha = 1 - exp(-dt / tau)`. |
| `GridRateHz` | `25` | fixed (`dt = 0.04 s`) | Conditioning grid rate for curve derivation. |
| `GapHoldSeconds` | `0.50` | `{0.35, 0.50, 0.70}` | Occlusion hold duration before easing to center. **Decoupled from quality gate.** |
| `GapEaseToCenterSeconds` | `0.35` | `{0.25, 0.35, 0.50}` | Linear-in-balance ease-to-center duration after gap hold or extrapolation cap (frozen to linear so Python and C# match identically). |
| `CutRampSeconds` | `0.10` | `{0.06, 0.10, 0.15}` | Transition ramp across inter-clip or mid-clip shot cuts. |
| `MaxCutLinkGapSeconds` | `0.50` | fixed (`0.50 s`) | Maximum silence gap between clips for inter-clip cut-ramp linking. |
| `MaxBoundaryExtrapolationSeconds` | `0.25` | `{0.00, 0.25, 0.40}` | Maximum hold past resolved association bounds during reflow/overhang before easing to center; never crosses a shot boundary. |
| `CoverageRadiusSeconds` | `0.35` | `{0.20, 0.30, 0.35, 0.45}` | **Dedicated coverage-gate radius per observation, strictly independent of `GapHoldSeconds`.** With edge-aware unclipped coverage, provisional `0.35` satisfies `2 * r * f_min >= c_min` identically at any phase (`0.70 >= 0.65`). |
| `MinimumCoverageFraction` | `0.65` | `{0.50, 0.65, 0.80}` | Minimum edge-aware coverage fraction `min(1.0, length(⋃_i [t_i - r, t_i + r]) / D)`. |
| `MaxAllowedObservationGapSeconds` | `1.50` | `{1.0, 1.5, 2.5}` | Maximum permitted leading, interior, or trailing gap inside a span. |
| `MinimumObservationDensityFps` | `1.0` | `{0.5, 1.0, 2.0}` | Minimum average observation rate (`obs.Count / spanDurationSeconds`). |
| `SingleObservationMiddleMargin` | `0.20` | fixed (`[0.20, 0.80]`) | Normalized margin requiring a lone observation to lie in the middle `1 - 2 * margin` of the span. |
| `MaxSingleObservationSpanSeconds` | `1.00` | `{0.75, 1.00, 1.50}` | Maximum span duration eligible for single-observation static pan. |
| `BoundarySliverToleranceSeconds` | `0.005` | fixed (`0.005 s`) | Shot-boundary rounding sliver guard (Section 3.3). |
| `ColinearPruneTolerance` | `1e-4` | fixed (`1e-4`) | Maximum balance error when pruning redundant colinear knots post-ramp. |

Pipeline logic versioning lives in **Domain** (`MixRenderReceipt.CurrentPanPipelineVersion = 1` in `src/Trackdub.Domain/Mixing/MixRenderReceipt.cs`) so Domain never references Application. Increment it whenever resolver semantics, quality-gate rules, smoothing, or ramp algorithms change with identical `PanMappingOptions`. Add the canonical `PanMappingOptions.ComputeSha256()` value to the V2 input record only when pan is active (Section 7.3).

`PanMappingOptions.Default` starts with these provisional values and is updated with Phase 0's recorded measurements before Phase 2 ships (and re-verified in Phase 3 with real tracks). `PanMappingOptions.Validate()` rejects non-finite, out-of-range, or inconsistent values (including requiring `CoverageRadiusSeconds > 0`, `SingleObservationMiddleMargin ∈ [0, 0.5)`, and logging/enforcing the mutual-consistency invariant `2 * CoverageRadiusSeconds * MinimumObservationDensityFps >= MinimumCoverageFraction` so a perfectly regular track at the density floor is never rejected).

### 5.3 Distribution-Aware Track Quality Gate

Observations-per-second alone hides clustering (e.g., 10 observations in the first 1 s of a 10 s span passes a 1 fps density gate and guesses across the remaining 9 s). Every `ConfirmedVisible` or `ConfirmedOverlap` span `[spanStart, spanEnd]` of duration `D = spanEnd - spanStart > 0` with sorted observations at audio-clock times `t_0 < t_1 < ... < t_{n-1}` inside the span MUST pass this gate:

- **Metrics computed (in `double`):**
  - `ObservationDensityFps = n / D`
  - `CoverageFraction = min(1.0, length(⋃_{i=0}^{n-1} [t_i - r, t_i + r]) / D)`, where `t_0 < ... < t_{n-1}` are the observations inside `[spanStart, spanEnd)` and `r = CoverageRadiusSeconds` (**NOT** `GapHoldSeconds`, so tuning occlusion hold never silently retunes the quality gate). Because transcript span edges are arbitrary relative to track observation timestamps, this **edge-aware unclipped union** does not clip outer observation radii at `spanStart`/`spanEnd`.
  - `MaxObservationGapSeconds = max(t_0 - spanStart, max_{i=0}^{n-2}(t_{i+1} - t_i), spanEnd - t_{n-1})`.
- **Decision rules:**
  - **`n == 0`**: Rejected (`InsufficientTrackCoverage`, reason `ZeroObservations`).
  - **`n == 1`**: Define normalized position `u = (t_0 - spanStart) / D`.
    - Passes **only** if `D <= MaxSingleObservationSpanSeconds` AND `u ∈ [SingleObservationMiddleMargin, 1.0 - SingleObservationMiddleMargin]`.
    - Emits `PanCurveMode.StaticSingleObservation` with receipt reason `SingleObservationStaticPan` (explicitly marked static, never disguised as dynamic tracking).
    - Otherwise rejected: `SingleObservationSpanTooLong` or `SingleObservationOutsideMiddle`.
  - **`n >= 2`**: Passes **iff all three conditions hold:**
    1. `CoverageFraction >= MinimumCoverageFraction`
    2. `MaxObservationGapSeconds <= MaxAllowedObservationGapSeconds`
    3. `ObservationDensityFps >= MinimumObservationDensityFps`
    - **Exact phase-invariant consistency:** Because outer radii are not clipped at span edges, a regular `f`-fps track with `2 * r * f <= 1` produces `CoverageFraction = min(1.0, 2 * r * f)` **for every span duration `D` and every observation phase** (whereas naive edge-clipping causes a regular `1.0 fps` track at phase `0.0` to drop to `0.63` on a `10 s` span or `0.525` on a `2 s` span while passing at phase `0.5` with `0.70`). Candidate triples MUST satisfy **`2 * CoverageRadiusSeconds * MinimumObservationDensityFps >= MinimumCoverageFraction`**. With the provisional triple `(r = 0.35 s, f_min = 1.0 fps, c_min = 0.65)`, every regular `1.0 fps` track achieves `0.70 >= 0.65` (passes) regardless of phase.
    - Examples (clustering and wide-gap rejection still hold):
      - 10 observations clustered in `[0.0, 1.0]` s (`t = 0.0, 0.1, ..., 0.9`) of a `10.0 s` span with `r = 0.35 s`: unclipped union `[-0.35, 1.25]` has length `1.60`, so `CoverageFraction = 0.160 < 0.65` and `MaxObservationGapSeconds = 9.1 s > 1.50 s` — rejected on both counts despite `ObservationDensityFps = 1.0`.
      - 2 observations clustered in `[0.0, 0.1]` s of a `2.0 s` span: unclipped union `[-0.35, 0.45]` has length `0.80`, so `CoverageFraction = 0.400 < 0.65` — rejected.
      - 2 observations at the extreme edges `[0.0, 1.99]` s of a `2.0 s` span: `CoverageFraction = 0.700` passes, but `MaxObservationGapSeconds = 1.99 s > 1.50 s` catches the interior void and rejects it.
    - Rejected spans report the first failing reason (`BelowCoverageFloor`, `ExceedsMaxObservationGap`, or `BelowObservationDensity`) along with all three measured metrics in the receipt.

### 5.4 Exact 5-Stage Curve Derivation Pipeline

Use the [shared preparation workflow](../specs/acoustic-matching-phases-0-2a.md#shared-preparation-workflow)
in preview and export. Query ordered visual spans at original transcript
times. Finalize ramps in the pure builder after fitting. Use the half-open
audible range from placement to measured take end clipped to output extent.
Use the previous audible clip's actual end, shot and final balance for cut
links. Compression changes the audible end. Keep pan on the absolute picture
clock while acoustic correspondence follows the fitted speech transform.

**Stage 1 — Sampling**

- Sample on a uniform grid anchored at `clipStart` with step `dt = 1.0 / GridRateHz`, always including `clipEnd` and exact internal shot/span boundary times.
- For each grid timestamp `t`:
  - Define normalized face center `x(obs) = Clamp(2.0 * (obs.X + 0.5 * obs.Width) - 1.0, -1.0, 1.0)` and target balance map `MapBalance(x)` from Stage 2. Short interior observation gaps interpolate `x` before applying `MapBalance`; gap-expiry and extrapolation eases interpolate **balance `b`** linearly between the held mapped balance `b_hold = MapBalance(x_hold)` and `0.0`.
  - Inside a passing `ConfirmedVisible` / `ConfirmedOverlap` span:
    - If `PanCurveMode.StaticSingleObservation`, hold the single observation's face center `x(t_0)`.
    - For `t` strictly between `t_i` and `t_{i+1}`: if `(t_{i+1} - t_i) <= GapHoldSeconds`, linearly interpolate `x` in `double` (mapped via `MapBalance(x)` in Stage 2); otherwise hold `b_hold = MapBalance(x(t_i))` on `[t_i, t_i + GapHoldSeconds]` and ease `b` linearly from `b_hold` to `0.0` over `(t_i + GapHoldSeconds, min(t_{i+1}, t_i + GapHoldSeconds + GapEaseToCenterSeconds)]`, staying at `0.0` for any remainder before `t_{i+1}`.
    - For leading gap `t < t_0` inside the span: hold `b_hold = MapBalance(x(t_0))` on `[t_0 - GapHoldSeconds, t_0]` and ease `b` linearly from `0.0` up to `b_hold` over `[t_0 - GapHoldSeconds - GapEaseToCenterSeconds, t_0 - GapHoldSeconds)`, staying at `0.0` earlier in the span.
    - For trailing gap `t > t_{n-1}` inside the span: hold `b_hold = MapBalance(x(t_{n-1}))` on `[t_{n-1}, t_{n-1} + GapHoldSeconds]` and ease `b` linearly from `b_hold` to `0.0` over `(t_{n-1} + GapHoldSeconds, t_{n-1} + GapHoldSeconds + GapEaseToCenterSeconds]`, staying at `0.0` later in the span.
    - Track timestamps where the curve is eased-to-center or at `0.0` due to gap expiry so they do not count toward `FacePannedFraction`.
  - Inside an `OffScreen`, `Uncertain`, `InsufficientTrackCoverage`, or other unresolved sub-span: target balance is `0.0` (excluded from `FacePannedFraction`).
  - **Outside the resolved association range** (`t < segStart` from `ReflowTailOverrun`, or `t > segEnd` from a long TTS take):
    - Determine the nearest edge span's shot boundary (never extrapolate across a shot cut).
    - If the edge span is a passing face-tracked span, hold its boundary mapped balance `b_edge` for `d = min(MaxBoundaryExtrapolationSeconds, distanceToShotBoundary)` with `IsExtrapolated = true`, then ease `b` linearly from `b_edge` to `0.0` over `GapEaseToCenterSeconds` (`IsExtrapolated = true` during the held/eased tail past the association range). Record `ExtrapolatedLeadSeconds` and `ExtrapolatedTailSeconds` as the actual durations outside `[segStart, segEnd]` where extrapolation ran (never silently invented data).
    - If the edge span is unresolved, output `0.0` (`IsExtrapolated = false`).

**Stage 2 — Nonlinear mapping (`MapBalance`) and hard bounding:**
- Face center: `x = Math.Clamp(2.0 * (obs.X + 0.5 * obs.Width) - 1.0, -1.0, 1.0)`.
- `SoftTanh`: `b = MaxBalance * Math.Tanh(k * x)`.
- `ClampedTanh`: `b = Math.Clamp(Math.Tanh(k * x), -MaxBalance, MaxBalance)`.
- Apply `MapBalance` to all interpolated `x` samples; leave already-mapped gap-expiry and extrapolation eases in balance domain. Final clamp to `[-MaxBalance, +MaxBalance]` enforces the hard ceiling for every curve point.

**Stage 3 — Shot-local discrete one-pole low-pass smoothing:**
- Within each contiguous shot slice (resetting filter state at every mid-clip shot cut so the smoother never glides across edits):
  - `y_0 = b_0`
  - For step `m >= 1` with `dt_m = t_m - t_{m-1}`: `alpha_m = 1.0 - Math.Exp(-dt_m / tau)`, `y_m = y_{m-1} + alpha_m * (b_m - y_{m-1})`.
- Note: `y_m` remains strictly within `[-MaxBalance, +MaxBalance]` because `alpha_m ∈ (0, 1]`.

**Stage 4 — Cut-entry ramps (baked into the curve):**
- **Inter-clip cut:** If the previous audible clip ended in a different `ShotId` (both non-null, or previous clip was face-panned and current starts on a new shot) and `0 <= clipStart - prevClipEnd <= MaxCutLinkGapSeconds` and `|prevFinalBalance - y_0| > 1e-4`, linearly blend from `prevFinalBalance` toward the smoothed curve over `[clipStart, min(clipStart + CutRampSeconds, clipEnd)]`. Pin both ramp start and ramp end knots.
- **Mid-clip cut:** At each internal shot boundary `t_cut` where adjacent slices differ in `ShotId` (or transition between face-tracked and unresolved/`OffScreen`/`Uncertain`), linearly blend from the pre-cut final balance `y_pre` toward the post-cut smoothed curve over `[t_cut, min(t_cut + CutRampSeconds, nextBoundary)]`. Pin both ramp start and ramp end knots.
- Ramps are baked into `MixPanCurve` during post-fit plan finalization, so previewing any sub-range `[start, end]` yields **identical pan automation / gain curves** (identical stereo L/R balance ratios, and identical samples up to per-render peak-normalization scaling from `PreviewRangeRenderer.cs:180`) to full export.

**Stage 5 — Colinear pruning (strictly last):**
- After smoothing and cut ramps are complete, drop interior knot `i` if:
  - Knot `i` is **not** pinned (cut-ramp start/end knots, mid-clip shot boundary knots, and `IsExtrapolated` transition knots where `IsExtrapolated[i] != IsExtrapolated[i-1]` or `IsExtrapolated[i] != IsExtrapolated[i+1]` are ALWAYS pinned), AND
  - The linear interpolation error between knots `i-1` and `i+1` evaluated at `t_i` is `<= ColinearPruneTolerance` (`1e-4`).
- Pruning runs strictly last so it can never delete a cut ramp's endpoints or an extrapolation boundary knot.

### 5.5 Curve Data Model and Summary Metrics

```csharp
public enum PanCurveMode
{
    None = 0,
    DynamicCurve = 1,
    StaticSingleObservation = 2,
}

public sealed record MixPanPoint(
    double TimeSeconds,
    double Balance,
    bool IsExtrapolated = false);

public sealed record MixPanCurve(
    PanCurveMode Mode,
    double MaxBalanceBound,
    double FacePannedFraction,
    double ExtrapolatedLeadSeconds,
    double ExtrapolatedTailSeconds,
    ImmutableArray<MixPanPoint> Points);
```

`FacePannedFraction` is computed as `(duration of rendered clip driven by passing face-tracked spans, excluding unresolved/OffScreen/Uncertain sub-spans, expired gap-to-center regions, and beyond-cap eased-to-center extrapolation) / (clipEnd - clipStart)`, clamped to `[0.0, 1.0]`. This prevents a clip that is 80% unresolved and 20% tracked from inflating aggregate `FaceTrack` statistics.

---

## 6. Fallback Hierarchy, Loud Failure Policy, and Unified Mix Receipt

### 6.1 Loud Visual-Map Load Failure Policy (Recorded Judgment Call)

**Intentional trade-off:** Failing loudly on visual-map load errors will occasionally block a preview that could have rendered centered. We accept that trade-off deliberately to honor Trackdub's receipts discipline and eliminate silent regressions where corrupted, deleted, or mismatched visual evidence silently changes pan behavior back to mix-RMS.

Through acoustic Phase 2A, load the visual map and probe `AudioStartOffsetFromVideoOrigin` only for enabled pan with a selected revision. Pan failures below remain mandatory. Acoustic Phase 2B.1 adds an optional visual lookup only when pooled mode is selected and pan is off. Its typed degraded state and fingerprint behavior are defined in the [acoustic Phase 2B.1 specification](../specs/acoustic-matching-phase-2b1.md).

Whenever `RestoreOriginalPan` is `true` AND `currentState.VisualMapRevisionId` is non-null:

- Missing `IVisualMapRepository` in DI, `ReadAsync` returning `null`, `ReadAsync` throwing (I/O, JSON deserialization, SHA-256 integrity mismatch), load-time source mismatch against `(ProjectId, MediaAssetId, FingerprintSha256)`, or `IRegionalSourceAudioProbe` failure (when source media exists) **fails the mix build loudly**:
  - `PreviewMixWorkflow`: throws `InvalidOperationException`.
  - `ExportStageHandler`: fails export via `ExportStageException` with structured cause code `visual-map-load-failed`, `visual-map-source-mismatch`, or `audio-offset-probe-failed`.
- **Load-time vs. resolver `SourceMismatch`:** Source mismatch detected at workflow load time is **always a loud failure** (never silently downgraded). `SourceMismatch` inside `MixVisualAssociationIndex.Prepare` / `MixVisualAssociationResolver` (Section 4.2) is unreachable in production workflows and exists strictly as defense-in-depth for direct library/unit-test calls.
- **Mandatory user-facing recovery guidance** in every such error message: include the concrete failure reason **plus**:
  > *"Re-run visual tracking for this source, clear the visual map revision, or disable Restore Original Pan to mix without face tracking."*


### 6.2 Explicit Fallback Hierarchy (Zero Silent Fallbacks)

Evaluated per speech clip in `PreviewRangeRenderer`:

1. **`OutputChannelCount == 1`** → `Source = MonoIgnored`, `Reason = MonoOutput`. No pan applied.
2. **`RestoreOriginalPan == false`** → `Source = Disabled`, `Reason = ToggleOff`. Constant-power center (`balance = 0.0`).
3. **No visual map on project** (`VisualAssociation is null` or `VisualAssociation.Status == NoVisualMap`):
   - Run existing mix-RMS window logic (`ResolveClipPanGainsAsync`, unchanged).
   - Success → `Source = MixRmsFallback`, `Reason = NoVisualMapMixRms`.
   - Failure/missing/silent → `Source = CenterFallback`, `Reason = OriginalMixMissing | OriginalMixSilent | OriginalMixReadFailed`.
4. **Visual map exists AND clip has a valid `MixPanCurve`** (at least one passing span):
   - `Source = FaceTrack`, `CurveMode = DynamicCurve | StaticSingleObservation`, `Reason = FaceTracked | SingleObservationStaticPan`.
   - Unresolved / `OffScreen` / `Uncertain` sub-spans inside a partial/cross-shot clip ease to center within the curve; `FacePannedFraction` records the exact tracked share.
5. **Visual map exists AND clip has no valid `MixPanCurve`** (`OffScreen`, `Uncertain`, `MissingSpeaker`, `NoShot`, `NoBinding`, `UnreviewedProposal`, `StaleBinding`, `StaleAssociation`, `MissingActivity`, `AmbiguousIdentity`, `InsufficientTrackCoverage`; plus `SourceMismatch` strictly as defense-in-depth when calling the resolver directly in tests — production workflows fail loudly at load time per Section 6.1):
   - **`Source = CenterFallback`** directly with the exact unresolved reason.
   - **Invariant:** Mix-RMS fallback is **NEVER** used when a visual map exists on the project. Missing activity or ambiguous identity on a mapped project is evidence the line is off-screen/voiceover or complex — never a license to pan voice by background music.

### 6.3 Unified `MixRenderReceipt` Schema

Location: `src/Trackdub.Domain/Mixing/MixRenderReceipt.cs`. Designed once so `acoustic-matching-plan.md` Phase 1 extends its fields rather than creating a second receipt format.

```csharp
public enum MixPanSource
{
    Disabled = 0,
    MonoIgnored = 1,
    FaceTrack = 2,
    MixRmsFallback = 3,
    CenterFallback = 4,
}

public enum MixAcousticStageStatus
{
    Disabled = 0,
    Applied = 1,
    Skipped = 2,
    Fallback = 3,
}

public enum MixVisualEvidenceState
{
    NotRequested = 0,
    NoRevision = 1,
    Loaded = 2,
    AuxiliaryUnavailable = 3,
    LegacyUnspecified = 4,
}

public sealed record MixClipPanReceipt(
    MixPanSource Source,
    PanCurveMode CurveMode,
    string Reason,
    double FacePannedFraction,
    double MinBalance,
    double MaxBalance,
    double MeanBalance,
    int CurvePointCount,
    double ExtrapolatedLeadSeconds,
    double ExtrapolatedTailSeconds,
    string? DetectorProviderVersion,
    double? ObservationDensityFps,
    double? MaxObservationGapSeconds,
    double? CoverageFraction);

public sealed record MixClipAcousticReceipt(
    MixAcousticStageStatus SpectralStatus,
    string SpectralReason,
    double? SpectralWet = null,
    double? SpectralLsdBefore = null,
    double? SpectralLsdAfter = null,
    MixAcousticStageStatus RoomToneStatus = MixAcousticStageStatus.Disabled,
    string RoomToneReason = "ToggleOff",
    double? RoomToneWet = null);

public sealed record MixClipReceipt(
    int SegmentIndex,
    Guid SegmentId,
    Guid? SpeakerId,
    Guid? ShotId,
    Guid? VisualTrackId,
    MixVisualAssociationStatus? VisualAssociationStatus,
    VisualPoolingEligibility? VisualPoolingEligibility,
    MixClipPanReceipt Pan,
    MixClipAcousticReceipt Acoustic);

public sealed record MixRenderReceipt(
    int SchemaVersion,
    int FingerprintFormatVersion,
    int? PanPipelineVersion,
    string InputFingerprint,
    MixVisualEvidenceState VisualEvidenceState,
    Guid? VisualMapRevisionId,
    string? PanMappingOptionsSha256,
    RationalValue AudioStartOffsetFromVideoOrigin,
    int OutputChannelCount,
    bool RestoreOriginalPan,
    bool ApplyAcousticMatch,
    IReadOnlyList<MixClipReceipt> Clips)
{
    public const int CurrentPanPipelineVersion = 1;

    public static string ComputeInputFingerprint(
        int? panPipelineVersion,
        Guid? visualMapRevisionId,
        string? panMappingOptionsSha256,
        bool restoreOriginalPan,
        bool applyAcousticMatch,
        RationalValue audioStartOffsetFromVideoOrigin) => /* canonical little-endian SHA-256 */;
}
```

This is the Pan Phase 2 schema 1 shape. It writes `FingerprintFormatVersion = 1`
and computes the historical six-input digest shown above. Acoustic Phase 1
upgrades receipts to schema 2 and fingerprint format 2, replacing the V1
method with the canonical `MixReceiptFingerprintInputV2` method. Schema 2
adds the nullable canonical input record and `ReuseDisposition`; Phase 2B.1
schema 3 adds `MixAcousticVisualEvidence`. A schema 1 receipt remains
historical and must rerender before reuse. Incomplete V2 input writes null inputs and digest. A retryable outcome
takes precedence over incomplete inputs. Both prevent reuse.

```csharp
public enum MixReceiptReuseDisposition
{
    Reusable = 0,
    RetryRequired = 1,
    IncompleteInputs = 2,
}
```

Naming and compatibility rules:

- **Pan Phase 2 receipt version:** New receipts use `SchemaVersion = 1`. `VisualEvidenceState` is render-wide. `VisualAssociationStatus` and `VisualPoolingEligibility` are nullable on each clip. `NotRequested` and `AuxiliaryUnavailable` require null clip fields. `NoRevision` requires `NoVisualMap` and `NotEligible`, because the resolver was requested and absence is known. `Loaded` carries the actual resolver result. `RequiredFailure` produces a structured failure and no reusable `MixRenderReceipt`.
- **Evidence state ownership:** `VisualEvidenceState` records the pan visual loader. With pan disabled it is `NotRequested`. Phase 2B.1's optional acoustic lookup is recorded independently in `MixAcousticVisualEvidence`; a failed optional lookup may therefore have pan `VisualEvidenceState = NotRequested` and acoustic state `AuxiliaryUnavailable` in the same receipt.
- **Pan fingerprint compatibility:** Pan Phase 2 fingerprint format 1 contains `PanPipelineVersion`, `VisualMapRevisionId`, `PanMappingOptionsSha256`, `RestoreOriginalPan`, `ApplyAcousticMatch`, and `AudioStartOffsetFromVideoOrigin`. Acoustic Phase 1 replaces it with the single `MixReceiptFingerprintInputV2` format 2 record. The receipt stores the format version. Format 1 is historical and cannot be resumed after format 2 is introduced.
- **Canonical name from day 1:** The receipt and all new JSON use **`ApplyAcousticMatch`**. A custom converter accepts `ApplyTimbrePolish` as a legacy alias and writes only the canonical name. Acoustic Phase 1 preserves `MixPlan`'s explicit public constructor signature, legacy parameter name and public property; the new canonical property forwards to the same stored value. `MixPlan` has no deconstruction API to preserve. Saved plans snapshot resolved enablement and mode and cannot override current effective options. See the [Phase 1 contract](../specs/acoustic-matching-phases-0-2a.md) for the shared backing value and canonical JSON rules.
- **Separation of association vs. quality-gate outcomes:** `MixClipReceipt.VisualAssociationStatus` records the Domain association outcome (e.g., `ConfirmedVisible`, `ConfirmedOverlap`, `PartialCoverage`, `CrossShot`). If a confirmed span fails the pan track quality gate (Section 5.3), `Pan.Source` becomes `CenterFallback` and `Pan.Reason` records the exact gate failure (`ZeroObservations`, `SingleObservationOutsideMiddle`, `SingleObservationSpanTooLong`, `BelowCoverageFloor`, `ExceedsMaxObservationGap`, `BelowObservationDensity`).
- **Receipt header defaults:** `PanMappingOptionsSha256` is populated from the active `PanMappingOptions.ComputeSha256()` only when `RestoreOriginalPan` is true. It is null when pan is inactive. In Phases 0–2A, `VisualMapRevisionId` is null and `AudioStartOffsetFromVideoOrigin` is `new RationalValue(0, 1)` when no map is selected or when pan is false. Pooled acoustic visual evidence is recorded by its own active inputs under Phase 2B.1.
- **Multi-span aggregation on `MixClipPanReceipt`:** When a cross-shot or partial clip spans multiple confirmed sub-spans (`ConfirmedVisible`/`ConfirmedOverlap`), the receipt reports **weakest-link (worst-case)** gate metrics across those confirmed spans so it highlights the weakest link: `ObservationDensityFps = min(...)`, `MaxObservationGapSeconds = max(...)`, `CoverageFraction = min(...)` (`null` when zero confirmed spans exist). `DetectorProviderVersion` uses the single version string when uniform across confirmed spans, or a deterministic ordinal-sorted, distinct, comma-joined string (e.g., `"blazeface@1.0,metrika-small@1.0"`) when multiple detector versions contributed (`null` when zero confirmed spans exist).
- **Acoustic fields in Pan Phase 2:** Populate truthful `Disabled` (when toggle off) or `Applied` / `Skipped` (with reason `"NotMeasuredInPanPhase2"` / `"VocalStemMissing"` / `"SourceTooShort"`) without altering existing spectral/room-tone DSP behavior.
- **Surfacing (all optional/nullable for backward compatibility):**
  - `PreviewRangeRenderResult.Receipt` (`MixRenderReceipt? Receipt = null`)
  - `PreviewMixStageResult.MixReceipt` (`MixRenderReceipt? MixReceipt = null`)
  - `ExportManifest.MixReceipt` (`MixRenderReceipt? MixReceipt = null`)
- **Range-scoped curve summary statistics:** `MinBalance`, `MaxBalance`, and `MeanBalance` are computed over the clip's actual rendered overlap with the request's `[StartSeconds, EndSeconds]` in `PreviewRangeRenderer` (duration-weighted mean of the piecewise-linear curve, or the static balance for constant pan). Receipts are therefore **range-scoped**: a partial preview that clips part of a line legitimately records different balance statistics than a full export and is not expected to match them.

---

## 7. Renderer Performance, Benchmarks, and Export Resume Invalidation

### 7.1 Piecewise-Linear Constant-Power Gain Ramp

In `PreviewRangeRenderer.MixTakeIntoOutput`, add an overload consuming `MixPanCurve` with **zero per-sample trigonometry** and **zero per-clip heap allocations** (using `stackalloc` or small pooled arrays for subdivided knots):

- Constant-power law: `angle = (Clamp(balance, -1, 1) + 1) * π / 4`, `left = cos(angle)`, `right = sin(angle)`.
- **Subdivision threshold (mathematically verified):** Linearly interpolating `(left, right)` between two constant-power endpoints introduces chord error proportional to `(Δθ)² / 8` where `Δθ = Δbalance * π / 4`.
  - At `|Δbalance| = 0.10`, worst-case gain error is `7.70e-4` and power error `|g_L² + g_R² - 1|` is `1.54e-3` (exceeds `1e-4`).
  - At **`|Δbalance| <= 0.025`**, worst-case gain error across `[-1, 1]` is **`4.82e-5`** and power error is **`9.64e-5`** (strictly `< 1e-4` for both).
  - Therefore, the renderer subdivides any curve interval where `|Δbalance| > 0.025` into `ceil(|Δbalance| / 0.025)` equal sub-intervals. (For a typical `±0.35` bounded curve, even a full-range cut ramp splits into at most 28 sub-intervals.)
- Inner sample loop per sub-interval:
  - `float dLeft = (endLeft - startLeft) / spanSamples;`
  - `float dRight = (endRight - startRight) / spanSamples;`
  - Advance `left += dLeft; right += dRight;` linearly across the interval.
- **Explicit unit test assertion:** Verify `max(|g_L - cos θ|, |g_R - sin θ|) < 1e-4` and `max(|g_L² + g_R² - 1|) < 1e-4` across both `[-0.5, +0.5]` and `[-1.0, +1.0]` full-range ramps.
- **`DubbedSpeechDriverRenderer`** (`src/Trackdub.Application/LipSynthesis/DubbedSpeechDriverRenderer.cs:50`): explicitly pass `RestoreOriginalPan = false` so lip-synthesis driver audio always stays centered regardless of project pan settings.

### 7.2 Microbenchmark Coverage

Add `SpeechTakePanMixing` benchmarks in `src/Trackdub.Benchmarks.Micro/MediaMixingBenchmarks.cs`:
- Static constant-power pan baseline (current `MixTakeIntoOutput` shape, 10 s at 48 kHz stereo).
- Time-varying subdivided piecewise-linear ramp (25 Hz curve with crossing + cut ramp).
- Assert zero per-call heap allocation and compare throughput directly against baseline before Phase 2 merges.

### 7.3 Canonical Receipt Fingerprint and Export Resume

Pan Phase 2 routes preview and export through shared preparation. In V1
normalize inactive pan fields as below, use `INCOMPLETE:1` until the six
inputs are resolved, and retain existing export gates. Never reuse a failed
fit or incomplete snapshot. V1 always rerenders export regardless of
generation or digest completeness. The following V2 rules apply from acoustic Phase 1.

Acoustic Phase 1 supersedes the six-input pan fingerprint with the single
`MixReceiptFingerprintInputV2` defined in the [acoustic Phase 0–2A
specification](../specs/acoustic-matching-phases-0-2a.md). The same immutable
record feeds preview, execution snapshots, direct export calls and manifests.
There is one Domain canonical encoder and one SHA-256 method. `FingerprintFormatVersion`
is 2. `StageArtifactResumeEvaluator` remains pure and never probes or reads
media.

When pan is active, populate `PanPipelineVersion`,
`PanMappingOptionsSha256`, `VisualMapRevisionId`, `RestoreOriginalPan` and the
exact `AudioStartOffsetFromVideoOrigin`. When pan is inactive, normalize the
pan pipeline version, options hash and map revision to null and the offset to
`RationalValue(0, 1)`. Changing inactive pan options, map revisions or offsets
does not invalidate export reuse. `ApplyAcousticMatch` remains a separate
control. Inactive acoustic mode and DSP parameters are null in the active
input record. Phase 2B.1 records optional visual inputs separately when requested.
Keep auxiliary associations on acoustic spans. Pan automation remains
independent of pooled, local and dry decisions, including `MixedPerSpan`
spectral rollups. The latter are separate from visual pooling summaries.

The full-plan digest uses original take hashes and deterministic fit recipes.
Store measured fit results separately. Preview uses the [closure projection](../specs/acoustic-matching-phases-0-2a.md#preview-cache-key)
with full output extent and separate range and normalization scope. Render mono speech through EQ and room before pan.

The V2 record covers every mix-affecting artifact and parameter. This
includes normalized source, original mix, vocal and ambiance stems, speech
takes and fit data, exact acoustic reference windows and alignment, media
clip content/ranges/placement/gain, background content, ducking regions and
mix controls. Reuse verified artifact hashes. Do not rely on paths, declared
inputs or revision labels as content identity. Downstream container, subtitle
and encoder choices remain separately checked by export gating.

`DubbingExecutionSnapshot.CaptureExecutionSnapshot` writes the reserved
`INCOMPLETE:2` snapshot value. It is a typed incomplete state represented by
a reserved string in the current dictionary, never a hash. The async
`MixReceiptFingerprintInputBuilder` replaces it with a complete V2 digest
before resume assessment. `PreviewMixWorkflow` uses the same builder. Every
`ExportStageHandler` invocation also calls the builder, including direct
calls outside `DubbingPipelineEngine`. If active content cannot be hashed,
render may proceed with a non-reusable disposition; the resulting
manifest is not reusable. On complete builds `ExportManifest.MixReceipt` stores the complete
canonical input record and the digest built from that record.

Format 1 is preserved for historical reads. `StageArtifactResumeEvaluator`
accepts reuse only when the current snapshot and manifest both contain a
complete V2 digest, the digests match ordinally, the receipt schema is
supported, and `ReuseDisposition == Reusable`. A schema 1 or fingerprint
format 1 manifest is rerendered once to establish V2 inputs.

Each skip or fallback cause has `Deterministic` or `Retryable` failure class.
Missing stem, unavailable pool, measured insufficiency and known conflicts
are deterministic when all corresponding inputs are complete. Transient
artifact reads, store outages and environment-dependent DSP errors are
retryable. A matching digest never makes a retryable degraded export reusable.
Persist `ReuseDisposition = RetryRequired` for that result and refuse resume.
Cancellation has no reusable manifest.

The pan verification matrix therefore asserts that changing
`PanMappingOptionsSha256`, map revision or audio offset invalidates only when
`RestoreOriginalPan` is true. With pan false, mutate those inactive values
and assert they normalize away. A selected pooled-acoustic mode has separate
active evidence tests in the acoustic specification.

---

## 8. Phase 0–2 Roadmap, Golden Vectors, Fake Harness, and Verification Matrix

### 8.1 Phase 0: Fixtures, Sweep Harness, and Golden Vectors (`scripts/pan-sweep/`)

Runs immediately with Python 3 stdlib (zero .NET 11 dependency):

- **`scripts/pan-sweep/schema.json`**: shared JSON fixture recipe schema consumed by both Python `sweep_pan.py` and Phase 2 C# `Trackdub.Tools pan-lab`. Supports:
  - Embedded synthetic clip/track descriptions (reproducible in Git).
  - External private-media recipes (paths outside Git, SHA-256 hashes + recipes checked in Git, matching the Metrika private-media rule).
- **Five required fixture scenes** (authored with BlazeFace-equivalent / hand-authored tracks until Phase 3 substitutes real Metrika tracks):
  1. Dialogue two-shot (speakers left and right alternating across cuts).
  2. Single speaker crossing frame (`x: -0.7 → +0.7`).
  3. Off-screen line over reaction shot (reviewed `OffScreen` — must center cleanly).
  4. Voiceover over B-roll (missing activity / no binding — must center cleanly when mapped).
  5. Loud-score scene (off-center music bed with centered speaker — demonstrates mix-RMS failure vs. face pan).
- **`scripts/pan-sweep/sweep_pan.py`**:
  - Implements exact Section 5 math in Python `float64`.
  - Renders A/B stereo WAVs (center, mix-RMS, face pan across swept `MaxBalance`, `CurveShape`, `k`, `tau`, `CoverageRadiusSeconds`, `MinimumCoverageFraction`, `MaxAllowedObservationGapSeconds`, `MinimumObservationDensityFps`), enforcing `2 * CoverageRadiusSeconds * MinimumObservationDensityFps >= MinimumCoverageFraction` so candidate triples never contradict the density floor.
  - Reports balance curve variance, max slew rate (balance/s), `FacePannedFraction`, skip/fallback counts, and generates a Markdown report + human listening-notes template.
- **`--export-golden`:** Writes deterministic golden vectors under `tests/Trackdub.Application.Tests/Fixtures/PanCurveGolden/` covering:
  1. Stationary face (tests colinear pruning to 2 points).
  2. Frame crossing (`SoftTanh` and `ClampedTanh`).
  3. Interior occlusion gap (`<= GapHoldSeconds` interpolation vs. `> GapHoldSeconds` hold + ease-to-center).
  4. Inter-clip cut ramp (gap `<= MaxCutLinkGapSeconds` vs. long gap).
  5. Mid-clip shot cut ramp and transition to `OffScreen`.
  6. Single observation inside middle 60% (passes as `StaticSingleObservation`) vs. near edge (rejected) vs. span `> MaxSingleObservationSpanSeconds` (rejected).
  7. Clustered-sparse rejection (10 obs in first 1 s of a 10 s span).
  8. Reflow lead and overhang tail extrapolation capped at `MaxBoundaryExtrapolationSeconds` then eased to center, with `IsExtrapolated` transition knots pinned.
  9. Colinear pruning safety (verifies cut-ramp endpoints survive pruning).

**Phase 0 deliverable:** Recorded chosen values for `MaxBalance`, `CurveShape`, `CurveSteepness`, `SmoothingTimeConstantSeconds`, `GapHoldSeconds`, `GapEaseToCenterSeconds`, `CoverageRadiusSeconds`, `MinimumCoverageFraction`, `MaxAllowedObservationGapSeconds`, `MinimumObservationDensityFps`, listening notes, and checked-in golden vectors.

### 8.2 Phase 1: Domain Plumbing, Curve Builder, Parity Tests, and Fake Harness

- Add `MixVisualAssociationResolver` + `MixVisualAssociationIndex` (`Trackdub.Domain/VisualTracking/`), `MixPanCurve` (`Trackdub.Domain/Mixing/`), optional `init` properties on `MixSpeechClip`.
- Add `PanMappingOptions`, `PanCurveBuilder`, `AudioOriginOffsetCache` (`Trackdub.Application/Mixing/`).
- Wire `VisualMapRevision?`, `ExpectedSourceSha256`, `AudioStartOffsetFromVideoOrigin`, `PanMappingOptions?` into `MixPlanBuildRequest` and `MixPlanBuilder`.
- **Golden-vector parity test:** `tests/Trackdub.Application.Tests/PanCurveGoldenVectorTests.cs` loads every JSON file under `Fixtures/PanCurveGolden/` and asserts C# `PanCurveBuilder` reproduces `Mode`, `FacePannedFraction`, `ExtrapolatedLeadSeconds`, `ExtrapolatedTailSeconds`, and every point's `(TimeSeconds, Balance, IsExtrapolated)` within **`1e-6` absolute tolerance** (validating the `double`-throughout precision contract).
- **End-to-end fake decoder/detector harness (closing PR #1056 deferral):** Add reusable `FakeExactSourceFrameDecoder` (`IExactSourceFrameDecoder` + `IExactSourceFrameSession`) and `FakeSourceFaceCandidateDetector` (`ISourceFaceCandidateDetector`) in `tests/Trackdub.TestDoubles/`, wired via `TrackdubSdkSessionFactory` (mirroring `MultiShotRegionalSeparationTests.cs:155-160`). Add E2E SDK tests exercising `ProposeVisualTracksAsync` → `ReviewVisualBindingAsync` → `MixPlanBuilder` (covering fixed-rate and `TargetFramesPerShot` policies, sparse/clustered track rejection, and stale revision rejection).

### 8.3 Phase 2: Renderer, Receipts, `pan-lab`, Resume Invalidation, and Verification Matrix

- Add `MixRenderReceipt` (`Trackdub.Domain/Mixing/MixRenderReceipt.cs`) with `ApplyAcousticMatch` and legacy `ApplyTimbrePolish` JSON deserialization alias.
- Update `IPreviewRangeRenderer` (`PreviewRangeRenderResult.Receipt`), `PreviewRangeRenderer` (subdivided piecewise-linear gain ramp, explicit fallback hierarchy, receipt generation), `PreviewMixWorkflow`, `ExportStageHandler`, `ExportManifest`, `StageArtifactResumeEvaluator`, `DubbedSpeechDriverRenderer`.
- Add `Trackdub.Tools pan-lab` command consuming `scripts/pan-sweep/schema.json` and real `VisualMap` JSON through production C# `PanCurveBuilder` + `PreviewRangeRenderer`, preparing directly for Phase 3 real-track recalibration.
- Add `SpeechTakePanMixing` microbenchmark in `MediaMixingBenchmarks.cs`.

#### Verification Matrix (Required Tests)

| Area | Required Test Assertions |
|---|---|
| Domain resolver | Every `MixVisualAssociationStatus`; `MixVisualAssociationIndex.Prepare` validates and hashes tracks once across many clips; per-span `Visible` vs. `Overlap` (`ContributeAndReceive` vs. `ReceiveOnly`) authoritative on `CrossShot` clips with display-only `MixedPerSpan` rollup (never emitted on a span); `OffScreen`/`Uncertain`/`Proposed`/`Rejected`/`Stale`; tampered `VisualTrack.Proposal` hash/ID; producer-version mismatch; missing/blank `ExpectedSourceSha256` rejected as `SourceMismatch` (direct resolver defense-in-depth); cross-shot sets clip `ShotId`/`TrackId`/`MeanFaceAreaFraction` to `null` while preserving per-span `MeanFaceAreaFraction`; multi-version `DetectorProviderVersion` deterministic comma-join; pre-reflow query window used despite `ReflowTailOverrun`. |
| Clock offset & caching | Delayed (`+0.100 s`) and negative-start (`-0.040 s`) worked examples verified end-to-end; floor-start/ceil-end rounding; 5 ms shot-boundary sliver guard; `AudioOriginOffsetCache` hits once per `(fingerprint, video stream, audio stream selector)` across repeated preview calls and separates distinct audio streams; probe failures not cached. |
| Quality gate | Regular `1.0 fps` track passes provisional `(r = 0.35, f_min = 1.0, c_min = 0.65)` across multiple phases (`0.0`, `0.25`, `0.5`, `0.99`) on both short (`2 s`) and long (`10 s`) spans under edge-aware unclipped coverage; clustered-sparse (10 obs in 1 s of 10 s, `cov = 0.160`) and short clustered pair (2 obs in 0.1 s of 2 s, `cov = 0.400`) rejected; extreme edge pair (`[0.0, 1.99]` in `2 s`) rejected by `MaxObservationGapSeconds`; independent `CoverageRadiusSeconds` unaffected by changing `GapHoldSeconds`; single-obs middle passes as `StaticSingleObservation`, edge/too-long rejected. |
| Curve builder | Soft/clamped `tanh`, hard bound clamp, smoothing reset at shot cuts, gap hold + ease-to-center, boundary extrapolation cap + ease + `ExtrapolatedLeadSeconds`/`ExtrapolatedTailSeconds` + pinned `IsExtrapolated` knots, inter-clip and mid-clip cut ramps, colinear pruning runs strictly after ramps, `FacePannedFraction` exactness, Python golden vectors within `1e-6`. |
| Renderer | Constant-power subdivision (`|Δbalance| <= 0.025`) asserts `max gain err < 1e-4` and `max power err < 1e-4` on `[-0.5, +0.5]` and `[-1, +1]`; curve interpolation exactness; mono ignores pan; fallback hierarchy split (no-map → `MixRmsFallback`, map-present unresolved → `CenterFallback`, never mix-RMS); `DubbedSpeechDriverRenderer` stays centered; `TailOverhangFitter` compression updates audible bounds and following cut links. |
| Loud error policy | With `RestoreOriginalPan == true` and non-null `VisualMapRevisionId`, missing repo, `null` return, corrupt JSON/SHA throw, load-time source mismatch, or failed audio probe fails mix build loudly and message contains recovery instruction (*"Re-run visual tracking for this source, clear the visual map revision, or disable Restore Original Pan to mix without face tracking."*). Through acoustic Phase 2A, when `RestoreOriginalPan == false`, workflows do not load or probe visual evidence. The Phase 2B.1 lab and Phase 2B.2 pooled mode may request it as an auxiliary input. Failure records a degraded acoustic outcome and continues through guarded local EQ or dry. |
| Independence & parity | Through acoustic Phase 2A, all 4 combinations of `RestoreOriginalPan` × `ApplyAcousticMatch` are checked in plan building and workflows. Pan-off skips loading and probing. Changing map revision, pan options or offset invalidates only with pan enabled. With pan off, mutate all three and verify reuse. Preview windows retain identical pan automation and gain curves, including cut ramps, and range-scoped receipt statistics may differ. |
| Receipts & persistence | Pan Phase 2 writes receipt schema 1 with explicit visual evidence state and nullable association/visual-pooling fields. Acoustic Phase 1 migrates to schema 2 and canonical fingerprint format 2, preserving legacy data without invented measurements. Phase 2B.1 defines schema 3 span and auxiliary evidence in the lab. Phase 2B.2 enables production writes. Snapshot, export and manifest share full V2 identity. Preview projects those inputs to its closure. The snapshot incomplete sentinel cannot match. Direct `ExportStageHandler` calls build the same record. Retryable acoustic failures are never reusable. `StageArtifactResumeEvaluator` stays pure. |
| E2E SDK & benchmarks | `ProposeVisualTracksAsync` → `ReviewVisualBindingAsync` → `MixPlanBuilder` → `PreviewRangeRenderer` via fake decoder/detector harness; `MediaMixingBenchmarks` baseline vs. ramp shows zero per-call heap allocation and no regression. |

### 8.4 Non-Goals and Deferred Work

- Surround / Atmos placement (stereo balance only).
- Automatic speaker identification or unreviewed-proposal panning.
- Distance simulation belongs to [acoustic Phase 3D](../specs/acoustic-matching-phase-3d.md). Preserve per-span evidence. The optional estimator reads timestamped observations from the shared visual index. Face size never selects a speaker or changes stereo balance.
- Lip-sync or dubbed audio timing modifications.
- Flipping `RestoreOriginalPan` default to `true` (Phase 3 decision based on real-track listening evidence).
- Removing the public `MixPlan.ApplyTimbrePolish` compatibility alias (owned by a separate reviewed deprecation decision; Phase 1 uses `ApplyAcousticMatch` as the canonical property and JSON name).
