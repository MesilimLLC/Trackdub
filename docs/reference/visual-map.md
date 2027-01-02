# Speaker and visual map revisions

A project can store visual evidence without installing an inference model. Inspect it locally with

```sh
trackdub project info --project ./scene.trackdub
trackdub visual-map show --project ./scene.trackdub
trackdub visual-map show --project ./scene.trackdub --json
```

Project info reports the stored revision ID when present. The show command verifies the manifest against its recorded digest and project media metadata. JSON includes the project ID, source status, whether a map exists and the saved revision when available. An empty project returns `hasMap: false`. A missing or corrupt referenced manifest reports failure. A changed or missing video can still have historical evidence. Inspect source status before using it.

## Review an existing proposal

Use the revision ID and zero-based index in `revision.map.bindings` returned by `show --json`. Check the speaker, track and exact source range before recording a decision.

```sh
trackdub visual-map review --project ./scene.trackdub --revision <revision-id> --binding 0 --decision confirm
```

Use `reject` to decline a pending proposal. This operation acquires the project lock, checks that the source is available, and requires the revision to remain current. The JSON receipt identifies the new revision and its parent. Read the updated revision before reviewing a second proposal. Review changes only the identity binding. It cannot authorize voice cloning, declare speech activity or request face repair.

## SDK workflow

Use `TrackdubSession.VisualMaps` for the project opened by the session. Use the same project and video asset IDs as the workspace. To edit an existing revision, load it by the ID returned with the project state and pass that ID back when saving. A null expected parent creates the first revision only.

```csharp
var state = await session.Workspace.Project.OpenAsync(token);
var media = state.ProjectState.MediaAsset ?? throw new InvalidOperationException();
var current = await session.VisualMaps.ReadAsync(media.ProjectId, media.Id, state.VisualMapRevisionId, token);
if (current is not null)
{
    var edited = current.Map with { Bindings = reviewedBindings };
    var saved = await session.VisualMaps.PublishAsync(edited, current.Id, token);
}
```

For an individual proposed link, use `session.ReviewVisualBindingAsync(revisionId, index, BindingStatus.Confirmed, token)` or `BindingStatus.Rejected`. Use the low-level repository for trusted map producers. A concurrent edit requires reload and reconciliation. Publishing a new revision preserves previous manifests and speaker references. Historical speaker IDs may have been merged. Resolve them against current project state before proposing a new binding.

## Evidence boundaries

- All ranges are half-open in source presentation timestamps. Sample offsets round down. First frame at or after a timestamp rounds up. The decode recipe identifies any crop or display transform applied before normalizing coordinates.
- Observations describe sampled frames. A shot or binding interval provides no guarantee of continuous visibility. Neither identity nor speaking activity grants permission to synthesize speech or modify video.
- Schema migration 36 adds revision metadata and historical speaker references. Keep the project database and `artifacts/visual-map/` together when moving or backing up a project. Older builds that only support schema 35 cannot open upgraded databases.
- A dedicated SQLite write transaction checks the expected parent and active speaker ownership. A create-only file promotion precedes commit. An interruption can leave an unreferenced manifest. Only committed rows select readable revisions.
- This layer stores sparse metadata and loads one manifest on demand. Automatic tracking, dense mask storage, overlap extraction, candidate scoring, approval and repair are separate capabilities. Treat map JSON as private project data.

## Conditioning grids

Visual conditioning uses an explicit grid anchor. `SourceOrigin` preserves the original source-global exact-cell contract. `ShotStart` phases the grid at the selected track's shot start, clips only the requested range edges and marks partial cells. `InferenceRange` rebases a separation grid to the effective audio range and records zero-based inference timestamps; it requires the caller's once-enumerated source timeline and rejects any source-frame gap. Staging never restamps a canonical mask onto a trimmed inference origin, and every artifact must exactly match its shot-local cell, track, recipe and byte count.

## Shot-local track proposals

`VisualFrameSamplingPlanner` builds the shot-local sampling plan. Fixed-rate mode selects one real source PTS nearest each `1/SampleFps` cell. Setting `FaceTrackSamplingPolicy.TargetFramesPerShot` instead divides the shot into that many equal rational source-clock cells, with at most one real frame per cell and never an invented PTS. Target count is bounded by `MaximumFramesPerShot` and participates in sampling-policy identity. Empty cells are explicit source gaps, never a real frame with no face.

`TrackdubSession.ProposeVisualTracksAsync` enumerates the real source PTS once per source, decodes the union of requested shot frames in one verified session, and publishes deterministic proposal tracks through `VisualTrackProposalService`. Proposal identity includes the project/media source, shot, detector model/revision/graph/recipe and sampling policy. A same-evidence rerun is a no-op. Changed evidence replaces only unreferenced proposals; manual, confirmed, bound, active or conditioning-referenced tracks are preserved, and ambiguous ID/overlap conflicts publish nothing. Proposals never confirm a speaker.

## Multi-shot semantic orchestration and mask preparation

`RegionalAudioTrim` plans exact or inward-contained separation audio ranges using checked `Int128` rational clock arithmetic. Per-edge trim caps (0–100 ms, default 20 ms) are verified directly as exact rational durations without rounding caps up to PTS ticks, LCM jumps, or outward rounding. Container audio stream start offsets (`IRegionalSourceAudioProbe`) are converted exactly to the decoder's `1/sample_rate` clock; fractional conversions block rather than rounding.

`TrackdubSession.PrepareMultiShotMasksAsync` validates all targets upfront in mask-optional mode (`MultiShotTargetValidator`), exports all missing/stale shot frames in one verified `IExactSourceFrameSession.ExportFramesAsync` pass, and releases the project lock before returning. `TrackdubSession.PublishPreparedMasksAsync` recomputes the trim and `InferenceRange` grid, verifies per-mask byte counts/SHA-256 against `MaskReviewEvidence.ReviewedMasks` and `TrackerRecipeJson`/`TrackerRecipeSha256`, and publishes complete coverage via `VisualConditioningPublicationService`.

`TrackdubSession.SeparateReviewedShotsAsync` acquires a single batch-owned `ProjectLock`, probes audio format and enumerates real PTS once, validates every shot target upfront before any model executes, and separates shots sequentially (concurrency = 1) with non-owning child leases, per-shot `InferenceRange` masks, explicit `CombinedWithGenericFallback` support, and ordered per-shot/parent receipts (never a merged cross-shot WAV).

## Explicit overlap and face review

With a current reviewed project and locally installed, hash-pinned model package:

```sh
trackdub face-detect --project ./scene.trackdub --revision <revision-id> --frame-pts <original-pts> --model metrika-face-medium
trackdub face-detect --project ./scene.trackdub --revision <revision-id> --frame-pts <original-pts> --model metrika-face-small
trackdub face-detect --project ./scene.trackdub --revision <revision-id> --frame-pts <original-pts> --model yunet
trackdub rescue-blind-overlap --project ./scene.trackdub --start-seconds 19.25 --end-seconds 20.25 --source-count 3 --model sepformer-libri3mix --audio-only
trackdub rescue-overlap --project ./scene.trackdub --speaker <speaker-id> --start-seconds 19.25 --end-seconds 20.25 --model voxlock@int8 --audio-only
trackdub rescue-visual-overlap --project ./scene.trackdub --revision <revision-id> --speaker <speaker-id> --track <track-id> --start-pts <start-pts> --end-pts <end-pts> --model av-mossformer2
```

- Face preview is a fixed CPU-only operation and refuses required non-CPU provider pins. Boxes are review candidates; the operation neither creates identities nor writes the map. Only exact zero-origin, unrotated, square-pixel source frames are supported.
- Explicit blind and enrolled rescue require a verified zero-origin, single-stream original audio clock and the untrimmed normalized mix fingerprint. They refuse an interval outside actual audio coverage, including a silently truncated clip. Legacy automatic ASR-source routing is unchanged. Blind output order never establishes speaker identity; enrolled rescue additionally requires an independent clean turn. `--audio-only` avoids candidate ASR; neither route modifies the accepted transcript.
- Reviewed visual rescue requires complete synchronized, confirmed mouth-frame evidence on the current map revision and the exact original audio region. It emits an audition file and provenance receipt only; it does not provide automatic transcript, identity or lip-synthesis authorization.
- VoxLock, YuNet and Metrika Small/Medium have pinned upstream downloadable artifacts. Metrika Small is an explicit fixed-CPU, original-size dynamic-padding YuNet profile; it neither consumes keypoints nor changes the BlazeFace default. The Libri3Mix and MossFormer2 native exports **are not published in their upstream model-card repositories**; use the verified local package or an independently configured authorized digest-addressed mirror (`TRACKDUB_MODEL_MIRROR_BASE_URL` and `TRACKDUB_MODEL_MIRROR_LAYOUT`). Public automatic acquisition is not available for these derived graphs without a configured eligible mirror. See the [risk acceptance record](../legal/TIER2_OVERLAP_FACE_MODEL_RISK_ACCEPTANCE_2026-12-30.md). All new candidates require explicit selection; none is a production default or quality qualification.
