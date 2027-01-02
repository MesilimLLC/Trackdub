# Handoff: three core fixes surfaced by the gated core-pin bump

Written 2027-01-01. Repository `MesilimLLC/Trackdub` (core). This file is not committed.

## Why this exists

- Gated PR [MesilimLLC/Trackdub-gated#290](https://github.com/MesilimLLC/Trackdub-gated/pull/290) bumps the pinned core submodule `9efc7c17` → `7ed12a36` (this checkout's `main` HEAD, merge of #1065).
- The AWS DevOps bot review comment on that PR ([issuecomment-8281998761](https://github.com/MesilimLLC/Trackdub-gated/pull/290#issuecomment-8281998761)) lists five low-severity findings. The two gated-side ones are already fixed in gated `1e8316a4` (see "Downstream" below). The remaining three are defects in core code at `7ed12a36` and cannot be fixed from gated, where `external/Trackdub` is a read-only pin.
- This handoff is the work order for those three. Implemented 2027-01-01: fix 3 → [core PR #1073](https://github.com/MesilimLLC/Trackdub/pull/1073) (`bugfix/diarization-nonfinite-tolerance`, `d87bac85`); fixes 1+2 → [core PR #1074](https://github.com/MesilimLLC/Trackdub/pull/1074) (`bugfix/libvlc-paused-seek-settlement`, `2795e01a`). After both merge, repin gated and re-run its rendered-seek suites (see Downstream).

## Evidence status — read this first

- The bot's probes were fake/reflection-based: a clamping fake backend for the gated findings, and direct `PausedSeek` / `DiarizationTurnDecoder` construction by reflection for the core ones. Results quoted below are the bot's.
- The three code defects below were re-verified by inspection at `7ed12a36` on 2027-01-01 (line numbers are for that SHA).
- **Not verified anywhere:** real LibVLC behaviour for fixes 1–2 (no live runtime in the bot's run, none in the inspection), and whether real providers ever emit NaN for fix 3. Fix 1 and 2 need the live suite (`tests/Trackdub.Media.Tests/LibVlcPausedSeekLiveTests.cs`, opt-in via `TRACKDUB_PLAYBACK_INTEGRATION=1`; its generated clip paints each frame's index into the picture) before/after the change.

---

## Fix 1 — paused seek on still/black content waits out the full 2 s timeout

**Where:** `src/Trackdub.Media.Playback/LibVlcCompositedPlaybackBackend.cs`
- `PausedSeekPictureTimeout` = 2 s (line 24); `RewindPictureTimeout` = 500 ms for seeks to zero (line 241).
- `PausedSeek.Matches` (lines 551–552) returns `false` when the arriving picture's bytes equal `pictureBefore`.
- `SeekPausedAsync` (lines 231–256) blocks until the seek settles, retrying `player.Time` once at half the timeout (lines 246–255).

**Problem:** on black or still content the target picture is byte-identical to the pre-seek picture, so `Matches` never fires and every paused seek blocks `SeekAsync` for the full 2 s. During that wait `GetSnapshotAsync` also keeps reporting the previous target (line 378), so a caller reading position mid-seek sees stale data. Bot probe: `realTimeout=00:00:02`, `Matches(identical)=False`, settled only after the timeout.

**Constraint the fix must respect:** `Matches` compares bytes precisely because LibVLC redisplays the paused picture (same bytes) when a seek is issued (comment at line 550). Blindly accepting an identical picture risks settling on the *old* frame before the new one arrives — the regression core #1067 (`2f777296`, `48c82f2a`, `703fab7e`) exists to prevent.

**Suggested direction (core owner's call):**
- Treat an identical arriving picture as settling the seek after a short confirmation — e.g. a second identical frame callback, or a brief grace window well under 2 s — rather than only at timeout.
- Or keep byte comparison but settle identical-content seeks at a short dedicated timeout (the to-zero `RewindPictureTimeout` at line 241 is precedent for a shorter identical-picture budget).

**Acceptance:**
- Unit test: `PausedSeek` fed an identical picture settles promptly (new behaviour), while a *different* picture still settles via `Matches` and an unchanged pre-seek redisplay does not settle the seek early (the #1067 case).
- Live test (`LibVlcPausedSeekLiveTests`, `TRACKDUB_PLAYBACK_INTEGRATION=1`): seek between two identical frames (black head/tail of the generated clip) returns in far less than 2 s and shows the target frame index.

## Fix 2 — a timed-out paused seek is indistinguishable from a landed one

**Where:** same file.
- `PausedSeek.IsSettled => shown || Elapsed >= timeout` (line 548) — timeout alone settles.
- `GetSnapshotAsync` (lines 377–379) reports `seek.Target` once settled; the frame callback stamps `PresentationTime = seek.Target` on the same condition (line 478).
- `SeekPausedAsync.Done()` (line 245) also keys off `IsSettled`.

**Problem:** if LibVLC drops a paused seek and its one retry (line 254), the seek "settles" by timeout, the snapshot reports the target as if it landed, and gated's off-cursor detection (`ShowRenderedCursorFrameAsync` → `IsAtCursor`) sees nothing wrong — no further retry, wrong frame stays on screen. Bot probe: a `PausedSeek` with a 100 ms timeout and no picture read settled after 150 ms.

**Suggested direction:**
- Split the concepts: keep a wait-completion signal for `SeekPausedAsync`/`Done()`, but expose *shown* separately, and have `GetSnapshotAsync` (and the `PresentationTime` stamp) only claim the target when the picture actually arrived. A timed-out-unshown seek should keep reporting `PreviousTarget ?? PreviousPosition` (the current unsettled behaviour at line 378), optionally with `WarningMessage` set.
- Check every `IsSettled` consumer (lines 206, 245, 378, 478) and assign each to the right signal.

**Acceptance:**
- Unit test: seek with no picture ever arriving → snapshot position ≠ target after timeout; seek whose picture arrives → snapshot = target.
- Live test: existing dropped-seek scenarios in `LibVlcPausedSeekLiveTests` still pass; gated's retry loop (see Downstream) recovers a dropped seek instead of accepting it.

## Fix 3 — one non-finite SortFormer probability aborts the whole diarization stage

**Where:** `src/Trackdub.Inference.Onnx/Diarization/DiarizationTurnDecoder.cs`
- `DecodeTurns`: throw on any non-finite probability (lines 143–146).
- `DecodeFrameActivity`: same throw, plus range check `< 0 or > 1` (lines 76–79). Both entry points share `DiarizationDecodeOptions`.
- Callers: `SortFormerDiarizationEngine.cs:748-749` (`SortFormerDecodeOptions`, line 736) and `NemotronDiarizationEngine.cs:235`.
- Default pipeline path `SpeakerAssignmentService.cs:426` → `DiarizationStageHandler.DiarizeAsync` (`DiarizationStageHandler.cs:148ff`) has no fallback around the engine call.

**Problem:** a single NaN/∞ cell from a provider now throws `InvalidOperationException` ("Expected finite … probabilities") and fails the diarization stage. Before SortFormer moved onto this shared decoder, its loop compared probabilities directly — NaN comparisons evaluated false, so that frame was treated as silent and decoding continued. Bot probe: a 10×4 tensor with one NaN cell threw.

**Decision needed first (product/behaviour, not just code):**
1. *Restore the old tolerance* — treat non-finite as below threshold (silent) for SortFormer. Cheapest, matches pre-refactor behaviour.
2. *Keep strict validation* — then the default path needs a fallback or a clear, stage-level error instead of an incidental throw deep in decoding.

**Suggested direction:** option 1, scoped per-model via `DiarizationDecodeOptions` (e.g. a `TreatNonFiniteAsSilence` flag set for SortFormer), applied consistently in both `DecodeTurns` and `DecodeFrameActivity`. Decide explicitly whether finite-but-out-of-range values keep throwing in `DecodeFrameActivity`. Note `DecodeTurns` currently only checks finiteness, so option 1 there is: skip the slot (`continue`) on non-finite, which is silent for that slot/frame.

**Acceptance:**
- Unit test: tensor with a NaN cell decodes (that frame/slot silent) under SortFormer options; strictness for other models unchanged if the flag is per-model.
- Existing suites still pass: `tests/Trackdub.Inference.Tests/SortFormerDiarizationEngineTests.cs`, `tests/Trackdub.Inference.Onnx.Tests/NemotronDiarization/`.

---

## Downstream — what gated already did, and what a repin must re-check

Gated commit `1e8316a4` on `chore/repin-core-7ed12a36` (PR #290, open, CI running at time of writing):

- Removed the LibVLC short-circuits in `EditSourcePreview.WaitForFrameAfterSeekAsync` and `AvaloniaMainWindowViewModel.WaitForSequenceFrameAfterSeekAsync`. These are safe only because core #1067 settles a paused seek after publishing its picture. **If fix 2 changes snapshot/`PresentationTime` semantics for timed-out seeks, re-run gated's rendered-seek suite after the repin** (`tests/Trackdub.UI.Tests/EditSequenceRenderedSeekTests.cs`, `EditSourcePreviewFrameTests.cs`).
- Widened `IsAtCursor` behind-tolerance to 150 ms near clip end to absorb core's `ClampToLastPicture` (1.5 frames before `videoEnd`, lines 223–229). An alternative core-side fix — reporting the *requested* position instead of the clamped one for settled seeks — would make that widening unnecessary; not required, but note the interaction before doing both.
- `ClampToLastPicture` was tested at 24 fps only (PR #290 body); 60 fps end behaviour is still unverified — worth a live-test case while touching this code.

After any of fixes 1–3 land on core `main`: repin gated using its `repin-core-submodule` skill (`.agents/skills/repin-core-submodule/SKILL.md` in `Trackdub-gated`), then run gated `dotnet build Trackdub.slnx -m:1` and `dotnet test Trackdub.slnx -m:1`, plus the two suites above on the Windows TFM.

## Suggested skills

- No repo-local skill covers LibVLC playback or the diarization decoder. The live LibVLC tests are the verification tool (`TRACKDUB_PLAYBACK_INTEGRATION=1`).
- For the downstream repin only: `repin-core-submodule` in `Trackdub-gated/.agents/skills/repin-core-submodule/SKILL.md`.
