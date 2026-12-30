# Semantic conditioning for source separation

This is the runtime-neutral prompt handoff, not a new downloaded-model engine or production qualification. The SDK exposes a project-scoped SemanticPrompts service. The same application service is available to a CLI or desktop host through its project scope.

## Data flow

1. Optional caption providers produce one audio-caption result (CoNeTTE cands and tags) and one visual object-detection result (Florence labels and decoded-frame XYXY boxes). Preserve the exact output bytes with the actual model revision and verified source/derivative identities. SemanticCaptionAdapters parses bounded JSON, hashes output bytes, and converts it to typed evidence. No arbitrary caption text becomes executable instructions.
2. SemanticPromptPlanner produces a generic dialogue prompt ("speech"), optional short audio-target suggestions, independent other-sound suggestions and normalized visual person-seed proposals. Faces and clothes are not full-person masks. Near-duplicate body boxes are deduplicated; boxes with multiple distinct face centers abstain. No automatically selected speaker or identity.
3. For the selected visual proposal, crop the exact verified frame and optionally caption the crop. Full-frame captions are not reliable per-person attributes in a crowd. SemanticSamPromptService.CreateTrackerBox converts the seed to XYXY only for the same source key, original PTS, frame hash and dimensions. A SAM3 worker can use that box in its documented point/box tracking API. The tracker still has to prove actual presence, continuity and correct raw mask polarity.
4. The target-caption model's short appearance descriptor and the aligned audio caption can propose a concise audio text description, such as "man in a grey blazer speaking". The planner returns safe, bounded canonical descriptions. It does not pass an entire caption or unverified demographic/identity information.
5. A caller that has independently mapped the seed to a stable track and reviewed the speaking identity/activity uses StageReviewedAsync. The existing visual-conditioning stager is responsible for selecting complete, verified, source-clock mask artifacts for that exact speaker and region. The semantic service checks the returned revision, track, and kind; a mismatched track or empty prompt is rejected. It then returns the existing StemSeparationPrompt with Text plus Video, owned by an asynchronous lease. If the audio caption does not cover the entire requested region, text falls back to "speech". Keep the lease alive through model inference.

No proposal, caption, box, or successful separation authorizes lip repair or voice cloning. Preserve the original ambience independently of speaker residuals. The caller must keep the verified seed/track association and raw caption/crop evidence in project-level storage. This change does not persist semantic artifacts itself; a later integration must use the shared speaker/visual map rather than creating an independent tracker or identity system.

## Model provider and release boundary

The explicit native providers are Florence-2 Base ONNX FP32 CPU (community conversion, bounded greedy decoding) and CED audio event tagging. The existing CoNeTTE response adapter remains available for independent caption evidence. Model artifacts must match the registered revision and SHA-256 pins before use; no default route or automatic downloads are enabled. The ordinary speech path stays usable without either model. Audio-only jobs do not need Florence. Neither a configured adapter nor a model installation is proof of an executed stage.

Runtime providers should run sequentially within admission limits and unload before SAM3/SAM-Audio. The existing StemSeparationPrompt supports text, masked frames and verified temporal anchors. CED coarse event scores are not speaker-specific and do not establish negative or target-specific temporal anchors.

## Validation scope

The portable tests use synthetic response shapes rather than private media. Local diagnostic evidence exercised seven captioners on dev fixtures, with actual Florence box -> SAM3 masks -> cached official SAM-Audio processor combined text/visual input on four consecutive exact source-clock frames. No audio-separation quality claim follows from the processor acceptance. Benchmark generic speech, normalized semantic text, visual only and combined prompting on controlled and human-reviewed dev fixtures before enabling automatic routing. Do not calibrate on holdout.

Upstream contracts: https://github.com/facebookresearch/sam-audio#prompting-methods and https://huggingface.co/docs/transformers/model_doc/sam3_tracker_video .

## Explicit native preview

The SDK overload StageCurrentNativeSemanticPromptAsync(revisionId, speakerId, reviewedTrackId, region, framePts, derivativeRange, cancellationToken) decodes the current source itself, validates the project hash/reviewed map and complete masks, and stages only the requested region. Keep its lease alive to retain the project lock and temporary mask files.

CLI:

    trackdub semantic-prompt --project ./clip.trackdub --revision <id> --speaker <id> --track <id> --start-pts 0 --end-pts 98304 --frame-pts 24576 --model-directory <model-cache>

The PTS fields must use the current map's original video stream timebase, NOT seconds or CFR frame positions. The JSON receipt describes actual source and decoded RGBA/audio hashes, sample count, peak-safe gain, mask count, text, model fallback reasons and separationRun=false. The caller gets no temporary frame paths after the lease is disposed. It requires an already confirmed stable speaker/track and complete visible mask artifacts from the shared tracker. Generic speech fallback is only for absent/not usable semantic providers; missing/incomplete mask evidence rejects the operation.

The first exact-source decoder accepts zero-origin video and one unambiguous zero-origin audio stream on its native sample clock. No approximate seeks, frame interpolation, display transform or async audio resampling; native and 16 kHz derivative sample range boundaries must be integral, at most 60 seconds. In addition, SAM-TV mask staging requires a source-aligned 4 fps grid and both region boundaries must lie on that grid (beyond integral native and 16 kHz sample boundaries), so callers must choose a region satisfying all of these constraints. VFR is accepted only when the requested exact frame exists and the next decoded PTS is strictly later; original stream and raw RGBA geometry are verified. Reviewed square pixel geometry and decoded SAR 1/1 or unspecified 0/1 without transform are supported. Nonzero origins, rotated/non-square sources, differing native clock, missing/invalid metadata, duplicate PTS, and audio gaps fail closed. FFmpeg/FFprobe must already be installed. Original bytes are verified before and after decode, and fresh per-process proof markers bind the source PTS and pre-/post-resample frame clock logs.

This is a preview only. The current run-stage workflow consumes whole-file audio. Do not pass a region-specific text/video prompt to it. Actual region-native separation, shared tracker progression, provider memory qualification, and user-verified listening-quality tests remain separate release gates.

FFmpeg documentation: https://ffmpeg.org/ffmpeg-filters.html (select, showinfo, atrim, ashowinfo, aresample), https://ffmpeg.org/ffmpeg.html (copyts, noautorotate, fps_mode).