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

The locally evaluated preferred providers are Florence-2 Base and CoNeTTE. These are optional, model-specific inference backends; their weights and execution dependencies must be pinned and registered separately before automatic use. The adapter accepts existing output, and does not download models or launch them. The ordinary speech path stays usable without either model. Audio-only jobs do not need Florence. Neither a configured adapter nor a model installation is proof of an executed stage.

Runtime providers should run sequentially within admission limits and unload before SAM3/SAM-Audio. The existing StemSeparationPrompt supports text and masked frames; temporal anchors are supported by Meta's upstream processor but are not added to the Trackdub contract here. A subsequent change must bind independently verified speaking spans to the same audio/source clock.

## Validation scope

The portable tests use synthetic response shapes rather than private media. Local diagnostic evidence exercised seven captioners on dev fixtures, with actual Florence box -> SAM3 masks -> cached official SAM-Audio processor combined text/visual input on four consecutive exact source-clock frames. No audio-separation quality claim follows from the processor acceptance. Benchmark generic speech, normalized semantic text, visual only and combined prompting on controlled and human-reviewed dev fixtures before enabling automatic routing. Do not calibrate on holdout.

Upstream contracts: https://github.com/facebookresearch/sam-audio#prompting-methods and https://huggingface.co/docs/transformers/model_doc/sam3_tracker_video .
