# Source-clock full-face active-speaker conditioning

The full-face crop provider is deliberately separate from the existing mouth crop provider. It uses one validated source-grid plan and the selected shot-scoped track's original PTS observation, not a new primary-face search or a face-recognition identity. Multiple selected tracks in one shot share a single strict decoded-frame stream. The batch is bounded to 16 tracks, 2,500 cells per track and 5,000 total cells; extra, missing or shifted decoded frames fail rather than silently adapting. Both face and mouth providers share the mapped-frame reader.

The candidate TalkNet crop recipe uses expanded geometric face framing (width and height 2.8 times the maximum half-box dimension), central 112 of 224 coordinates, directly sampled to 112×112 grayscale. Neutral out-of-bounds pixels are 110; very small or mostly out-of-view crops and any competing observed face in the central crop are rejected. The interpolation recipe is not claimed byte-identical to upstream OpenCV/Pillow and needs calibration. Missing observation and missing source frame remain separate statuses; never duplicate a face or infer speaking from crop readiness.

The provider emits source identity, track ID and producer, crop recipe, complete original-PTS mapping, and an explicit status for each target cell. It is not a speaking decision, calibrated evidence, track identity or lip-repair authorization. The candidate scorer consumes only contiguous Ready cells; the calling developer harness chooses raw score chunks of up to four seconds (minimum one second) and leaves incomplete final groups unscored.

## Actual private development run

A 30-second, 30 fps natural crowdfunding footage excerpt was decoded and scored natively on CPU. The source SHA, original audio/video origins and exact decoded-frame PTS were verified; the two automatic shot proposals were mapped inward to the 25 fps source grid with one cut-straddling target cell deliberately excluded. The harness streamed 861 source frames for the first shot and 38 for the second; 717 and 32 target cells across five and four shot-local tracks respectively. The same decoded frame stream served every track within a shot.

- 1,836 Ready face crops over 3,713 track/cell pairs, including explicit absent-track cells.
- 1,784 raw scores measured, 839 scores above zero (diagnostic threshold, not calibrated labels).
- Excluded cells remained explicit: missing observations, too-short runs and trailing unmatched audio groups. No track was confirmed or assigned to a real-world identity. Source track fragments were not merged across cuts.
- Decode and crop took 27.33 s and 3.35 s for the two shots; native model profiling recorded 13,354 CPU node events. No accelerator or quality claim is made.
- Exact candidate model graph SHA-256: `b020ff7104cad71e14a51c7cedfa614ded2de7befe5c73f88c50792a2933783c`. Licensing and natural held-out speaking accuracy remain unqualified.
- Eight new crop tests and twelve existing mapped-mouth tests passed across both target frameworks; locked Release build with warnings as errors passed.

Private media, crops, raw source data and traces remain outside Git. Raw candidate scores do not create `TrackSpeakingEvidence` on their own. Independent listening/visual review and calibration are prerequisites to association, and overlapping audio must still block automatic identity confirmation or lip repair.
