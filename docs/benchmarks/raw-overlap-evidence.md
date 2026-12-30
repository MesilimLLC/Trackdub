# Raw overlap evidence

`RawOverlapEvidenceDetector` sweeps the existing diarization turns on their
source-time boundaries. It emits an unpadded, half-open interval whenever the
original diarization flagged overlap or two distinct predicted speaker IDs are
concurrent. The contributing turn IDs and flagged subset stay separate, and
identical speaker IDs are deduplicated across overlapping turn rows. No exact
speaker count is inferred from these signals. This is advisory evidence, not a
claim of independent detection accuracy, an extraction plan or repair approval.
The existing padded/merged legacy overlap route remains unchanged.

Tests cover touching turns, duplicate speaker IDs, flag-only evidence, distinct
unflagged intersection, three-way overlap, gaps preserved independently of the
legacy processing window, and invalid/cross-project/duplicate turn input.

Next qualification: compare the flag and intersection intervals against known
placement and independent annotated natural overlap, plus a dedicated detector;
report unpadded boundary and count uncertainty before changing route policy.
