# Pyannote overlap-score decoding correction

The existing manifest-pinned `osd.onnx` (SHA-256
`52e073b4b6ae20b55c7cfd59c73be3388e62115c49c27d3e2257c1c0601f7143`)
was tested on CPU ORT 1.30.0. The 10 s zero input produced `[1,589,7]`
normalized log probabilities: exponentiated row sums 0.9999998–1.0000001.
The official [pyannote segmentation-3.0 model card](https://huggingface.co/pyannote/segmentation-3.0)
describes classes 0 silence, 1–3 single speaker and 4–6 pair combinations.
Thus the previous `class3 >= 0.5` check could never trigger on valid output.
Decode the sum of exponentiated pair classes; preserve the existing 0.5
operating point pending independent calibration. Reject incompatible graph
shapes or unnormalized scores. End the interval at the first negative frame
start and exclude model-padding-only frames, before existing processing-window
merging. Uniform 10 seconds/589 frame mapping remains approximate; do not use
it as a verified exact source PTS or a count beyond the model's pair classes.

## Developer known-placement control

Seven 10-second controls from existing private developer source tracks, not
human-adjudicated speech activity. Silence, single-track and touching tracks
had zero false positive seconds. The previous rule detected zero overlap in
all four placement-positive controls; verified updated decoder probability
logic detected portions of the placed one-, two- and four-second spans.
These results demonstrate the arithmetic error, not a release-quality
threshold or natural overlap accuracy. Record independent speech activity,
per-event misses, timing tolerance and candidate quality before requalifying
SepFormer's gated route. Keep audio and reference artifacts private.

| Source-track support intersection | Previous recall | Corrected recall | Corrected false positive duration |
|---|---:|---:|---:|
| 0.5 s | 0% | 0% | 0 s |
| 1 s | 0% | 56.9% | 0.059 s |
| 2 s | 0% | 45.4% | 0.042 s |
| 4 s | 0% | 31.8% | 0 s |

The support intervals include possible silence and background, so these are not
human-verified speech-overlap recall estimates. The 0.5 second negative result
makes short-interruption sensitivity an explicit calibration priority.
