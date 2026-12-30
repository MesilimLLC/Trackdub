# Apple native model clearance (2026-12-27)

Owner decision: Michael Anderson approved commercial use of SpeechAnalyzer and the
confirmed FluidAudio diarization components on 2026-12-27. These entries are
explicit-selection-only. This is a record of the product governance decision,
not an assertion that Trackdub owns or may distribute Apple system models.

## SpeechAnalyzer

- Apple documents SpeechAnalyzer for apps and AssetInventory as the OS-managed
  installation mechanism: https://developer.apple.com/documentation/speech/speechanalyzer
  and https://developer.apple.com/documentation/speech/assetinventory.
- Terms reviewed: https://developer.apple.com/support/terms/apple-developer-program-license-agreement/
  (documented APIs, section 3.3.1(A)). Use Apple's supported API on the user's host,
  not a copy of Apple model weights. Redistribution is disabled.
- `commercial_use_verified` represents the documented API use and OS-managed
  artifact trust boundary, not a fabricated SHA-256 or a claim of direct rights to
  redistribute the asset. Worker availability, locale and asset readiness still gate execution.

## FluidAudio legacy diarization

Asset revision: `df2625ac79a7ac6b65ad868fee6d80f320da4232`.
License notice revision: `df2625ac79a7ac6b65ad868fee6d80f320da4232` (pinned beside bundled assets).
[Upstream scoped notice](https://huggingface.co/FluidInference/speaker-diarization-coreml/blob/df2625ac79a7ac6b65ad868fee6d80f320da4232/NOTICE.md)
identifies the two legacy models and their source checkpoints. On 2026-12-27 all
10 files in the two exact directories were compared by Git blob and LFS object
IDs between revisions; all matched. Each pinned file was downloaded separately,
its byte size checked, and SHA-256 independently computed. The manifest and
worker carry these exact per-file digests. Only the two listed models are cleared.

- **Segmentation:** pyannote/segmentation-3.0, source checkpoint `e66f3d3b`,
  MIT, copyright (c) 2023 CNRS. Fluid Inference converted it to Core ML with fixed
  input shapes. Preserve the MIT copyright and permission notice in the linked notice.
- **Embedding:** WeSpeaker VoxCeleb ResNet34-LM through
  pyannote/wespeaker-voxceleb-resnet34-LM checkpoint `837717dd`,
  [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/). Credit WeSpeaker,
  pyannote and Fluid Inference; the weights are modified Core ML conversions,
  including FBank fusion and 8-bit palettization. Retain attribution and license
  notice when distributing.
- FluidAudio SDK code is separately Apache-2.0. CampPlus and Core ML Sortformer
  are excluded; no rights are claimed for those models or the Community-1 set.
- Model bytes are acquired directly from the pinned upstream revision, not
  rehosted by Trackdub. Reports and UI must distinguish the license clearance
  from runtime qualification. The exact file hashes are verified before use.
