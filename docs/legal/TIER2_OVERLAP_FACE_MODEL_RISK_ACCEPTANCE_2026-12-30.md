# Tier 2 model risk acceptance (2026-12-30)

**Owner decision:** The Mesilim LLC product owner, accepted Tier 2 licensing and training-provenance risks on December 30, 2026, in response to an explicit request covering AV MossFormer2, SepFormer Libri3Mix, OpenCV YuNet and Metrika FaceDetector-medium. This permits explicit product selection with disclosure under MODEL_LICENSE_POLICY.md, not a claim of verified legal provenance or production quality. `commercial_use_verified` remains false; exact artifacts and attribution are pinned separately.

Accepted policy risks (where applicable): license indemnity to licensor, termination and deletion on license end, licensor's ability to change terms, and unverified training-data provenance. The checkpoint grants cited in the manifest are permissive; unresolved training source terms are specifically documented below. Do not claim the owner has independently established permissions to third-party training media.

| Model | Pinned source | Unresolved provenance / distribution condition |
| --- | --- | --- |
| AV MossFormer2 | Alibaba Apache-2.0 model card and ClearerVoice-Studio Apache-2.0 license | Reported NC training datasets TCD-TIMIT, LRS2, WHAM; no restricted S3FD detector or weights distributed. Use commercially permissible face tracking/crops. |
| Libri3Mix | SpeechBrain Apache-2.0 model card; LibriSpeech CC BY | Whether checkpoint uses clean or noisy Libri3Mix/WHAM recipe unconfirmed. Keep disclosure; no optimizer checkpoints. |
| YuNet | OpenCV Zoo MIT model-directory license | Reported WIDER FACE CC BY-NC-ND training lineage. |
| Metrika medium | Metrika Apache-2.0 LICENSE/NOTICE | Publisher says 160K Open Images examples with own annotations; independent training lineage/grantor and benchmark verification pending. |

Derived ONNX graphs for MossFormer2 and Libri3Mix are generated locally with pinned export receipts; their original repositories do not host these particular ONNX files. These derived files are not published by the upstream model-card repositories. The exact private content-addressed copy requires authorized read access and is not referenced by a public infrastructure locator or credential in the catalog. Import the pinned package locally or configure an authorized digest-addressed mirror; public app download authorization remains a separate release task. The manifest source URL identifies the upstream code repository, and the revision and model-card file URL identify the upstream checkpoint. Model cards, standard applicable license text, pinned notices and attribution accompany the exact graph. No user clips, speaker enrollment data, training audio or restricted face detector is distributed here.

Explicit selection only: model adapters, source alignment, provider support, native runtime parity, quality and installation readiness must all be checked before use. Do not automatically select these candidates or treat any successful rescue as lip synthesis permission. Falcon remains direct/upstream user acquisition only pending consent, no mirror; Trelis remains research-only.
