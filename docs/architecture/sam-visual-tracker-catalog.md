# Shared SAM visual tracker catalog

The core manifest is the authority for model identity, supported operation,
revision, artifact hashes, commercial license metadata and acquisition boundary.

| Selection | Pinned Meta model | Weight bytes | Intended worker |
|---|---|---:|---|
| `sam3` (preferred when visual tracking is invoked) | `facebook/sam3@3c879f39826c281e95690f02c7821c4de09afae7` | 3,439,938,512 | Point-prompt video tracker, CUDA Transformers |
| `sam2.1` (explicit lighter alternative) | `facebook/sam2.1-hiera-large@665f8e2ad61cf5f53d65644ff27c8ee525124610` | 897,897,416 | Point-prompt video tracker, CUDA Transformers |

Both checkpoint SHA-256 digests were independently computed from authorized
existing local files, and match the official Hugging Face revision's LFS
metadata. The nine SAM3 / five SAM2.1 bundle hashes include the actual
configuration and processor files. All 14 local file bytes were checked
against the immutable Hub revision's Git blob SHA-1 (small files) or LFS
SHA-256 (weights), then SHA-256 was recorded in the core catalog. No pickle checkpoint, anonymous model
mirror or unpinned revision is used.

`VisualTrackerCatalog.Resolve(registry, selection)` accepts only manifest
entries for the visual-tracking task with video-mask capability and eligible
worker-managed, pinned artifacts. A null selection in an explicitly invoked
tracking workflow selects SAM3. An invalid explicit selection stops rather
than silently falling back. This is not a global automatic model-selection
route: the generic downloader and runtime ranking exclude worker assets.

The gated app's tracker should resolve the selected entry through this core
method after the core pin is merged; serialize its model ID, revision and
read-only filename/hash map to the existing worker; verify every expected
file before local inference. Keep the existing SAM3 upstream user acceptance
and HF authentication requirement. A successful catalog resolution does not
certify runtime, installation, source alignment, active-speaker identity or
authorize lip repair. The worker is responsible for these checks. No
production readiness is inferred from the four-frame developer smoke.

SAM3 weights are licensed under the [Meta SAM License, Nov 19 2025](https://huggingface.co/facebook/sam3/blob/3c879f39826c281e95690f02c7821c4de09afae7/LICENSE).
Use is permitted within its conditions; this integration requires individual
authorized upstream access and does not distribute or mirror the weights.
SAM2.1 checkpoints are explicitly Apache-2.0 per [upstream](https://github.com/facebookresearch/sam2/blob/0c5f8c54321b08c451d7680e12892f8017f819ca/LICENSE)
and the [pinned Meta model](https://huggingface.co/facebook/sam2.1-hiera-large/tree/665f8e2ad61cf5f53d65644ff27c8ee525124610).
SA-V is documented under CC BY 4.0. These are reviews of the actual licensed
checkpoint and hashes, not independent audits of all internal training data.
Neither worker-managed entry permits Trackdub redistribution or automatic
downloads. Preserve upstream attribution and license notices.
