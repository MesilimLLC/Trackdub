# Native multi-source overlap rescue foundation

This is the runtime foundation following the experimental candidate campaign in
PR #956. It preserves the existing two-source SepFormer route. The new graph
adapters are registered in composition but intentionally have **no bundled
manifest entry or planner eligibility** in this patch. End users cannot select
them yet. The exact licenses, registry metadata, distribution, quality and
provider qualification must be resolved before making a model available.

## Contract and lifecycle

- The original two-output request constructor remains valid. An optional ordered
  source collection expands it to two through sixteen explicit slots. Blind and
  identity-conditioned requests are separate; a target carries stable speaker
  identity and optional visual-track identity, enrollment or frame evidence.
  Output identity never comes from an unordered blind separator channel.
- Adapters report each slot as completed or skipped with a reason. A legacy
  two-source blind result may omit these outcomes. Missing or duplicate outcomes,
  missing output files, and unexpected output files for skipped slots fail closed
  before artifact publication.
- Each produced candidate has its numbered WAV, target speaker/visual identity
  when applicable, and carries those identities through candidate ASR. Region
  metadata records skipped slots, so missing output is not an apparent success.
  All skipped is a skipped stage; mixed coverage or permutation warnings is a
  partial completion. The old two-source accessors remain for legacy callers;
  new callers use the collection and do not assume two results exist.
- The existing SepFormer adapter rejects requests for other source counts or
  conditioning, rather than silently ignoring additional targets. The overlap
  detector still preserves the legacy two-source default. Future orchestration
  will set an explicit count or target collection from independently verified
  overlap/visual evidence; this patch does not assert diarization counts are
  accurate.
- The AV input is timestamped 96x96 raw grayscale mouth frames at 25 fps, pinned by
  SHA-256 with region-relative timestamps. Frames are resized to the checkpoint's
  112x112 input with the diagnostic normalization used in the earlier campaign.
  Missing frames, hashes, timestamps and offscreen targets are skipped; padding
  only extends outside the region where audio is zero-padded. This does not yet
  implement the persistent Speaker–Visual Map, its tracker, or upstream
  face-alignment preprocessing parity.

## Fixed graph contracts

| Model | Graph input | Output | Native rate | Fixed window |
| --- | --- | --- | --- | --- |
| Libri3Mix SepFormer | mix [1, 32000] | source_0, source_1, source_2 [32000] | 8 kHz | 4 s |
| AV MossFormer2 TSE | mix [1, 48000], mouth [1, 75, 112, 112] | target [1, 48000] | 16 kHz | 3 s |

Both adapters use Trackdub's pooled ONNX session and explicit runtime plan. They
stitch fixed windows, crossfade adjacent audio, preserve exact native length, and
validate finite output and output count. Blind three-source overlap windows
are associated by correlation of the *actual shared samples*, with an ambiguity
warning when identity assignment is weak. Target-conditioned windows retain the
target identity and never use an arbitrary blind output permutation.

## Export and runtime evidence (local developer evaluation)

The export tool consumes local pinned checkpoint files and source, never downloads
or uploads them. On the RTX 5070 workstation, exported with Torch 2.11.0 and ONNX
1.20.1 on CPU. For AV MossFormer2 the upstream overlap-add code forced its index
onto CUDA. The exporter replaced its fixed 50% frame overlap-add with the
equivalent adjacent-half-frame sum; no learned weights changed. The resulting
ONNX graphs were checked and executed on CPU with ORT 1.30.0.

- Libri3Mix ONNX SHA-256
  `12e6682a913c400cc8d711b4f7e6d6ed0ccfbe3dcc0714be979c9f3f99ca9764`.
  Three exact 32,000-sample outputs, maximum relative RMS discrepancy 0.114%
  versus the PyTorch reference, correlation > 0.9999999 for all three outputs.
- AV MossFormer2 ONNX SHA-256
  `426e6fb5521869b9b2c16119f535ce7bff1280435099db8e5aacea6494d6e873`.
  286,382,171 bytes, exact 48,000-sample target; relative RMS discrepancy 0.195%,
  correlation 0.9999991. CPU reference graph inference was ~22 seconds per 3-second
  window and is not a recommendation for real-time CPU use. The unmodified upstream
  CUDA graph also matched the patched CPU PyTorch reference on the same input
  (relative RMS discrepancy 0.153%, correlation 0.9999990).
- Opt-in C# native adapter smoke tests exercised both real ONNX artifacts on
  controlled speech: Libri3Mix CPU produced three WAV candidates; AV MossFormer2
  CPU produced the visible target and explicitly skipped the offscreen target.
  This is a local direct-adapter run, not catalog-selected CLI or user-facing
  desktop qualification. CUDA EP placement, performance, and natural footage
  still need validation.

Developer invocation:
```text
python scripts/export-overlap-rescue-candidates.py --model libri3 --weights <local-pinned-libri3-dir> --output <new-dir>
python scripts/export-overlap-rescue-candidates.py --model mossformer --weights <local-pinned-model-dir> --source <pinned-ClearerVoice-Studio-checkout> --output <new-dir>
dotnet test tests/Trackdub.Application.Tests --configuration Release --filter-class "*OverlapRescueStageHandlerTests*" --max-parallel-test-modules 1
dotnet test tests/Trackdub.Inference.Tests --configuration Release --filter-namespace Trackdub.Inference.Tests.SepFormer --max-parallel-test-modules 1
```

Set `TRACKDUB_TEST_LIBRI3_ONNX`, `TRACKDUB_TEST_OVERLAP_AUDIO`,
`TRACKDUB_TEST_AV_MOSSFORMER_ONNX`, `TRACKDUB_TEST_AV_OVERLAP_AUDIO`, and
`TRACKDUB_TEST_AV_MOUTH_ROOT` to local prepared weights, PCM16 mixtures, and
zero-padded-name ordered raw crop files to run the opt-in real-model tests.
Never commit the private corpus or weights. Ordinary CI skips the two real-model
tests unless those variables are explicitly configured.

## Remaining work

Pinned license/source/notice evaluation, content/memory and provider qualification
and manifests, actual model-aware planning/source count and stable speaker map,
SAM-Audio TV comparison and VoxLock native target enrollment, real footage and
gated desktop view/CLI integration. Registration alone does not make a model
available. Leave production selection unchanged until those gates are met.
