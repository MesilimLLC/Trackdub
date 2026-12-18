# SnapSoft POC: Trackdub GPU batch runner

Contract: SOW "Infrastructure Setup POC," signed 2026-10-30. Where this page and the SOW differ, the SOW governs
unless both parties sign a change order.

To run a batch, use [snapsoft-quickstart.md](snapsoft-quickstart.md).

## Status (2026-11-28)

- The success criteria are not yet met: no 10-clip run or job success rate is recorded.
- EN→ES and EN→ZH have each run end to end on AWS with one 40.2 s clip. On 2026-11-21 the published image
  `sha-1ed89aa4a6a2923871c56ad27ba1bc834b75aece-server` passed EN→ES on `g6.xlarge` with a 30000 MB VRAM budget
  override, and EN→ZH on `g6e.xlarge` with no override. Every run that passed that day used the pipeline flag
  `--tts-auto-stretch-to-limit`. The launcher does not add it; pass it through `--pipeline-args`.
- The dubs in [test-media/2026-11-21](test-media/2026-11-21/) are from `g6.xlarge` runs that day on patched builds,
  not a published image. The `spleeter` pair uses the preset separator. The `sam2` pair uses SAM-Audio, which is not
  a POC model: it is in neither preset, and its custom licence is accepted as a risk, not verified for commercial use.
- Five later EN→ZH runs on `g6.xlarge` (2026-11-22), each with a pinned voice, failed. One stopped at TTS admission.
  Four failed at export because the dubbed take ran 0.68 s to 2.212 s past the end of the source. The run bucket does
  not record their pipeline flags.
- A further export fix is merged. Export now compresses an overhanging take by its overhang plus 50 ms, up to 1.25x,
  and, on images without the warning-only export change, still fails beyond that (#683). With that change, a take that still overhangs exports with a warning and is cut at the source end. It is tested with a fake stretch service only, and the run bucket has no run log
  from an image with it. The first published server image with the fix is
  `ghcr.io/mesilimllc/trackdub:sha-b8ea789810001232ce78f157edc7c46d19f0bcc5-server`
  (`sha256:c393fec21f84efeadd9aa12aa5a83c30123edbae14819c5a3a884cb981e82fdd`).
- Qwen3-TTS now fits the L4's detected VRAM budget. A `g6.xlarge` run completed TTS with no budget override, peaking
  at 15,178 MiB of process GPU memory against a 19,578 MiB budget (#678–#680). On an L4, use an image that includes
  #678; earlier images cannot admit Qwen3-TTS within the detected budget.
- The batch runner (`deploy/aws/`) is merged, with a per-clip timeout and a stall watchdog (#666–#668).
- The CloudFormation stack is deployed in the POC account, with five subnets (#667).
- A fresh host takes longer than the 2-minute cold-start target: ready 261 s (`g6e.xlarge`) and 384 s (`g6.xlarge`)
  after boot. No start from an already prepared host is measured. See
  [Cold start](snapsoft-quickstart.md#cold-start).

## Scope (SOW)

SnapSoft: IaC for SQS, S3, KMS, the EC2 GPU worker and the orchestrator (AWS Batch or ECS); the worker job loop;
the Cloudflare-to-SQS/S3 interface contract.

Mesilim: the image, model sets and presets, and the Cloudflare-side changes.

Success criteria: the 10-clip set (EN→ES and EN→ZH) runs end to end on at least one GPU instance type; all POC
resources are IaC in Mesilim's account; job success ≥95%; cold start under 2 minutes; output parity with the RTX 5070
reference; a readout with run-rate and decisions.

Out of scope: AWS AI services in the pipeline, multi-region, billing, Cloudflare job-API status wiring, Spot and
autoscaling, production cutover. The repository's DynamoDB/Cognito job stack is not part of the POC.

## Deviations from the SOW

1. **Classic TensorRT + CUDA**, not TensorRT-RTX.
2. **Engine caches are GPU- and driver-specific.** Build on the target instance type only. The presets run VAD on CPU
   and every other stage on CUDA, so jobs do not use warmed engines yet.
3. **Models come from a seeded volume**, not at image build. The SOW has build-time download. Decide at Design.
4. **No preset is qualified.** `poc-server-zh-v1` (EN→ZH) and `poc-server-es-qwen-v1` (EN→ES) have run end to end on
   single clips only, and audio quality is not verified. `poc-server-v1` fails at TTS warm-up on server images
   published before #689, because the warm-up test sends Kokoro to an inference worker those images do not ship. The
   first published image with the fix is
   `ghcr.io/mesilimllc/trackdub:sha-3e8002a436f0c9b3b5315bba5604f2f4e512df50-server`
   (`sha256:199363a6bdb34a44e60df47ffb69b9ae5934bc35fa6ab814b2945ca3f3a54943`). `poc-server-v1` has
   not run on AWS with it; for EN→ES, `poc-server-es-qwen-v1` is the preset that has passed there.
5. **The batch runner stack is not the SOW infrastructure.** `deploy/aws/snapsoft-poc.yaml` encrypts the bucket with
   SSE-S3, not KMS, expires `runs/` after 30 days, not 7, and has no SQS queue or orchestrator. If the SOW bucket is
   versioned, the 7-day lifecycle must also expire noncurrent versions.
6. **Parity.** The SOW lists parity under Deliverables but excludes parity measurement from SnapSoft's scope. Agree
   who runs the comparison at kickoff.

## Models

The sets are `docker/poc-server-models.txt` and `docker/poc-server-zh-models.txt`, and host preparation seeds both. The
two Qwen3 presets, EN→ZH and EN→ES, use the second. The first includes Kokoro, which needs a server image with the
#689 fix (deviation 4). Source of truth for licenses and hashes:
`src/Trackdub.Inference/Runtime/ModelManifest/bundled-models.manifest.json`.

- All POC models are permissively licensed. Seven of eight require attribution, and attribution notices must stay with
  the seeded weights.
- The Sortformer diarization model has no pinned upstream revision. Pin it before the build-time-download decision.
- MADLAD runs on CUDA: `poc-server-zh-v1` and `poc-server-es-qwen-v1` use `int4-kv`, the other presets `quantized`. The `trt-fp16` variant is not in
  either set.

## Decisions for Design

- Orchestrator: AWS Batch or ECS on EC2 GPU, driven by the SQS loop.
- Instance type and AMI: G6 (L4, 24 GB) or G6e (L40S, 48 GB); driver for CUDA 13.
- Model storage: build-time download (SOW) or seeded volume (current).
- Snapshot restore: a volume restored from an AMI or EBS snapshot is slow on first read. On the `g6.xlarge` Batch
  worker, the first job took 1470 s against 367 s for the second. Set `VolumeInitializationRate` and raise gp3
  `Throughput` in the launch template, or enable Fast Snapshot Restore on the AMI's snapshot in the worker's
  Availability Zones. See
  [First job on a restored volume](snapsoft-quickstart.md#first-job-on-a-volume-restored-from-a-snapshot-or-ami).
- Engine persistence: baked into the image or an EBS snapshot. Rebuild on any driver, TensorRT or model change.
- Provider pins: keep CUDA for diarization and ASR, or move them to TensorRT after L4/L40S measurement.
- Capacity for the 2-minute cold start: scale to zero, or keep one host warm. The batch runner formats and seeds a new
  data volume on every launch. Stopping the container does not stop instance billing.
- Image registry visibility and pull credentials.
- S3 layout, versioning, lifecycle, and target US region.
- Who runs the parity comparison.

## Verified and not verified

Verified:
- Batch summary logic, stall watchdog and launcher argument handling (unit and stub tests), CloudFormation lint, shell
  syntax.
- The CloudFormation stack update in the POC account.
- One clip end to end from a published image: EN→ES on `g6.xlarge` and EN→ZH on `g6e.xlarge`.
- Single-clip host-ready and stage timings on `g6.xlarge` and `g6e.xlarge`.
- The Linux GPU memory reader's status line in an L4 `run.log` (#682).
- Local RTX 5070 (WSL2) runs of Sortformer and Parakeet on classic TensorRT.
- `poc-server-v1` end to end on one clip in a local `server` image built with the #689 change (`691d13ab`), with
  Kokoro on CUDA (RTX 5070, WSL2).

Not verified:
- SSM Session Manager access under the instance role's inline policy.
- EN→ZH end to end on `g6.xlarge` from a published image.
- Any end-to-end pass on an L4 without the VRAM budget override.
- `poc-server-v1` on AWS with the #689 fix.
- The export overhang fit (#683) on real audio.
- Warmed engines on G6/G6e, or L4/L40S throughput across more than one clip.
- Spanish and Mandarin audio quality, and parity against the RTX 5070 reference.
