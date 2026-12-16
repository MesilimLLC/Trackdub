# Trackdub POC quickstart: batch runner in your AWS account

Runs the published `server` image on one GPU instance and processes a batch of MP4 clips. Each clip gets a job
directory, a result and one summary line. A failed clip does not stop the batch. The instance terminates when the
batch finishes or after `--max-minutes` (default 180), whichever comes first.

Scope and status: [snapsoft-onboarding.md](snapsoft-onboarding.md).

## Prerequisites

- IAM: the `SnapSoft-POC-Engineer` permission set, in `us-east-1`. It covers CloudFormation, EC2 (g6/g6e only), S3,
  SSM, and IAM roles named `trackdub-poc-*`.
- Tooling: AWS CLI v2, Python 3, and a checkout of this repository at the commit the image was built from.
- Image: pinned. Use a digest (`ghcr.io/mesilimllc/trackdub@sha256:…`) or `sha-<commit>-server`. Never `main-server`.
- GitHub: a classic PAT with `read:packages` only, SSO-authorized for MesilimLLC.
- Clips: MP4, at most 1 GiB, 600 s, 1920×1080.

## 1. Store the GHCR token

```bash
read -rs GHCR_TOKEN && echo
aws ssm put-parameter --region us-east-1 --name /trackdub/ghcr-read-token \
  --type SecureString --value "$GHCR_TOKEN" --overwrite
unset GHCR_TOKEN
```

The instance reads this parameter at boot. The token never goes into user data or the repository.

## 2. Deploy the stack

```bash
deploy/aws/deploy-stack.sh --stack snapsoft-poc            # add --bucket-name if the default is taken
```

Creates: a VPC with five public subnets, a security group with no inbound rules, a private bucket (`runs/`
expires after 30 days), and the instance role and profile. No compute. Re-running is safe.

## 3. Launch a batch

```bash
deploy/aws/launch-run.sh \
  --stack snapsoft-poc \
  --image "ghcr.io/mesilimllc/trackdub@sha256:<digest>" \
  --repo-commit <full-commit-sha> \
  --ghcr-user <github-user> \
  --clips-dir ./clips \
  --pipeline-args "--tts-auto-stretch-to-limit" \
  --run-id 2026-11-26-batch1
```

Defaults are en→zh: `--target-language zh --preset poc-server-zh-v1`. For en→es: `--target-language es --preset poc-server-es-qwen-v1` (`poc-server-v1` fails at TTS warm-up on images
without the #689 fix; on images older than this preset, `poc-server-quality-v1` is the same pipeline).
With no `--voice`, the pipeline estimates each speaker's gender from pitch and gives each speaker a distinct Qwen3 preset
of that gender, preferring presets native to the target language (male zh → `uncle_fu`, male es → `ryan`, female zh →
`vivian`). The chosen voice is printed as a progress line per speaker. Pass `--voice SPEAKER_00:qwen3:<preset>` to force one.

Pipeline flags go through `--pipeline-args`; the launcher adds none. Keep `--tts-auto-stretch-to-limit`, which every
run that passed on 2026-11-21 used: it compresses a take that overruns its segment by more than
`--tts-auto-stretch-max-overrun` (default 0.20) by that limit, instead of leaving it unstretched.

Options: `--instance-type` (`g6.xlarge`, `g6.2xlarge`, `g6e.xlarge`, `g6e.2xlarge`; default `g6e.xlarge`),
`--max-minutes`, `--vram-budget-mb` (session pool VRAM admission budget; optional, the pool detects it from the GPU
by default, see Known failures), `--ami`, `--dry-run` (renders and prints the plan, uploads and launches nothing).

The launcher uploads clips to `s3://<bucket>/runs/<run-id>/input/`, then tries each subnet until one has capacity.
Clip filenames must be unique.

## 4. Watch and collect

```bash
BUCKET=$(aws cloudformation describe-stacks --stack-name snapsoft-poc --region us-east-1 \
  --query "Stacks[0].Outputs[?OutputKey=='BucketName'].OutputValue" --output text)

aws s3 cp "s3://$BUCKET/runs/2026-11-26-batch1/summary.txt" -          # one line per clip, updated after each clip
aws s3 sync "s3://$BUCKET/runs/2026-11-26-batch1/" "./results/2026-11-26-batch1/"
```

Per clip: `jobs/<clip>/result.json`, `jobs/<clip>/progress.jsonl`, `jobs/<clip>/project/`. Per run: `run.log`,
`timings.json`, `summary.txt`.

Summary line format: `<clip> <ok|failed> <duration> <verdict>`. A failure names the stage and reason, and a
suggested fix where one is known.

## 5. Known failures

| Verdict contains | Cause | Fix |
| --- | --- | --- |
| Export warnings contain `Dubbed take extends … s past the end` | TTS overran the source. Fitting is #683: images that include it compress the overhanging take by its overhang plus 50 ms when that needs at most 1.25x and skip compression above that. This change makes export warning-only: a take that still overhangs is rendered anyway, the part past the end of the source is cut, and the warning is recorded instead of failing the export. An image with #683 but without this change still fails on any overhang the fitter could not remove; older images fail on any overhang. Other mix-plan warnings still fail | Add `--pipeline-args "--tts-auto-stretch-to-limit"` if the run did not use it, or shorten the translation for that clip |
| `FAILED at input: could not download` | S3 read failed | Check the object exists under `input/`, rerun the launch for that clip |
| `UPLOAD FAILED` | Results could not reach S3 after 3 tries | Results are only on the instance; the data volume is deleted at termination. Open an incident before relaunching |
| `NO RESULT` | The pipeline exited before writing `result.json` | Read `run.log` and the clip's `progress.jsonl` |
| `FAILED at tts` with `exceeds its admission budget`, or `STALLED` and `in stage 'tts'` with GPU at 0% | PR #669 preflights the full Qwen3-TTS graph set before pinning and rejects it immediately if its combined reservation exceeds the budget. If current GPU use blocks admission, the pool logs the wait and fails after a bounded retry (about 5 s when no entries can be freed, or about 60 s while live entries may turn over). A 12-minute AWS watchdog stall on an image with #669 points to another TTS issue. On an L4, images without #678 cannot admit Qwen3-TTS within the detected budget. | On an L4, use an image that includes #678 (merge commit `ae5cb0d`); on any GPU, one that includes #669. Check `run.log` for the admission error, confirm available VRAM, free competing GPU use, or switch to `g6e` (L40S). Raise `--vram-budget-mb` only if the GPU can support it; do not use the old 30000 MB override on an L4. |
| `FAILED at tts` with `BFCArena::AllocateRawInternal … Failed to allocate memory` on node `/decoder.…/Conv` | The Qwen3-TTS vocoder decoded a whole take in one run, so a long take asked the GPU arena for close to 1 GB at once. Seen on a 30-minute clip on `g6.xlarge` after 108 minutes | Use an image built after the chunked Qwen3-TTS vocoder decode merged. On older images, run long clips on `g6e` and give the job more than 2 hours |
| Launcher: `No subnet had capacity` | No g6/g6e capacity in any of the five zones | Retry later, or use another instance type |

The export fit from #683 (merge commit `b8ea789`) has not been verified on an AWS run.

## 6. Teardown

The instance terminates itself. Nothing else runs.

When the POC ends, download what you need, then:

```bash
aws cloudformation delete-stack --stack-name snapsoft-poc --region us-east-1
aws s3 rm "s3://$BUCKET" --recursive
aws s3api delete-bucket --bucket "$BUCKET" --region us-east-1
aws ssm delete-parameter --region us-east-1 --name /trackdub/ghcr-read-token
```

The bucket is retained when the stack is deleted, so results are not lost by accident. Empty and delete it
explicitly.

The CloudWatch worker log group is also retained when the stack is deleted or the log group
is replaced. Record the stack's `LogGroupName` output before teardown or an upgrade so you can
find historical logs. A new stack gets a CloudFormation-generated log group name, so retained
logs do not block redeploying the same stack name. Use the new `LogGroupName` output to find
logs from the new workers.

## Cold start

Measured on the image built from `main` at commit `1ed89aa`, pulled as
`ghcr.io/mesilimllc/trackdub:sha-1ed89aa4a6a2923871c56ad27ba1bc834b75aece-server`. The clip was 40 seconds of English, with
the default Spleeter separator and the stock AMI.
Both runs used `--tts-auto-stretch-to-limit` and passed. They differ in target language and VRAM budget as well as GPU:

| Instance | Run | VRAM budget | Host ready after boot | Clip total | Translation | TTS |
| --- | --- | --- | --- | --- | --- | --- |
| `g6.xlarge` (L4, 23 GB) | en→es, `poc-server-es-qwen-v1` | 30000 MB override | 384 s | 361 s | 34 s | 166 s |
| `g6e.xlarge` (L40S, 46 GB) | en→zh, `poc-server-zh-v1` | detected | 261 s | 361 s | 95 s | 149 s |

Both runs reported 361 s in their summaries, and the time from host ready to batch end was 367 s on the L4 and 366 s on the L40S. We have not checked why the summaries match.

Host preparation covers the data volume mount, the repo checkout, the GHCR login, the image pull, and seeding the
model volume. It runs once per instance. The translation times come from different target languages, so they do not compare the GPUs.

The launcher now pins no VRAM budget, by design (#680): the session pool detects it from the GPU, and an explicit
`--vram-budget-mb` is passed through on any instance type. The `g6.xlarge` run above predates that change and ran with
the 30000 MB override, on an image without #678.

Reusing a data-volume snapshot to skip host preparation is not available yet. `deploy/aws/run-batch.sh` formats
the unmounted data disk on every run (`mkfs.xfs -f`), which would erase a restored model cache. The launcher also
always creates a new data volume. Making this work needs launcher and bootstrap changes.

### First job on a volume restored from a snapshot or AMI

EBS fetches each block of a volume restored from a snapshot from S3 the first time it is read. A worker whose image
and models are baked into an AMI pays that cost inside its first job, while the job creates its sessions. Measured on
SnapSoft's AWS Batch worker on 2026-12-03 (`g6.xlarge`, AMI `snapsoft-poc-batch`). The root volume is gp3 at the
default 125 MiB/s and 3000 IOPS, restored from a snapshot with about 97 GB of data, with no Fast Snapshot Restore and
no initialization rate:

| Job on the same instance | Total | Session creation (20 sessions) | Inference |
| --- | --- | --- | --- |
| First (`01a23b94…`) | 1470 s | 1116 s | 59 s |
| Second (`01a23bf3…`) | 367 s | 198 s | 56 s |

The compute environment `snapsoft-poc-ec2-managed-v2` keeps one instance running (`minvCpus` 4), so only a newly
launched instance pays this, on its first job. Its custom launch template `snapsoft-poc` sets only the AMI, so the root
volume gets the AMI's defaults. Fix it there, with a block device mapping for the root device (`/dev/sda1`). Use one of:

- `VolumeInitializationRate`, from 100 to 300 MiB/s. EBS downloads the snapshot at that rate, so the volume
  is fully initialized after about (snapshot data ÷ rate): about 5 minutes for 97 GB at 300 MiB/s. It is charged
  by snapshot size and rate.
- Fast Snapshot Restore on the AMI's snapshot, in every Availability Zone the worker launches in. The volume is fully
  initialized at creation. It is billed per hour for each Availability Zone it is enabled in, and it limits how many
  volumes per hour each snapshot can create, depending on the snapshot's size. Check that limit if the fleet scales out.

Raise the volume's `Throughput` above the gp3 default of 125 MiB/s as well. Keep the snapshot small: remove unused
images and build caches before creating the AMI, because initialization time scales with the data in the snapshot.

AWS Batch copies settings from the custom launch template into its own; that it keeps `VolumeInitializationRate` is not
verified. After the change, run `aws ec2 describe-volumes` on the next worker's root volume and check that it shows the
rate (or that the snapshot's `describe-fast-snapshot-restores` state is `enabled`).

Without either, run `scripts/docker/preread-worker-files.sh` as root at boot. It reads model files in parallel and
prints the size, time and rate. With `TRACKDUB_IMAGE` set, it also discovers the image's layers when Docker uses
`overlay2`. For other image stores, the script warns and skips automatic layer discovery. Pass both the model
directory and the directory holding the image layers as arguments, since explicit paths replace the default model path.

The two POC model sets are over 20 GB together (the Qwen3-TTS 1.7B repository alone is 13.8 GB). At the gp3 default
of 125 MiB/s the pre-read takes at least 2.5 minutes, and a restored volume can read more slowly. Batch places
jobs once the ECS agent registers, so run the script as `ExecStartPre=` in an `ecs.service` drop-in. ECS then waits
for the read to complete and startup fails if the script fails. When `TRACKDUB_IMAGE` is set, ensure the unit
has `Requires=docker.service` and `After=docker.service`, and make sure Docker accepts connections before the
pre-read. For a separate model volume, use `RequiresMountsFor=` with the model directory. Set `TimeoutStartSec=`
to accommodate the pre-read and agent startup.

To record the image digest on an instance, after the pull, run, with `IMAGE` set to the same image you passed to the launcher:

```bash
docker image inspect --format '{{index .RepoDigests 0}}' "$IMAGE"
```

This command has not been run on an instance yet.

## Cost

`g6e.xlarge` is about $1.86/hour on demand in us-east-1, plus storage. Plan with the cold-start measurements above:
on `g6e.xlarge`, host ready took 261 s, and the 40-second clip batch ran 366 s from host ready to batch end. An earlier
first test reported about 4.5 minutes of host preparation and about 4 minutes per clip; the cold-start numbers
supersede it. Use a new `--run-id` for every batch.
