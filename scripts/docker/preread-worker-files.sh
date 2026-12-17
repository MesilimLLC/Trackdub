#!/usr/bin/env bash
# Reads every model file once, in parallel, before a GPU worker accepts jobs. A volume restored from an EBS snapshot
# or AMI fetches each block from S3 the first time it is read, so without this the first job pays that cost while it
# creates its sessions: about 18 extra minutes on a g6.xlarge whose root volume came from a ~97 GB AMI snapshot.
# Later reads are local, and part of the data also stays in the page cache.
#
# Prefer fixing this where the volume is created, because it is predictable and needs no boot step. Either:
#   - set VolumeInitializationRate (100-300 MiB/s) on the volume or the launch template's block device mapping; or
#   - enable Fast Snapshot Restore for the snapshot in the worker's Availability Zones.
# Run this script when neither is set. The volume's throughput caps it: the two POC model sets are over 20 GB, so at
# the gp3 default of 125 MiB/s it takes at least 2.5 minutes. Raise Throughput on the volume as well.
#
# Run as root on the host before the worker can take a job; on AWS Batch, before the ECS agent starts:
#   TRACKDUB_IMAGE=ghcr.io/mesilimllc/trackdub:sha-<commit>-server ./scripts/docker/preread-worker-files.sh
#
# Arguments: directories or files to read. Default: $TRACKDUB_DATA_ROOT/models.
# Optional:
#   TRACKDUB_DATA_ROOT           host data mount (default /mnt/trackdub-data, as in docker-compose.aws.yml).
#   TRACKDUB_IMAGE               also read this image's overlay2 layers, which hold the CUDA and ONNX Runtime
#                                libraries. Needed when the image is baked into the AMI.
#   TRACKDUB_PREREAD_JOBS        parallel reads (default 16). Restored volumes fill faster with more reads in flight.
#   TRACKDUB_PREREAD_CHUNK_MIB   size of one read (default 256), so one large model is read by several jobs at once.
set -euo pipefail

DATA_ROOT="${TRACKDUB_DATA_ROOT:-/mnt/trackdub-data}"
JOBS="${TRACKDUB_PREREAD_JOBS:-16}"
CHUNK_MIB="${TRACKDUB_PREREAD_CHUNK_MIB:-256}"

fail() { printf 'FAILED: %s\n' "$*" >&2; exit 1; }

[[ "$JOBS" =~ ^[1-9][0-9]*$ ]] || fail "TRACKDUB_PREREAD_JOBS must be a positive integer, not '$JOBS'."
[[ "$CHUNK_MIB" =~ ^[1-9][0-9]*$ ]] || fail "TRACKDUB_PREREAD_CHUNK_MIB must be a positive integer, not '$CHUNK_MIB'."

paths=("$@")
[[ ${#paths[@]} -gt 0 ]] || paths=("$DATA_ROOT/models")

if [[ -n "${TRACKDUB_IMAGE:-}" ]]; then
  command -v docker >/dev/null 2>&1 || fail "TRACKDUB_IMAGE is set but docker is not installed."
  layers="$(docker image inspect --format '{{.GraphDriver.Name}}|{{.GraphDriver.Data.LowerDir}}:{{.GraphDriver.Data.UpperDir}}' \
    "$TRACKDUB_IMAGE")" || fail "Could not inspect image $TRACKDUB_IMAGE. Check Docker daemon readiness and access, and verify the image is present."
  driver="${layers%%|*}"
  if [[ "$driver" == overlay2 ]]; then
    IFS=: read -r -a layer_dirs <<<"${layers#*|}"
    for dir in "${layer_dirs[@]}"; do
      [[ -n "$dir" && "$dir" != '<no value>' ]] && paths+=("$dir")
    done
  else
    echo "Image layers not read: Docker uses the '${driver:-unknown}' store, not overlay2. Pass the directory that holds the image's layers as an argument."
  fi
fi

for path in "${paths[@]}"; do
  [[ -e "$path" ]] || fail "$path does not exist. Seed the models first, or pass the directory that holds them."
done

chunk_bytes=$((CHUNK_MIB * 1024 * 1024))
total_bytes="$(find -H "${paths[@]}" -type f -printf '%s\n' | awk '{ s += $1 } END { printf "%.0f", s }')"
[[ "$total_bytes" -gt 0 ]] || fail "No file content found under: ${paths[*]}"
printf 'Reading %d MiB from %d path(s) with %d parallel reads.\n' "$((total_bytes / 1024 / 1024))" "${#paths[@]}" "$JOBS"

start=$(date +%s)
# One read per chunk, so the parallelism is spread over large files as well as many small ones.
# shellcheck disable=SC2016  # the dd command expands its arguments inside sh, not here.
find -H "${paths[@]}" -type f -size +0 -printf '%s\0%p\0' \
  | while IFS= read -r -d '' size && IFS= read -r -d '' path; do
      chunks=$(( (size + chunk_bytes - 1) / chunk_bytes ))
      for ((i = 0; i < chunks; i++)); do
        printf '%s\0%s\0' "$path" "$((i * CHUNK_MIB))"
      done
    done \
  | xargs -0 -n 2 -P "$JOBS" sh -c 'dd if="$2" of=/dev/null bs=1M skip="$3" count="$1" status=none' preread "$CHUNK_MIB" \
  || fail "One or more files could not be read; see the errors above. Run as root so image layers are readable."
# xargs appends each path and offset after the fixed chunk size: $1 is the chunk size, $2 the path, $3 the offset in MiB.
elapsed=$(( $(date +%s) - start ))
printf 'Read %d MiB in %ds (%d MiB/s).\n' "$((total_bytes / 1024 / 1024))" "$elapsed" \
  "$(( total_bytes / 1024 / 1024 / (elapsed > 0 ? elapsed : 1) ))"
