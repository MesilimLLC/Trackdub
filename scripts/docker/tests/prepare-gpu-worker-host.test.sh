#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)"
TEST_ROOT="$(mktemp -d)"
cleanup() { rm -rf -- "$TEST_ROOT"; }
trap cleanup EXIT

# Real docker CLI, if present, for offline `compose config` checks. The stub below shadows it on PATH.
REAL_DOCKER="$(command -v docker || true)"

# Run host preparation with stubbed host tools. No Docker daemon or GPU is used.
mkdir -p "$TEST_ROOT/bin" "$TEST_ROOT/data"
cat > "$TEST_ROOT/bin/docker" <<'MOCK'
#!/usr/bin/env bash
printf '%s\n' "$*" >> "$TEST_LOG"
case "$*" in
  'info --format {{json .Runtimes}}') printf '%s\n' "${FAKE_RUNTIMES:-{\"nvidia\":{},\"runc\":{}}}" ;;
  *' providers list') printf '{"providers":[{"kind":"Cpu","available":true},{"kind":"Cuda","available":%s}]}\n' "${FAKE_CUDA:-true}" ;;
  *' doctor') [[ "${FAKE_DOCTOR_STATUS:-warn}" == none ]] || printf '{"status":"%s","checks":[]}\n' "${FAKE_DOCTOR_STATUS:-warn}"
              exit "${FAKE_DOCTOR_EXIT:-0}" ;;
esac
exit 0
MOCK
cat > "$TEST_ROOT/bin/nvidia-smi" <<'MOCK'
#!/usr/bin/env bash
case "$*" in
  '-L') echo "GPU 0: NVIDIA L4 (UUID: GPU-test)" ;;
  '--query-gpu=driver_version --format=csv,noheader') printf '%s\n' "${FAKE_DRIVER-580.65.06}" ;;
  *) exit 1 ;;
esac
MOCK
cat > "$TEST_ROOT/bin/nvidia-ctk" <<'MOCK'
#!/usr/bin/env bash
[[ "$*" == --version && "${FAKE_TOOLKIT_EXIT:-0}" == 0 ]] || exit 1
printf 'NVIDIA Container Toolkit CLI version %s\ncommit: test\n' "${FAKE_TOOLKIT-1.19.0}"
MOCK
printf '#!/usr/bin/env bash\necho "${FAKE_DATA_UID:-10001}"\n' > "$TEST_ROOT/bin/stat"
chmod +x "$TEST_ROOT/bin/"*
export PATH="$TEST_ROOT/bin:$PATH"
export TEST_LOG="$TEST_ROOT/calls"
export TRACKDUB_DATA_ROOT="$TEST_ROOT/data"
export TRACKDUB_IMAGE=ghcr.io/mesilimllc/trackdub:sha-0123456789abcdef-server
unset TRACKDUB_WARM_ENGINES TRACKDUB_MODEL_SET TRACKDUB_WARM_MODEL_SET TRACKDUB_ALLOW_MUTABLE_IMAGE

run() {
  : > "$TEST_LOG"
  local status=0
  bash "$REPO_ROOT/scripts/docker/prepare-gpu-worker-host.sh" > "$TEST_ROOT/output" 2>&1 || status=$?
  return "$status"
}

expect_failure() {
  local name="$1" message="$2"
  if run; then
    echo "Expected failure: $name" >&2; cat "$TEST_ROOT/output" >&2; exit 1
  fi
  grep -qF -- "$message" "$TEST_ROOT/output" || { echo "Missing message for $name: $message" >&2; cat "$TEST_ROOT/output" >&2; exit 1; }
}

expect_preflight_failure() {
  expect_failure "$@"
  if grep -qE ' (pull trackdub|models download )' "$TEST_LOG"; then
    echo "Preflight started a pull or download: $1" >&2
    exit 1
  fi
}

unique_models() {
  cat "$REPO_ROOT/docker/poc-server-models.txt" "$REPO_ROOT/docker/poc-server-zh-models.txt" \
    | sed 's/#.*//' | cut -d'|' -f1 | xargs -n1 | sort -u
}

# Default run: pull, seed both language sets, no TensorRT warm, health checks, verify every POC model once.
run || { cat "$TEST_ROOT/output" >&2; exit 1; }
grep -q 'docker-compose.aws.yml pull trackdub$' "$TEST_LOG"
grep -q 'models download google/madlad400-3b-mt --variant quantized$' "$TEST_LOG"
grep -q 'models download google/madlad400-3b-mt --variant int4-kv$' "$TEST_LOG"
grep -q 'models download tonythethompson/Qwen3-TTS-12Hz-1.7B-CustomVoice-ONNX$' "$TEST_LOG"
! grep -q 'cache warm' "$TEST_LOG"
grep -q ' doctor$' "$TEST_LOG"
test "$(grep -c 'models verify --model-id' "$TEST_LOG")" -eq "$(unique_models | wc -l)"
while IFS= read -r model; do
  grep -qF -- "models verify --model-id $model" "$TEST_LOG"
done < <(unique_models)
grep -q '^READY: ghcr.io/mesilimllc/trackdub:sha-0123456789abcdef-server$' "$TEST_ROOT/output"
grep -q 'Engines: not warmed' "$TEST_ROOT/output"
test -d "$REPO_ROOT/docker/input"

# Opt-in warm builds classic TensorRT engines from the reviewed server allow-list only.
TRACKDUB_WARM_ENGINES=1 run || { cat "$TEST_ROOT/output" >&2; exit 1; }
grep -q 'cache warm --provider tensorrt --model /data/models/' "$TEST_LOG"
! grep -q 'providers trt-rtx install' "$TEST_LOG"
grep -q 'Engines: warmed for this GPU and driver only' "$TEST_ROOT/output"

# Guard rails stop before anything is pulled or downloaded.
FAKE_DRIVER=579.99.99 expect_preflight_failure 'old driver' '579.99.99 is below'
FAKE_DRIVER='' expect_preflight_failure 'unknown driver version' 'Could not read the NVIDIA driver version'
FAKE_TOOLKIT=1.18.99 expect_preflight_failure 'old container toolkit' '1.18.99 is below'
FAKE_TOOLKIT_EXIT=1 expect_preflight_failure 'unavailable container toolkit' 'Could not query NVIDIA Container Toolkit'
FAKE_TOOLKIT=unknown expect_preflight_failure 'unknown container toolkit version' 'Could not read the NVIDIA Container Toolkit version'
TRACKDUB_IMAGE=ghcr.io/mesilimllc/trackdub:main-server expect_failure 'moving tag' 'is a moving tag'
! grep -q ' pull ' "$TEST_LOG"
TRACKDUB_IMAGE='' expect_failure 'missing image' 'Set TRACKDUB_IMAGE'
# A release tag names one build, so it is accepted without the mutable-image opt-in.
TRACKDUB_IMAGE=ghcr.io/mesilimllc/trackdub:container-v0.1.0-server run || { cat "$TEST_ROOT/output" >&2; exit 1; }
grep -q '^READY: ghcr.io/mesilimllc/trackdub:container-v0.1.0-server$' "$TEST_ROOT/output"
FAKE_DATA_UID=0 expect_failure 'data root ownership' 'not 10001'
! grep -q ' pull ' "$TEST_LOG"
FAKE_RUNTIMES='{"runc":{}}' expect_failure 'nvidia runtime' 'no nvidia runtime'
! grep -q ' pull ' "$TEST_LOG"
TRACKDUB_DATA_ROOT="$TEST_ROOT/missing" expect_failure 'missing data root' 'does not exist'
! grep -q ' pull ' "$TEST_LOG"

# Health check failures stop before model verification.
FAKE_CUDA=false expect_failure 'cuda unavailable' 'CUDA is not reported as available'
FAKE_DOCTOR_STATUS=fail FAKE_DOCTOR_EXIT=2 expect_failure 'doctor fail' 'trackdub doctor reported a failing check (exit 2)'
! grep -q 'models verify' "$TEST_LOG"
# A compose failure (no JSON from doctor) must not be reported as a failing doctor check.
FAKE_DOCTOR_STATUS=none FAKE_DOCTOR_EXIT=125 expect_failure 'compose failure' 'trackdub doctor did not run to completion (exit 125)'
! grep -q 'reported a failing check' "$TEST_ROOT/output"
! grep -q 'models verify' "$TEST_LOG"

TRACKDUB_IMAGE=ghcr.io/mesilimllc/trackdub:main-server TRACKDUB_ALLOW_MUTABLE_IMAGE=1 run \
  || { cat "$TEST_ROOT/output" >&2; exit 1; }

# The EBS mount must reach the container's /data, both by default and when TRACKDUB_DATA_ROOT is set.
if [[ -n "$REAL_DOCKER" ]] && "$REAL_DOCKER" compose version >/dev/null 2>&1; then
  compose_source() {
    (cd "$REPO_ROOT" && env TRACKDUB_IMAGE="$TRACKDUB_IMAGE" "$@" "$REAL_DOCKER" compose \
      -f docker-compose.yml -f docker-compose.aws.yml config --format json) \
      | python3 -c 'import json, sys
volumes = json.load(sys.stdin)["services"]["trackdub"]["volumes"]
print(next(v["source"] for v in volumes if v["target"] == "/data"))'
  }
  test "$(compose_source env -u TRACKDUB_DATA_ROOT)" = /mnt/trackdub-data
  test "$(compose_source env TRACKDUB_DATA_ROOT="$TEST_ROOT/data")" = "$TEST_ROOT/data"
  echo "compose /data bind source follows TRACKDUB_DATA_ROOT"
else
  echo "docker compose not installed; skipping the /data bind source check" >&2
fi

echo "prepare-gpu-worker-host tests passed"
