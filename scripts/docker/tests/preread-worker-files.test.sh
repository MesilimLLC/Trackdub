#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)"
TEST_ROOT="$(mktemp -d)"
cleanup() { rm -rf -- "$TEST_ROOT"; }
trap cleanup EXIT

# Real dd does the reads; each wrapper call writes to its own file. docker is a stub, so no daemon is used.
REAL_DD="$(command -v dd)"
export REAL_DD
mkdir -p "$TEST_ROOT/bin" "$TEST_ROOT/dd-calls"
cat > "$TEST_ROOT/bin/dd" <<'MOCK'
#!/usr/bin/env bash
log_file="$(mktemp "$TEST_LOG_DIR/call.XXXXXXXX")"
printf '%s\n' "$*" > "$log_file"
[[ -z "${FAKE_DD_FAIL:-}" ]] || exit 1
[[ -z "${FAKE_DD_LOG_ONLY:-}" ]] || exit 0
exec "$REAL_DD" "$@"
MOCK
cat > "$TEST_ROOT/bin/docker" <<'MOCK'
#!/usr/bin/env bash
[[ "$1 $2" == 'image inspect' ]] || exit 1
[[ -n "${FAKE_IMAGE_LAYERS:-}" ]] || exit 1
printf '%s\n' "$FAKE_IMAGE_LAYERS"
MOCK
chmod +x "$TEST_ROOT/bin/"*
export PATH="$TEST_ROOT/bin:$PATH"
export TEST_LOG="$TEST_ROOT/calls"
export TEST_LOG_DIR="$TEST_ROOT/dd-calls"
export TRACKDUB_DATA_ROOT="$TEST_ROOT/data"
export TRACKDUB_PREREAD_CHUNK_MIB=1
unset TRACKDUB_IMAGE TRACKDUB_PREREAD_JOBS FAKE_DD_FAIL FAKE_DD_LOG_ONLY FAKE_IMAGE_LAYERS

# A 3.5 MiB model spans four 1 MiB chunks, a small file one chunk, and an empty file none.
mkdir -p "$TRACKDUB_DATA_ROOT/models/org--model" "$TEST_ROOT/empty" "$TEST_ROOT/layer1" "$TEST_ROOT/layer2"
head -c $((3 * 1024 * 1024 + 512 * 1024)) /dev/zero > "$TRACKDUB_DATA_ROOT/models/org--model/model.onnx"
printf 'small' > "$TRACKDUB_DATA_ROOT/models/org--model/config.json"
: > "$TRACKDUB_DATA_ROOT/models/org--model/empty.bin"
head -c 2048 /dev/zero > "$TEST_ROOT/layer1/libcudnn.so"
printf 'x' > "$TEST_ROOT/layer2/libonnxruntime.so"

run() {
  : > "$TEST_LOG"
  rm -f "${TEST_LOG_DIR:?}"/*
  local status=0
  bash "$REPO_ROOT/scripts/docker/preread-worker-files.sh" "$@" > "$TEST_ROOT/output" 2>&1 || status=$?
  local -a call_logs=("$TEST_LOG_DIR"/*)
  if [[ -e "${call_logs[0]}" ]]; then
    cat "${call_logs[@]}" > "$TEST_LOG"
  fi
  return "$status"
}

expect_failure() {
  local name="$1" message="$2"
  shift 2
  if run "$@"; then
    echo "Expected failure: $name" >&2; cat "$TEST_ROOT/output" >&2; exit 1
  fi
  grep -qF -- "$message" "$TEST_ROOT/output" || { echo "Missing message for $name: $message" >&2; cat "$TEST_ROOT/output" >&2; exit 1; }
}

reads_of() { grep -cF -- "if=$1 " "$TEST_LOG" || true; }

# Default: every chunk of every non-empty model file under $TRACKDUB_DATA_ROOT/models is read once.
model="$TRACKDUB_DATA_ROOT/models/org--model/model.onnx"
run || { cat "$TEST_ROOT/output" >&2; exit 1; }
test "$(reads_of "$model")" -eq 4
for offset in 0 1 2 3; do
  grep -qF -- "if=$model of=/dev/null bs=1M skip=$offset count=1 status=none" "$TEST_LOG"
done
test "$(reads_of "$TRACKDUB_DATA_ROOT/models/org--model/config.json")" -eq 1
test "$(reads_of "$TRACKDUB_DATA_ROOT/models/org--model/empty.bin")" -eq 0
test "$(wc -l < "$TEST_LOG")" -eq 5
grep -q '^Reading 3 MiB from 1 path(s) with 16 parallel reads\.$' "$TEST_ROOT/output"
grep -q '^Read 3 MiB in [0-9]*s' "$TEST_ROOT/output"

# With 2 MiB chunks, the second read starts at 2 MiB and ends at EOF.
TRACKDUB_PREREAD_CHUNK_MIB=2 run || { cat "$TEST_ROOT/output" >&2; exit 1; }
test "$(reads_of "$model")" -eq 2
for offset in 0 2; do
  grep -qxF -- "if=$model of=/dev/null bs=1M skip=$offset count=2 status=none" "$TEST_LOG"
done
test "$(wc -l < "$TEST_LOG")" -eq 3

# Exercise multi-GiB size reporting with a sparse fixture and no bulk I/O.
truncate -s 3G "$TEST_ROOT/large.onnx"
TRACKDUB_PREREAD_CHUNK_MIB=1024 FAKE_DD_LOG_ONLY=1 run "$TEST_ROOT/large.onnx" || { cat "$TEST_ROOT/output" >&2; exit 1; }
test "$(reads_of "$TEST_ROOT/large.onnx")" -eq 3
grep -q '^Read 3072 MiB in [0-9]*s' "$TEST_ROOT/output"

# Explicit paths replace the default.
run "$TEST_ROOT/layer1" || { cat "$TEST_ROOT/output" >&2; exit 1; }
test "$(wc -l < "$TEST_LOG")" -eq 1
grep -qF -- "if=$TEST_ROOT/layer1/libcudnn.so " "$TEST_LOG"

# A file name with a tab is read under its real name, and a symlinked directory argument is followed.
tab_name="tab$(printf '\t')name.bin"
mkdir -p "$TEST_ROOT/tabbed"
head -c 1024 /dev/zero > "$TEST_ROOT/tabbed/$tab_name"
ln -s "$TEST_ROOT/tabbed" "$TEST_ROOT/tabbed-link"
run "$TEST_ROOT/tabbed-link" || { cat "$TEST_ROOT/output" >&2; exit 1; }
test "$(wc -l < "$TEST_LOG")" -eq 1
grep -qF -- "if=$TEST_ROOT/tabbed-link/$tab_name " "$TEST_LOG"

# TRACKDUB_IMAGE adds the image's overlay2 layer directories to the models.
TRACKDUB_IMAGE=ghcr.io/mesilimllc/trackdub:sha-0123456789abcdef-server \
  FAKE_IMAGE_LAYERS="overlay2|$TEST_ROOT/layer1:$TEST_ROOT/layer2" run || { cat "$TEST_ROOT/output" >&2; exit 1; }
test "$(wc -l < "$TEST_LOG")" -eq 7
grep -qF -- "if=$TEST_ROOT/layer1/libcudnn.so " "$TEST_LOG"
grep -qF -- "if=$TEST_ROOT/layer2/libonnxruntime.so " "$TEST_LOG"
grep -q 'from 3 path(s)' "$TEST_ROOT/output"

# Another image store is reported, and the models are still read.
TRACKDUB_IMAGE=ghcr.io/mesilimllc/trackdub:sha-0123456789abcdef-server \
  FAKE_IMAGE_LAYERS='overlayfs|<no value>:<no value>' run || { cat "$TEST_ROOT/output" >&2; exit 1; }
grep -qF "Docker uses the 'overlayfs' store, not overlay2" "$TEST_ROOT/output"
test "$(wc -l < "$TEST_LOG")" -eq 5

# Guard rails.
TRACKDUB_IMAGE=ghcr.io/mesilimllc/trackdub:sha-0123456789abcdef-server expect_failure 'image inspect error' 'Could not inspect image'
expect_failure 'missing path' 'does not exist' "$TEST_ROOT/missing"
expect_failure 'no content' 'No file content found' "$TEST_ROOT/empty"
TRACKDUB_PREREAD_JOBS=0 expect_failure 'bad job count' 'TRACKDUB_PREREAD_JOBS must be a positive integer'
TRACKDUB_PREREAD_CHUNK_MIB=x expect_failure 'bad chunk size' 'TRACKDUB_PREREAD_CHUNK_MIB must be a positive integer'
FAKE_DD_FAIL=1 expect_failure 'read error' 'One or more files could not be read'

echo "preread-worker-files tests passed"
