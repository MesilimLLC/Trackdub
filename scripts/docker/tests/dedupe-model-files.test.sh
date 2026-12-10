#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)"
SCRIPT="$REPO_ROOT/scripts/docker/dedupe-model-files.sh"
TEST_ROOT="$(mktemp -d)"
cleanup() { rm -rf -- "$TEST_ROOT"; }
trap cleanup EXIT

fail() { printf 'FAIL: %s\n' "$*" >&2; exit 1; }
inode() { stat -c %i -- "$1"; }
make_file() { head -c "$2" "/dev/zero" | tr '\0' "$3" > "$1"; }   # make_file <path> <bytes> <fill char>

MODELS="$TEST_ROOT/models"
mkdir -p "$MODELS/qwen" "$MODELS/other dir/nested" "$MODELS/small"
export TRACKDUB_DEDUPE_MIN_BYTES=524288   # 512 KiB so the fixtures stay tiny

make_file "$MODELS/qwen/prefill.data" 1048576 A          # identical pair, like talker_prefill/decode
make_file "$MODELS/qwen/decode.data" 1048576 A
make_file "$MODELS/other dir/nested/copy of weights.bin" 1048576 A   # third copy, name with spaces
make_file "$MODELS/qwen/different.data" 1048576 B        # same size, different content: must not be linked
make_file "$MODELS/small/one.bin" 1024 C                 # identical but below the size floor
make_file "$MODELS/small/two.bin" 1024 C
ln -s "$MODELS/qwen/prefill.data" "$MODELS/qwen/link.data"
cp -- "$MODELS/qwen/prefill.data" "$TEST_ROOT/original-A"
cp -- "$MODELS/qwen/different.data" "$TEST_ROOT/original-B"

output="$(bash "$SCRIPT" "$MODELS")"
printf '%s\n' "$output" | grep -q 'Deduplicated 2 file(s)' || fail "expected 2 files linked, got: $output"

[[ "$(inode "$MODELS/qwen/prefill.data")" == "$(inode "$MODELS/qwen/decode.data")" ]] || fail "identical files were not linked"
[[ "$(inode "$MODELS/qwen/prefill.data")" == "$(inode "$MODELS/other dir/nested/copy of weights.bin")" ]] || fail "third copy (name with spaces) was not linked"
[[ "$(inode "$MODELS/qwen/different.data")" != "$(inode "$MODELS/qwen/prefill.data")" ]] || fail "different content of equal size was linked"
[[ "$(inode "$MODELS/small/one.bin")" != "$(inode "$MODELS/small/two.bin")" ]] || fail "files below the size floor were linked"
[[ -L "$MODELS/qwen/link.data" ]] || fail "the symlink was replaced"
cmp -s "$TEST_ROOT/original-A" "$MODELS/qwen/decode.data" || fail "linked content changed"
cmp -s "$TEST_ROOT/original-B" "$MODELS/qwen/different.data" || fail "unlinked content changed"
find "$MODELS" -name '*.dedupe-*' | grep -q . && fail "temporary link files were left behind"

# Idempotent: a second run has nothing left to do.
bash "$SCRIPT" "$MODELS" | grep -q 'Deduplicated 0 file(s)' || fail "second run was not a no-op"

# The model downloader writes <file>.partial and renames it over the destination. That must un-link only that name.
make_file "$MODELS/qwen/decode.data.partial" 1048576 Z
mv -f -- "$MODELS/qwen/decode.data.partial" "$MODELS/qwen/decode.data"
[[ "$(inode "$MODELS/qwen/decode.data")" != "$(inode "$MODELS/qwen/prefill.data")" ]] || fail "rename-over update kept the link"
cmp -s "$TEST_ROOT/original-A" "$MODELS/qwen/prefill.data" || fail "updating one file changed its former twin"

# Inputs are validated.
bash "$SCRIPT" "$TEST_ROOT/does-not-exist" 2>/dev/null && fail "a missing directory should fail"
TRACKDUB_DEDUPE_MIN_BYTES=abc bash "$SCRIPT" "$MODELS" 2>/dev/null && fail "a non-numeric size floor should fail"

echo "dedupe-model-files tests passed"
