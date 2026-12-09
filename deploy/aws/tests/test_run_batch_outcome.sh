#!/usr/bin/env bash
# Exercise run_clip in isolation. Do not source the cloud bootstrap script.
set -euo pipefail

here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
script="${1:-$here/../run-batch.sh}"
source <(sed -n '/^run_clip() {$/,/^}$/p' "$script")

sandbox="$(mktemp -d)"
trap 'rmdir "$sandbox" 2>/dev/null || true' EXIT
WORK="$sandbox"
JOBS_ROOT="$sandbox"
LOG=/dev/null
SUMMARY=/dev/null
RUN_BUCKET=stub
AWS_REGION=stub
DEST=s3://stub/results
SOURCE_LANGUAGE=en
TARGET_LANG=fr
PRESET=test
EXTRA_PIPELINE_ARGS=""

# Stub every external side effect of run_clip; in particular no AWS CLI or Docker.
install() { :; }
rm() { :; }
aws() {
    if [[ "$1 $2 $3" == 's3 cp s3://stub/fixture.mp4' ]]; then
        return "$input_exit"
    fi
}
chmod() { :; }
dc() { return "$pipeline_exit"; }
watch_clip() { :; }
python3() { echo "mock result"; }
emit_metric() { printf 'METRIC %s\n' "$1"; }
upload_with_retry() {
    if [[ "$3" == sync ]]; then
        echo "RESULT_UPLOAD"
        return "$upload_exit"
    fi
}

assert_clip_outcome() {
    local expected_metric="$1" expected_code="$2" actual_code=0 output
    output="$(run_clip fixture.mp4)" || actual_code=$?
    [[ "$actual_code" == "$expected_code" ]]
    grep -q "^METRIC $expected_metric$" <<< "$output"
    [[ "$(grep -Ec '^METRIC Clips(Succeeded|Failed)$' <<< "$output")" == 1 ]]
    [[ "$(grep -n '^RESULT_UPLOAD$' <<< "$output" | cut -d: -f1)" -lt \
       "$(grep -n "^METRIC $expected_metric$" <<< "$output" | cut -d: -f1)" ]]
}

input_exit=1 pipeline_exit=0 upload_exit=0
input_failure="$(run_clip fixture.mp4)" && { echo 'Expected input failure' >&2; exit 1; }
[[ "$(grep -c '^METRIC ClipsFailed$' <<< "$input_failure")" == 1 ]]
! grep -qE 'RESULT_UPLOAD|METRIC ClipsSucceeded' <<< "$input_failure"

input_exit=0 pipeline_exit=0 upload_exit=0
assert_clip_outcome ClipsSucceeded 0
pipeline_exit=0 upload_exit=1
assert_clip_outcome ClipsFailed 1
pipeline_exit=7 upload_exit=0
assert_clip_outcome ClipsFailed 7

echo "run-batch result upload and clip outcome tests passed"
