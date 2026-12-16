#!/usr/bin/env bash
# Exercise only the watchdog with stubbed time, state, and external side effects.
set -euo pipefail

here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
script="${1:-$here/../run-batch.sh}"
# shellcheck source=/dev/null
source <(sed -n '/^watch_clip() {$/,/^}$/p' "$script")

LOG="$(mktemp)"
trap 'rm -f -- "$LOG"' EXIT
printf '[Started] Translation\n' > "$LOG"
export CLIP_TIMEOUT_MINUTES=1
export STALL_MINUTES=12

date() { echo 500; }
sleep() { :; }
kill() { [[ "$clip_alive" == true ]]; }
capture_stall_snapshot() {
    if [[ "$finishes_during_snapshot" == true ]]; then
        clip_alive=false
    fi
}
stop_clip() {
    clip_alive=false
    echo WATCHDOG_STOP
}
upload_stall_snapshot() { :; }
emit_metric() { printf 'METRIC %s %s\n' "$1" "$4"; }

clip_alive=true finishes_during_snapshot=true
output="$(watch_clip 42 stub "$LOG" 0 1)"
[[ -z "$output" ]] || { printf 'False stall for a completed clip: %s\n' "$output" >&2; exit 1; }

clip_alive=true finishes_during_snapshot=false
output="$(watch_clip 42 stub "$LOG" 0 1)"
grep -qx 'WATCHDOG_STOP' <<< "$output"
grep -qx 'METRIC ClipsStalled Translation' <<< "$output"
grep -q "TIMED OUT.*in stage 'Translation'" <<< "$output"
echo 'run-batch watchdog tests passed'
