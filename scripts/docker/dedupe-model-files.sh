#!/usr/bin/env bash
# Hard-links byte-identical large model files so a worker reads (and stores) each distinct weight file once.
#
# Why: the Qwen3-TTS 1.7B graphs talker_prefill.onnx and talker_decode.onnx each ship a 5.66 GB external data file
# (.onnx.data) and the two files are byte-identical. A worker loads both graphs, so it read the same 5.7 GB twice. On an L4
# host with a 184 MB/s boot disk that was about 31 s of every run; with the files linked the second graph reads the bytes
# the first one just pulled into the page cache (Qwen3-TTS session creation 66 s -> 37 s, warm run 206 s -> 178-185 s).
#
# Safety: files are compared byte for byte, never by name or size alone. A new name is linked to an existing one with a
# temporary link plus an atomic rename, so a concurrent reader never sees a missing file. The model downloader writes
# <file>.partial and renames it over the destination, which replaces only that one name, so a later model update un-links
# a file instead of overwriting its twin. Files below the size floor, symlinks and files on other devices are left alone.
#
# Usage: scripts/docker/dedupe-model-files.sh [models-dir]
#   default models-dir: $TRACKDUB_DATA_ROOT/models (TRACKDUB_DATA_ROOT defaults to /mnt/trackdub-data)
# Optional:
#   TRACKDUB_DEDUPE_MIN_BYTES   smallest file considered (default 67108864, 64 MiB)
# Seeded files belong to the container user, so replacing them needs root: the script retries once under sudo.
set -euo pipefail

DATA_ROOT="${TRACKDUB_DATA_ROOT:-/mnt/trackdub-data}"
ROOT="${1:-$DATA_ROOT/models}"
MIN_BYTES="${TRACKDUB_DEDUPE_MIN_BYTES:-67108864}"

fail() { printf 'FAILED: %s\n' "$*" >&2; exit 1; }

[[ "$MIN_BYTES" =~ ^[1-9][0-9]*$ ]] || fail "TRACKDUB_DEDUPE_MIN_BYTES must be a positive integer, not '$MIN_BYTES'."
[[ -d "$ROOT" ]] || fail "$ROOT is not a directory. Seed the models first, or pass the models directory."

read -r -d '' DEDUPE_PY <<'PY' || true
import os, stat, sys

root, min_bytes = sys.argv[1], int(sys.argv[2])
CHUNK = 4 * 1024 * 1024


def same_bytes(a, b):
    with open(a, "rb") as fa, open(b, "rb") as fb:
        while True:
            ca, cb = fa.read(CHUNK), fb.read(CHUNK)
            if ca != cb:
                return False
            if not ca:
                return True


def replace_with_link(source, target):
    temp = f"{target}.dedupe-{os.getpid()}"
    os.link(source, temp)
    try:
        os.replace(temp, target)
    except BaseException:
        os.unlink(temp)
        raise


by_size = {}
for directory, _, names in os.walk(root):
    for name in names:
        path = os.path.join(directory, name)
        info = os.lstat(path)
        if stat.S_ISREG(info.st_mode) and info.st_size >= min_bytes:
            by_size.setdefault(info.st_size, []).append((info.st_dev, info.st_ino, path))

linked = saved = 0
for size, files in sorted(by_size.items()):
    if len(files) < 2:
        continue
    representatives = []  # one path per distinct content
    for dev, ino, path in files:
        if any(r[0] == dev and r[1] == ino for r in representatives):
            continue  # already linked to a representative
        match = next((r for r in representatives if r[0] == dev and same_bytes(r[2], path)), None)
        if match is None:
            representatives.append((dev, ino, path))
            continue
        try:
            replace_with_link(match[2], path)
        except PermissionError:
            print(f"permission denied linking {os.path.relpath(path, root)}", file=sys.stderr)
            sys.exit(13)
        linked += 1
        saved += size
        print(f"linked {os.path.relpath(path, root)} -> {os.path.relpath(match[2], root)} ({size / 1e9:.2f} GB)")

print(f"Deduplicated {linked} file(s), saving {saved / 1e9:.2f} GB under {root}")
PY

status=0
python3 -I -c "$DEDUPE_PY" "$ROOT" "$MIN_BYTES" || status=$?
if [[ "$status" -ne 0 ]]; then
  # Most likely a permission error on files owned by the container user; retry once as root.
  command -v sudo >/dev/null 2>&1 && [[ "$(id -u)" -ne 0 ]] \
    || fail "Deduplication failed (exit $status) and sudo is not available to retry."
  echo "Retrying under sudo (seeded files belong to the container user)."
  sudo -n python3 -I -c "$DEDUPE_PY" "$ROOT" "$MIN_BYTES" || fail "Deduplication failed under sudo."
fi
