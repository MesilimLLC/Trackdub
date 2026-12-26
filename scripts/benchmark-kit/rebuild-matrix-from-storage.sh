#!/usr/bin/env bash
# Sync multi-machine evidence runs from Azure Blob Storage (or use --local-runs-dir),
# verify every run's SHA256SUMS.txt, rebuild the single canonical compatibility matrix,
# and optionally upload the matrix snapshot with --overwrite=false.
set -euo pipefail

OUTPUT_DIR="./matrix-out"
LOCAL_RUNS_DIR=""
STORAGE_URL="${TRACKDUB_EVIDENCE_STORAGE_URL:-}"
SAS_TOKEN="${TRACKDUB_EVIDENCE_SAS_TOKEN:-${TRACKDUB_EVIDENCE_SAS:-}}"
GIT_SHA="$(git rev-parse --short HEAD 2>/dev/null || echo 'nogit')"
UPLOAD_MATRIX=0

usage() {
  cat <<'EOF'
Usage: rebuild-matrix-from-storage.sh --output-dir <dir>
  [--local-runs-dir <dir>]
  [--storage-url <https://account.blob.core.windows.net/container>]
  [--sas-token <token>] [--git-sha <sha>] [--upload-matrix]
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --output-dir) OUTPUT_DIR="$2"; shift 2 ;;
    --local-runs-dir) LOCAL_RUNS_DIR="$2"; shift 2 ;;
    --storage-url) STORAGE_URL="$2"; shift 2 ;;
    --sas-token) SAS_TOKEN="$2"; shift 2 ;;
    --git-sha) GIT_SHA="$2"; shift 2 ;;
    --upload-matrix) UPLOAD_MATRIX=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "ERROR: Unknown argument: $1" >&2; usage >&2; exit 1 ;;
  esac
done

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ -x "$SCRIPT_DIR/Trackdub.Benchmarks.DevHost" ]]; then
  RUNNER_CMD=("$SCRIPT_DIR/Trackdub.Benchmarks.DevHost")
elif [[ -f "$SCRIPT_DIR/Trackdub.Benchmarks.DevHost.dll" ]]; then
  RUNNER_CMD=(dotnet "$SCRIPT_DIR/Trackdub.Benchmarks.DevHost.dll")
else
  echo "ERROR: Trackdub.Benchmarks.DevHost not found in $SCRIPT_DIR" >&2
  exit 1
fi

if [[ "$STORAGE_URL" == *\?* ]]; then
  INLINE_SAS="${STORAGE_URL#*\?}"
  STORAGE_URL="${STORAGE_URL%%\?*}"
  [[ -z "$SAS_TOKEN" ]] && SAS_TOKEN="$INLINE_SAS"
fi
STORAGE_URL="${STORAGE_URL%/}"
SAS_TOKEN="${SAS_TOKEN#\?}"

TEMP_ROOT=""
trap '[[ -n "$TEMP_ROOT" ]] && rm -rf "$TEMP_ROOT"' EXIT

if [[ -n "$LOCAL_RUNS_DIR" ]]; then
  RUNS_DIR="$LOCAL_RUNS_DIR"
else
  [[ -n "$STORAGE_URL" && "$STORAGE_URL" != *"<account>"* ]] || { echo "ERROR: Set --storage-url or TRACKDUB_EVIDENCE_STORAGE_URL." >&2; exit 1; }
  [[ -n "$SAS_TOKEN" ]] || { echo "ERROR: Set --sas-token or TRACKDUB_EVIDENCE_SAS_TOKEN." >&2; exit 1; }
  command -v azcopy >/dev/null 2>&1 || { echo "ERROR: azcopy is required to sync runs from storage." >&2; exit 1; }
  TEMP_ROOT="$(mktemp -d)"
  RUNS_DIR="${TEMP_ROOT}/runs"
  mkdir -p "$RUNS_DIR"
  azcopy sync "${STORAGE_URL}/runs/?${SAS_TOKEN}" "${RUNS_DIR}" --recursive
fi

sha256_check() {
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum -c "$@"
  else
    shasum -a 256 -c "$@"
  fi
}

# Verify every run directory that carries SHA256SUMS.txt.
VERIFIED=0
while IFS= read -r sums_file; do
  run_dir="$(dirname "$sums_file")"
  (cd "$run_dir" && sha256_check SHA256SUMS.txt >/dev/null)
  VERIFIED=$(( VERIFIED + 1 ))
done < <(find "$RUNS_DIR" -type f -name 'SHA256SUMS.txt' | sort)
echo "Verified ${VERIFIED} run directory checksum file(s)."

mkdir -p "$OUTPUT_DIR"
"${RUNNER_CMD[@]}" catalog-matrix --evidence-dir "$RUNS_DIR" --output-dir "$OUTPUT_DIR"

if [[ "$UPLOAD_MATRIX" -eq 1 ]]; then
  [[ -n "$STORAGE_URL" && "$STORAGE_URL" != *"<account>"* ]] || { echo "ERROR: Set --storage-url or TRACKDUB_EVIDENCE_STORAGE_URL for --upload-matrix." >&2; exit 1; }
  [[ -n "$SAS_TOKEN" ]] || { echo "ERROR: Set --sas-token or TRACKDUB_EVIDENCE_SAS_TOKEN for --upload-matrix." >&2; exit 1; }
  command -v azcopy >/dev/null 2>&1 || { echo "ERROR: azcopy is required for --upload-matrix." >&2; exit 1; }
  TS="$(date -u +%Y%m%dT%H%M%SZ)"
  DEST="${STORAGE_URL}/matrices/${TS}-${GIT_SHA}"
  azcopy copy "${OUTPUT_DIR}/compatibility-matrix.*" "${DEST}/?${SAS_TOKEN}" --overwrite=false --put-md5 --check-length=true
  echo "Matrix snapshot uploaded: ${DEST}/"
fi
