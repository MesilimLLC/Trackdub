#!/usr/bin/env bash
# Upload one portable benchmark run folder to Azure Blob Storage with:
# - scoped SAS authentication (never printed or logged)
# - strict no-overwrite guard (remote HEAD check + azcopy --overwrite=false)
# - local SHA256SUMS.txt generation + post-upload remote checksum verification
set -euo pipefail

RUN_DIR=""
RUN_ID=""
STORAGE_URL="${TRACKDUB_EVIDENCE_STORAGE_URL:-}"
SAS_TOKEN="${TRACKDUB_EVIDENCE_SAS_TOKEN:-${TRACKDUB_EVIDENCE_SAS:-}}"
GPU_SLUG="cpu"
KIT_VERSION="dev"
DRY_RUN=0

usage() {
  cat <<'EOF'
Usage: upload-evidence-run.sh --run-dir <dir> [--run-id <id>]
  [--storage-url <https://account.blob.core.windows.net/container>]
  [--sas-token <token>] [--gpu-slug <slug>] [--kit-version <ver>] [--dry-run]
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --run-dir) RUN_DIR="$2"; shift 2 ;;
    --run-id) RUN_ID="$2"; shift 2 ;;
    --storage-url) STORAGE_URL="$2"; shift 2 ;;
    --sas-token) SAS_TOKEN="$2"; shift 2 ;;
    --gpu-slug) GPU_SLUG="$2"; shift 2 ;;
    --kit-version) KIT_VERSION="$2"; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "ERROR: Unknown argument: $1" >&2; usage >&2; exit 1 ;;
  esac
done

[[ -n "$RUN_DIR" && -d "$RUN_DIR" ]] || { echo "ERROR: --run-dir must point to an existing directory." >&2; exit 1; }

sha256_hash() {
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum "$@"
  else
    shasum -a 256 "$@"
  fi
}

sha256_check() {
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum -c "$@"
  else
    shasum -a 256 -c "$@"
  fi
}

if [[ -z "$RUN_ID" ]]; then
  TS="$(date -u +%Y%m%dT%H%M%SZ)"
  HOST_HASH="$(printf '%s' "$(hostname)" | sha256_hash | cut -c1-8)"
  OS_SLUG="$(uname -s | tr '[:upper:]' '[:lower:]')"
  if [[ "$OS_SLUG" == "darwin" ]]; then
    OS_SLUG="macos"
  fi
  ARCH_SLUG="$(uname -m | tr '[:upper:]' '[:lower:]')"
  SHORT_ID="$(head -c 4 /dev/urandom | od -An -tx1 | tr -d ' \n')"
  GPU_CLEAN="$(printf '%s' "$GPU_SLUG" | tr '[:upper:]' '[:lower:]' | tr -cs 'a-z0-9-' '-')"
  GPU_CLEAN="${GPU_CLEAN#-}"
  GPU_CLEAN="${GPU_CLEAN%-}"
  RUN_ID="${TS}-${HOST_HASH}-${OS_SLUG}-${ARCH_SLUG}-${GPU_CLEAN:-cpu}-${KIT_VERSION}-${SHORT_ID}"
fi

# Strip any inline query string from STORAGE_URL into SAS_TOKEN so it is never logged.
if [[ "$STORAGE_URL" == *\?* ]]; then
  INLINE_SAS="${STORAGE_URL#*\?}"
  STORAGE_URL="${STORAGE_URL%%\?*}"
  [[ -z "$SAS_TOKEN" ]] && SAS_TOKEN="$INLINE_SAS"
fi
STORAGE_URL="${STORAGE_URL%/}"
SAS_TOKEN="${SAS_TOKEN#\?}"

if [[ -z "$STORAGE_URL" || "$STORAGE_URL" == *"<account>"* ]]; then
  echo "ERROR: Set --storage-url or TRACKDUB_EVIDENCE_STORAGE_URL to a real Azure Blob container URL." >&2
  exit 1
fi
if [[ -z "$SAS_TOKEN" ]]; then
  echo "ERROR: Set --sas-token or TRACKDUB_EVIDENCE_SAS_TOKEN (scoped read/create/write, no delete/overwrite)." >&2
  exit 1
fi

JSON_FILES=()
while IFS= read -r jf; do
  [[ -n "$jf" ]] && JSON_FILES+=("$jf")
done < <(cd "$RUN_DIR" && find . -type f -name '*.json' | sort)
if [[ "${#JSON_FILES[@]}" -eq 0 ]]; then
  echo "ERROR: No .json evidence files found in $RUN_DIR" >&2
  exit 1
fi

(
  cd "$RUN_DIR"
  rm -f SHA256SUMS.txt
  sha256_hash "${JSON_FILES[@]}" | sort -k2 > SHA256SUMS.txt
  sha256_check SHA256SUMS.txt >/dev/null
)

DEST_BASE="${STORAGE_URL}/runs/${RUN_ID}"
echo "Run ID: ${RUN_ID}"
echo "Destination (SAS redacted): ${DEST_BASE}/"
echo "Local files checksummed: ${#JSON_FILES[@]} JSON file(s)"

if [[ "$DRY_RUN" -eq 1 ]]; then
  echo "DRY RUN: Verified local SHA256SUMS.txt; skipping remote HEAD check, upload, and remote verification."
  exit 0
fi

command -v azcopy >/dev/null 2>&1 || { echo "ERROR: azcopy is required for upload and remote verification." >&2; exit 1; }
command -v curl >/dev/null 2>&1 || { echo "ERROR: curl is required for remote no-overwrite check." >&2; exit 1; }

# Enforce strict no-overwrite before uploading.
HTTP_CODE="$(curl -sS -o /dev/null -w '%{http_code}' --head "${DEST_BASE}/SHA256SUMS.txt?${SAS_TOKEN}")"
if [[ "$HTTP_CODE" == "200" ]]; then
  echo "ERROR: Remote run already exists at ${DEST_BASE}/SHA256SUMS.txt (no-overwrite enforced)." >&2
  exit 1
elif [[ "$HTTP_CODE" != "404" ]]; then
  echo "ERROR: Unexpected HTTP status ${HTTP_CODE} checking ${DEST_BASE}/SHA256SUMS.txt" >&2
  exit 1
fi

azcopy copy "${RUN_DIR}/*" "${DEST_BASE}/?${SAS_TOKEN}" \
  --recursive \
  --overwrite=false \
  --put-md5 \
  --check-length=true </dev/null \
  --include-pattern="*.json;SHA256SUMS.txt"

VERIFY_DIR="$(mktemp -d)"
trap 'rm -rf "$VERIFY_DIR"' EXIT
azcopy copy "${DEST_BASE}/*?${SAS_TOKEN}" "${VERIFY_DIR}/" --recursive --check-length=true </dev/null
(
  cd "$VERIFY_DIR"
  sha256_check SHA256SUMS.txt
)
echo "Uploaded and remotely verified: ${DEST_BASE}/"
