#!/usr/bin/env bash
# Noninteractive, idempotent, bounded portable CPU ASR benchmark bootstrap (Linux/macOS).
# Runs without a Trackdub source checkout or .NET SDK.
set -euo pipefail

MODEL="whisper-tiny"
VARIANT=""
BACKEND="onnx"
PROVIDER="cpu"
ACCELERATION="automatic"
EVIDENCE_CLASS=""
HOST_ELIGIBILITY=""
PROFILE="quick"
OUTPUT_DIR="./results"
MODEL_CACHE_DIR="./model-cache"
FIXTURE_PATH=""
FIXTURE_SHA256="16352ac5560f521531351ab44febc794b9f937e73b10725b0306cf5c6addf5a7"
EVAL_MANIFEST_PATH=""
MIRROR_BASE_URL=""
ACQUIRE=0
TIMEOUT_SECONDS=600
MAX_CACHE_GB=20

while [[ $# -gt 0 ]]; do
  case "$1" in
    --model) MODEL="$2"; shift 2 ;;
    --variant) VARIANT="$2"; shift 2 ;;
    --backend) BACKEND="$2"; shift 2 ;;
    --provider) PROVIDER="$2"; shift 2 ;;
    --acceleration) ACCELERATION="$2"; shift 2 ;;
    --evidence-class) EVIDENCE_CLASS="$2"; shift 2 ;;
    --host-eligibility) HOST_ELIGIBILITY="$2"; shift 2 ;;
    --profile) PROFILE="$2"; shift 2 ;;
    --output-dir) OUTPUT_DIR="$2"; shift 2 ;;
    --model-cache-dir) MODEL_CACHE_DIR="$2"; shift 2 ;;
    --fixture) FIXTURE_PATH="$2"; shift 2 ;;
    --sha256) FIXTURE_SHA256="$2"; shift 2 ;;
    --eval-manifest) EVAL_MANIFEST_PATH="$2"; shift 2 ;;
    --mirror-url) MIRROR_BASE_URL="$2"; shift 2 ;;
    --acquire) ACQUIRE=1; shift ;;
    --timeout-seconds) TIMEOUT_SECONDS="$2"; shift 2 ;;
    --max-cache-gb) MAX_CACHE_GB="$2"; shift 2 ;;
    *) echo "Unknown argument: $1" >&2; exit 1 ;;
  esac
done

KIT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RUNNER="$KIT_DIR/Trackdub.Benchmarks.DevHost"
if [[ ! -x "$RUNNER" ]]; then
  if [[ -f "$KIT_DIR/Trackdub.Benchmarks.DevHost.dll" ]]; then
    RUNNER_CMD=(dotnet "$KIT_DIR/Trackdub.Benchmarks.DevHost.dll")
  else
    echo "ERROR: Runner binary not found in $KIT_DIR" >&2
    exit 1
  fi
else
  RUNNER_CMD=("$RUNNER")
fi

[[ -z "$FIXTURE_PATH" ]] && FIXTURE_PATH="$KIT_DIR/fixtures/source.wav"
[[ -z "$EVAL_MANIFEST_PATH" ]] && EVAL_MANIFEST_PATH="$KIT_DIR/fixtures/eval-manifest.json"

mkdir -p "$OUTPUT_DIR" "$MODEL_CACHE_DIR"

if [[ "$ACQUIRE" -eq 1 ]]; then
  if ! CACHE_KIB=$(du -sk "$MODEL_CACHE_DIR" | awk 'NR == 1 { print $1 }') ||
    [[ ! "$CACHE_KIB" =~ ^[0-9]+$ ]]; then
    echo "ERROR: Could not measure the model cache. Refusing download." >&2
    exit 1
  fi
  MAX_KIB=$(( MAX_CACHE_GB * 1024 * 1024 ))
  if [[ "$CACHE_KIB" -ge "$MAX_KIB" ]]; then
    echo "ERROR: Model cache ($CACHE_KIB KiB) exceeds MaxCacheGb (${MAX_CACHE_GB} GB). Refusing download." >&2
    exit 1
  fi
fi

if [[ -n "$MIRROR_BASE_URL" ]]; then
  # Never echo MIRROR_BASE_URL because it may contain a scoped SAS query token.
  export TRACKDUB_MODEL_MIRROR_BASE_URL="$MIRROR_BASE_URL"
  echo "Using configured private mirror override (URL redacted)."
fi

echo "Step 1/3: Probing host hardware and runtime..."
"${RUNNER_CMD[@]}" probe --output "$OUTPUT_DIR/probe.json" --format both

echo "Step 2/3: Running ASR benchmark ($MODEL, backend=$BACKEND, provider=$PROVIDER, profile=$PROFILE)..."
BENCH_ARGS=(
  asr-bench "$FIXTURE_PATH"
  --output "$OUTPUT_DIR"
  --model "$MODEL"
  --backend "$BACKEND"
  --provider "$PROVIDER"
  --acceleration "$ACCELERATION"
  --profile "$PROFILE"
  --sha256 "$FIXTURE_SHA256"
  --fixture-id "cloud-poc-en-v1"
  --fixture-license "CC0-1.0"
  --source-language en
  --model-cache-directory "$MODEL_CACHE_DIR"
  --timeout-seconds "$TIMEOUT_SECONDS"
  --max-cache-gb "$MAX_CACHE_GB"
)
[[ -n "$VARIANT" ]] && BENCH_ARGS+=(--variant "$VARIANT")
[[ -n "$EVIDENCE_CLASS" ]] && BENCH_ARGS+=(--evidence-class "$EVIDENCE_CLASS")
[[ -n "$HOST_ELIGIBILITY" ]] && BENCH_ARGS+=(--host-eligibility "$HOST_ELIGIBILITY")
[[ -f "$EVAL_MANIFEST_PATH" ]] && BENCH_ARGS+=(--quality-eval-set "$EVAL_MANIFEST_PATH")
[[ "$ACQUIRE" -eq 1 ]] && BENCH_ARGS+=(--acquire)

set +e
"${RUNNER_CMD[@]}" "${BENCH_ARGS[@]}"
BENCH_EXIT=$?
set -e

echo "Step 3/3: Generating compatibility matrix..."
"${RUNNER_CMD[@]}" catalog-matrix --evidence-dir "$OUTPUT_DIR" --output-dir "$OUTPUT_DIR/catalog"

exit "$BENCH_EXIT"
