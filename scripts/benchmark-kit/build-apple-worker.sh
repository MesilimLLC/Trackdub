#!/usr/bin/env bash
# Stage the native Apple Swift worker (trackdub-apple-worker) into a portable kit.
#
# Environment interface (all but RID/OUT_DIR/REPO_ROOT have defaults):
#   RID               target runtime identifier (osx-arm64 or osx-x64)   [required]
#   OUT_DIR           kit output directory                               [required]
#   REPO_ROOT         repository root                                    [required]
#   FLAVOR            kit flavor (cpu/cuda/apple); apple requires a worker [default: cpu]
#   SCRATCH_ROOT      parent of the .swift-build-<RID> scratch dir       [default: dirname OUT_DIR]
#   APPLE_WORKER_SRC  worker package source dir                          [default: $REPO_ROOT/workers/apple]
#   APPLE_WORKER_DEST destination binary path                            [default: $OUT_DIR/runtimes/$RID/native/trackdub-apple-worker]
#   APPLE_WORKER_BIN  prebuilt worker binary to copy instead of building [optional]
#   MLX_METALLIB      external mlx.metallib fallback                     [optional]
#
# Failure semantics:
#   - The whole scratch area is cleaned before building, so no artifact from a previous
#     run can be packaged as if it were freshly built.
#   - A failed xcodebuild contributes no products; DerivedData is never consulted after
#     a failure, and the build falls back to swift build with a loud warning.
#   - A failed swift build aborts the script; no worker is packaged.
#   - mlx.metallib is required: the worker always compiles the MLX services, which need
#     the Metal shader library at runtime. A missing library is a build failure, not a
#     silent skip, so kits never ship a ready-looking archive that fails at inference.
#     This also applies to the APPLE_WORKER_BIN prebuilt path: the library must sit
#     next to the prebuilt binary or be supplied via MLX_METALLIB.
set -euo pipefail

RID="${RID:?RID is required (e.g. osx-arm64)}"
OUT_DIR="${OUT_DIR:?OUT_DIR is required}"
REPO_ROOT="${REPO_ROOT:?REPO_ROOT is required}"
FLAVOR="${FLAVOR:-cpu}"
APPLE_WORKER_SRC="${APPLE_WORKER_SRC:-$REPO_ROOT/workers/apple}"
APPLE_WORKER_DEST="${APPLE_WORKER_DEST:-$OUT_DIR/runtimes/$RID/native/trackdub-apple-worker}"
SCRATCH_ROOT="${SCRATCH_ROOT:-$(dirname "$OUT_DIR")}"

if [[ -n "${APPLE_WORKER_BIN:-}" && -f "${APPLE_WORKER_BIN}" ]]; then
  # Resolve the Metal shader library before copying anything, so a failed packaging
  # leaves no ready-looking worker behind. The MLX services need mlx.metallib at
  # runtime even when the worker binary itself was built elsewhere.
  PREBUILT_METALLIB=""
  if [[ -f "$(dirname "$APPLE_WORKER_BIN")/mlx.metallib" ]]; then
    PREBUILT_METALLIB="$(dirname "$APPLE_WORKER_BIN")/mlx.metallib"
  elif [[ -n "${MLX_METALLIB:-}" && -f "${MLX_METALLIB}" ]]; then
    PREBUILT_METALLIB="${MLX_METALLIB}"
  fi
  if [[ -z "$PREBUILT_METALLIB" ]]; then
    echo "ERROR: APPLE_WORKER_BIN is set but no mlx.metallib was found next to the binary or via MLX_METALLIB; the MLX backends require it at runtime." >&2
    exit 1
  fi
  mkdir -p "$(dirname "$APPLE_WORKER_DEST")"
  cp "${APPLE_WORKER_BIN}" "$APPLE_WORKER_DEST"
  chmod 755 "$APPLE_WORKER_DEST"
  cp "$PREBUILT_METALLIB" "$(dirname "$APPLE_WORKER_DEST")/mlx.metallib"
  if command -v codesign >/dev/null 2>&1; then
    codesign --force --sign - "$APPLE_WORKER_DEST"
  fi
  exit 0
fi

BUILD_CONDITIONS_MET=false
if [[ -f "$APPLE_WORKER_SRC/Package.swift" ]] \
  && [[ "$(uname -s)" == "Darwin" ]] \
  && { { [[ "$RID" == "osx-arm64" && "$(uname -m)" == "arm64" ]]; } || { [[ "$RID" == "osx-x64" && "$(uname -m)" == "x86_64" ]]; }; } \
  && command -v swift >/dev/null 2>&1; then
  BUILD_CONDITIONS_MET=true
fi

if [[ "$BUILD_CONDITIONS_MET" != true ]]; then
  if [[ "$FLAVOR" == "apple" ]]; then
    echo "ERROR: Apple flavor requires a matching Darwin host with swift or APPLE_WORKER_BIN set." >&2
    exit 1
  fi
  # Non-Apple flavors skip the worker silently on hosts that cannot build it.
  exit 0
fi

echo "Building native Apple worker (trackdub-apple-worker) for ${RID}..."
SWIFT_SCRATCH="$SCRATCH_ROOT/.swift-build-${RID}"
SWIFT_PKG_STAGE="$SWIFT_SCRATCH/package"
rm -rf "${SWIFT_SCRATCH:?...}"
mkdir -p "$SWIFT_PKG_STAGE"
cp -R "$APPLE_WORKER_SRC/." "$SWIFT_PKG_STAGE/"

APPLE_NATIVE_DIR="$(dirname "$APPLE_WORKER_DEST")"
mkdir -p "$APPLE_NATIVE_DIR"

BUILT_WORKER=""
BUILT_PRODUCTS_DIR=""
if command -v xcodebuild >/dev/null 2>&1 && xcodebuild -version >/dev/null 2>&1; then
  echo "Building trackdub-apple-worker and MLX Metal shaders via xcodebuild..."
  XCODEBUILD_STATUS=0
  (
    cd "$SWIFT_PKG_STAGE"
    xcodebuild build \
      -scheme trackdub-apple-worker \
      -destination 'platform=OS X' \
      -configuration Release \
      -derivedDataPath "$SWIFT_SCRATCH/derived" \
      CODE_SIGNING_ALLOWED=NO >/dev/null
  ) || XCODEBUILD_STATUS=$?
  if [[ $XCODEBUILD_STATUS -ne 0 ]]; then
    echo "WARNING: xcodebuild failed (status ${XCODEBUILD_STATUS}); falling back to swift build." >&2
  elif [[ -f "$SWIFT_SCRATCH/derived/Build/Products/Release/trackdub-apple-worker" ]]; then
    BUILT_WORKER="$SWIFT_SCRATCH/derived/Build/Products/Release/trackdub-apple-worker"
    BUILT_PRODUCTS_DIR="$SWIFT_SCRATCH/derived/Build/Products/Release"
  else
    echo "WARNING: xcodebuild succeeded but produced no worker binary; falling back to swift build." >&2
  fi
fi

if [[ -z "$BUILT_WORKER" ]]; then
  echo "Building trackdub-apple-worker via swift build..."
  if ! swift build --package-path "$SWIFT_PKG_STAGE" --scratch-path "$SWIFT_SCRATCH/build" -c release; then
    echo "ERROR: swift build failed for trackdub-apple-worker; refusing to package a worker." >&2
    exit 1
  fi
  BUILT_WORKER="$SWIFT_SCRATCH/build/release/trackdub-apple-worker"
  BUILT_PRODUCTS_DIR="$SWIFT_SCRATCH/build/release"
fi

[[ -f "$BUILT_WORKER" ]] || { echo "ERROR: Expected built Apple worker at $BUILT_WORKER" >&2; exit 1; }

BUILT_METALLIB=""
if [[ -f "$BUILT_PRODUCTS_DIR/mlx-swift_Cmlx.bundle/Contents/Resources/default.metallib" ]]; then
  BUILT_METALLIB="$BUILT_PRODUCTS_DIR/mlx-swift_Cmlx.bundle/Contents/Resources/default.metallib"
elif [[ -f "$BUILT_PRODUCTS_DIR/default.metallib" ]]; then
  BUILT_METALLIB="$BUILT_PRODUCTS_DIR/default.metallib"
elif [[ -n "${MLX_METALLIB:-}" && -f "${MLX_METALLIB}" ]]; then
  BUILT_METALLIB="${MLX_METALLIB}"
fi
# The worker always compiles the MLX services, which require mlx.metallib at runtime.
# Shipping the kit without it would produce a ready-looking archive that fails at
# inference time, so a missing library is a build failure, not a silent skip. Check
# before copying anything into the kit so a failed build leaves no packaged worker.
if [[ -z "$BUILT_METALLIB" ]]; then
  echo "ERROR: MLX Metal shader library (mlx.metallib) not found in build products or MLX_METALLIB; the MLX backends require it at runtime." >&2
  exit 1
fi

cp "$BUILT_WORKER" "$APPLE_WORKER_DEST"
chmod 755 "$APPLE_WORKER_DEST"

for bundle_dir in "$BUILT_PRODUCTS_DIR"/*.bundle; do
  [[ -d "$bundle_dir" ]] || continue
  rm -rf "${APPLE_NATIVE_DIR:?...}/$(basename "$bundle_dir")"
  cp -R "$bundle_dir" "$APPLE_NATIVE_DIR/"
done
cp "$BUILT_METALLIB" "$APPLE_NATIVE_DIR/mlx.metallib"

if command -v codesign >/dev/null 2>&1; then
  codesign --force --sign - "$APPLE_WORKER_DEST"
fi
