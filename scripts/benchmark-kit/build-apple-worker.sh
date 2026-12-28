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
#   - xcodebuild schemes are discovered via `xcodebuild -list` (SwiftPM names them after
#     the package/target, not the product) and tried in preference order; only a scheme
#     whose build succeeds AND produces the worker binary is accepted. DerivedData from
#     a failed attempt is never packaged, and the build falls back to swift build with a
#     loud warning. swift build cannot compile MLX Metal shaders, so the fallback cannot
#     satisfy the metallib requirement below unless MLX_METALLIB is supplied.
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

# SwiftPM's command-line build cannot compile Metal shaders (upstream mlx-swift
# limitation; only an Xcode build produces mlx.metallib), so the xcodebuild path is
# the one that can satisfy the metallib requirement below. SwiftPM packages expose
# auto-generated schemes named after the package/target rather than the product, so
# discover the schemes with `xcodebuild -list` instead of guessing a name.
XCODE_SCHEMES=()
discover_xcode_schemes() {
  local list_output line trimmed in_schemes=0
  list_output="$(cd "$SWIFT_PKG_STAGE" && xcodebuild -list 2>/dev/null)" || return 1
  XCODE_SCHEMES=()
  while IFS= read -r line; do
    trimmed="${line#"${line%%[![:space:]]*}"}"
    trimmed="${trimmed%"${trimmed##*[![:space:]]}"}"
    if [[ "$in_schemes" == 0 ]]; then
      [[ "$trimmed" == "Schemes:" ]] && in_schemes=1
      continue
    fi
    [[ -z "$trimmed" ]] && break
    XCODE_SCHEMES+=("$trimmed")
  done <<< "$list_output"
  [[ ${#XCODE_SCHEMES[@]} -gt 0 ]]
}

# Preference order: the package scheme (builds every product and target, including
# the MLX shader bundle), then the product name, the target name, then listed order.
order_xcode_schemes() {
  local s
  XCODE_SCHEMES_ORDERED=()
  for s in "${XCODE_SCHEMES[@]}"; do [[ "$s" == *-Package ]] && XCODE_SCHEMES_ORDERED+=("$s"); done
  for s in "${XCODE_SCHEMES[@]}"; do [[ "$s" == "trackdub-apple-worker" ]] && XCODE_SCHEMES_ORDERED+=("$s"); done
  for s in "${XCODE_SCHEMES[@]}"; do [[ "$s" == "TrackdubAppleWorker" ]] && XCODE_SCHEMES_ORDERED+=("$s"); done
  for s in "${XCODE_SCHEMES[@]}"; do
    [[ " ${XCODE_SCHEMES_ORDERED[*]:-} " == *" $s "* ]] || XCODE_SCHEMES_ORDERED+=("$s")
  done
  return 0
}

if command -v xcodebuild >/dev/null 2>&1 && xcodebuild -version >/dev/null 2>&1; then
  if discover_xcode_schemes; then
    order_xcode_schemes
    for XCODE_SCHEME in "${XCODE_SCHEMES_ORDERED[@]}"; do
      echo "Building trackdub-apple-worker and MLX Metal shaders via xcodebuild (scheme: ${XCODE_SCHEME})..."
      XCODEBUILD_STATUS=0
      (
        cd "$SWIFT_PKG_STAGE"
        xcodebuild build \
          -scheme "$XCODE_SCHEME" \
          -destination 'platform=OS X' \
          -configuration Release \
          -derivedDataPath "$SWIFT_SCRATCH/derived" \
          CODE_SIGNING_ALLOWED=NO >/dev/null
      ) || XCODEBUILD_STATUS=$?
      if [[ $XCODEBUILD_STATUS -eq 0 && -f "$SWIFT_SCRATCH/derived/Build/Products/Release/trackdub-apple-worker" ]]; then
        BUILT_WORKER="$SWIFT_SCRATCH/derived/Build/Products/Release/trackdub-apple-worker"
        BUILT_PRODUCTS_DIR="$SWIFT_SCRATCH/derived/Build/Products/Release"
        break
      fi
      echo "WARNING: xcodebuild scheme '${XCODE_SCHEME}' produced no worker binary (status ${XCODEBUILD_STATUS})." >&2
    done
  else
    echo "WARNING: could not list xcodebuild schemes for the worker package." >&2
  fi
  if [[ -z "$BUILT_WORKER" ]]; then
    echo "WARNING: xcodebuild produced no worker binary; falling back to swift build." >&2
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
  echo "NOTE: swift build cannot compile MLX Metal shaders (upstream mlx-swift limitation); build the worker with xcodebuild on macOS or supply the library via MLX_METALLIB." >&2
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
