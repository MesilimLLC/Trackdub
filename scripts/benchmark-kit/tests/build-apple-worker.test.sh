#!/usr/bin/env bash
# Failure-path and packaging tests for build-apple-worker.sh.
# Toolchain commands (uname, xcodebuild, swift, codesign) are stubbed via PATH so the
# tests run on any host; no macOS hardware or Swift toolchain is required.
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
BUILD_SCRIPT="$SCRIPT_DIR/../build-apple-worker.sh"
TEST_ROOT="$(cd -- "$(mktemp -d)" && pwd)"
cleanup() { rm -rf -- "${TEST_ROOT:?TEST_ROOT is required}"; }
trap cleanup EXIT

PASS=0
FAIL=0
ok()   { PASS=$((PASS + 1)); echo "ok - $1"; }
bad()  { FAIL=$((FAIL + 1)); echo "NOT OK - $1"; }
check() { # check <description> <command...>
  local desc="$1"; shift
  if "$@"; then ok "$desc"; else bad "$desc"; fi
}
file_content_is() { [ -f "$1" ] && [ "$(cat "$1")" = "$2" ]; }
file_lacks() { [ -f "$1" ] && ! grep -q "$2" "$1"; }

# ---------------------------------------------------------------------------
# Stub toolchain. Behavior is driven by env vars so each case reconfigures it.
# ---------------------------------------------------------------------------
STUB_BIN="$TEST_ROOT/bin"
mkdir -p "$STUB_BIN"

cat > "$STUB_BIN/uname" <<'MOCK'
#!/usr/bin/env bash
case "${1:-}" in
  -s) echo "${FAKE_UNAME_S:-Darwin}" ;;
  -m) echo "${FAKE_UNAME_M:-arm64}" ;;
  *)  echo "${FAKE_UNAME_S:-Darwin}" ;;
esac
MOCK

cat > "$STUB_BIN/xcodebuild" <<'MOCK'
#!/usr/bin/env bash
if [[ "${1:-}" == "-version" ]]; then
  echo "Xcode ${FAKE_XCODE_VERSION:-16.0}"
  exit 0
fi
# Simulate a build. FAKE_XCODEBUILD_STATUS controls the exit code; when the build
# "fails", a stale product is planted in DerivedData to prove it is never consulted.
if [[ "${FAKE_XCODEBUILD_PLANT_STALE:-}" == "1" ]]; then
  derived=""
  prev=""
  for arg in "$@"; do
    if [[ "$prev" == "-derivedDataPath" ]]; then derived="$arg"; fi
    prev="$arg"
  done
  if [[ -n "$derived" ]]; then
    mkdir -p "$derived/Build/Products/Release"
    echo "STALE" > "$derived/Build/Products/Release/trackdub-apple-worker"
  fi
fi
exit "${FAKE_XCODEBUILD_STATUS:-0}"
MOCK

cat > "$STUB_BIN/swift" <<'MOCK'
#!/usr/bin/env bash
if [[ "${1:-}" != "build" ]]; then
  echo "swift stub: unsupported command $1" >&2
  exit 2
fi
scratch=""
prev=""
for arg in "$@"; do
  if [[ "$prev" == "--scratch-path" ]]; then scratch="$arg"; fi
  prev="$arg"
done
[[ -n "$scratch" ]] || { echo "swift stub: missing --scratch-path" >&2; exit 2; }
if [[ "${FAKE_SWIFT_STATUS:-0}" != "0" ]]; then
  exit "$FAKE_SWIFT_STATUS"
fi
mkdir -p "$scratch/release"
echo "FRESH" > "$scratch/release/trackdub-apple-worker"
if [[ "${FAKE_SWIFT_EMIT_METALLIB:-1}" == "1" ]]; then
  mkdir -p "$scratch/release/mlx-swift_Cmlx.bundle/Contents/Resources"
  echo "METALLIB" > "$scratch/release/mlx-swift_Cmlx.bundle/Contents/Resources/default.metallib"
fi
MOCK

cat > "$STUB_BIN/codesign" <<'MOCK'
#!/usr/bin/env bash
exit 0
MOCK

chmod +x "$STUB_BIN/"*
export PATH="$STUB_BIN:$PATH"

# Fake worker package source.
FAKE_SRC="$TEST_ROOT/worker-src"
mkdir -p "$FAKE_SRC/Sources/TrackdubAppleWorker"
echo '// swift-tools-version: 6.3' > "$FAKE_SRC/Package.swift"
echo 'print("hi")' > "$FAKE_SRC/Sources/TrackdubAppleWorker/main.swift"

NATIVE_DIR="$TEST_ROOT/out/runtimes/osx-arm64/native"
WORKER="$NATIVE_DIR/trackdub-apple-worker"

run_build() { # run_build <out-dir>; stub controls are set as plain variables beforehand
  local out_dir="$1"
  local status=0
  # Subshell-scoped exports keep each run's configuration isolated; call sites set
  # the stub controls as plain variables beforehand and reset_case clears them.
  # Exporting an unset variable leaves it unset in the child, so the stubs' :- defaults
  # still apply.
  (
    export RID=osx-arm64 OUT_DIR="$out_dir" REPO_ROOT="$TEST_ROOT"
    export SCRATCH_ROOT="$TEST_ROOT/scratch" APPLE_WORKER_SRC="$FAKE_SRC"
    : "${FLAVOR:=cpu}"
    # Never honor an inherited destination: every case packages under OUT_DIR so the
    # checks below observe the files inside TEST_ROOT.
    unset APPLE_WORKER_DEST
    export FLAVOR MLX_METALLIB APPLE_WORKER_BIN
    export FAKE_XCODEBUILD_STATUS FAKE_XCODEBUILD_PLANT_STALE FAKE_SWIFT_STATUS
    export FAKE_SWIFT_EMIT_METALLIB FAKE_UNAME_S FAKE_UNAME_M
    bash "$BUILD_SCRIPT" > "$TEST_ROOT/output" 2>&1
  ) || status=$?
  echo "$status"
}

reset_case() {
  rm -rf "${TEST_ROOT:?TEST_ROOT is required}/scratch" "${TEST_ROOT:?TEST_ROOT is required}/out"
  unset FLAVOR MLX_METALLIB APPLE_WORKER_BIN APPLE_WORKER_DEST FAKE_XCODEBUILD_STATUS FAKE_XCODEBUILD_PLANT_STALE FAKE_SWIFT_STATUS FAKE_SWIFT_EMIT_METALLIB FAKE_UNAME_S FAKE_UNAME_M 2>/dev/null || true
}

# ---------------------------------------------------------------------------
# Case 1: xcodebuild fails after planting a stale DerivedData product.
# The stale binary must never be packaged; the fresh swift build product wins.
# ---------------------------------------------------------------------------
reset_case
FAKE_XCODEBUILD_STATUS=1 FAKE_XCODEBUILD_PLANT_STALE=1 FAKE_SWIFT_STATUS=0
status=$(run_build "$TEST_ROOT/out")
check "xcodebuild failure falls back to swift build (exit 0)" test "$status" = "0"
check "stale DerivedData worker is not packaged" file_content_is "$WORKER" "FRESH"
check "stale content absent from packaged worker" file_lacks "$WORKER" "STALE"
check "metallib packaged from fresh build products" test -f "$NATIVE_DIR/mlx.metallib"
check "fallback warning was emitted" grep -q "falling back to swift build" "$TEST_ROOT/output"

# ---------------------------------------------------------------------------
# Case 2: swift build fails -> non-zero exit, no worker packaged.
# ---------------------------------------------------------------------------
reset_case
FAKE_SWIFT_STATUS=1
status=$(run_build "$TEST_ROOT/out")
check "swift build failure exits non-zero" test "$status" != "0"
check "no worker packaged after swift build failure" test ! -f "$WORKER"
check "swift failure message is actionable" grep -q "swift build failed" "$TEST_ROOT/output"

# ---------------------------------------------------------------------------
# Case 3: build succeeds but no metallib anywhere -> non-zero exit, nothing packaged.
# ---------------------------------------------------------------------------
reset_case
FAKE_SWIFT_EMIT_METALLIB=0
status=$(run_build "$TEST_ROOT/out")
check "missing metallib exits non-zero" test "$status" != "0"
check "no worker packaged when metallib is missing" test ! -f "$WORKER"
check "metallib error is actionable" grep -q "mlx.metallib" "$TEST_ROOT/output"

# ---------------------------------------------------------------------------
# Case 4: MLX_METALLIB env fallback satisfies the requirement.
# ---------------------------------------------------------------------------
reset_case
echo "EXTERNAL-METALLIB" > "$TEST_ROOT/external.metallib"
FAKE_SWIFT_EMIT_METALLIB=0 MLX_METALLIB="$TEST_ROOT/external.metallib"
status=$(run_build "$TEST_ROOT/out")
check "MLX_METALLIB fallback exits 0" test "$status" = "0"
check "external metallib packaged" file_content_is "$NATIVE_DIR/mlx.metallib" "EXTERNAL-METALLIB"

# ---------------------------------------------------------------------------
# Case 5a: prebuilt APPLE_WORKER_BIN without any metallib -> actionable failure,
# nothing packaged (the MLX backends cannot run without the shader library).
# ---------------------------------------------------------------------------
reset_case
echo "PREBUILT" > "$TEST_ROOT/prebuilt-worker"
APPLE_WORKER_BIN="$TEST_ROOT/prebuilt-worker"
status=$(run_build "$TEST_ROOT/out")
check "prebuilt worker without metallib exits non-zero" test "$status" != "0"
check "no worker packaged when prebuilt metallib is missing" test ! -f "$WORKER"
check "prebuilt metallib error is actionable" grep -q "mlx.metallib" "$TEST_ROOT/output"

# ---------------------------------------------------------------------------
# Case 5b: prebuilt APPLE_WORKER_BIN with MLX_METALLIB -> both files packaged,
# no build attempted (swift is configured to fail if invoked).
# ---------------------------------------------------------------------------
reset_case
echo "PREBUILT" > "$TEST_ROOT/prebuilt-worker"
echo "EXTERNAL-METALLIB" > "$TEST_ROOT/external.metallib"
APPLE_WORKER_BIN="$TEST_ROOT/prebuilt-worker" MLX_METALLIB="$TEST_ROOT/external.metallib" FAKE_SWIFT_STATUS=1
status=$(run_build "$TEST_ROOT/out")
check "prebuilt binary path exits 0 without building" test "$status" = "0"
check "prebuilt binary copied" file_content_is "$WORKER" "PREBUILT"
check "prebuilt metallib packaged" file_content_is "$NATIVE_DIR/mlx.metallib" "EXTERNAL-METALLIB"

# ---------------------------------------------------------------------------
# Case 6: non-Darwin host skips silently for cpu flavor, fails for apple flavor.
# ---------------------------------------------------------------------------
reset_case
FAKE_UNAME_S=Linux
status=$(run_build "$TEST_ROOT/out")
check "non-Darwin cpu flavor skips with exit 0" test "$status" = "0"
check "non-Darwin skip packages no worker" test ! -f "$WORKER"

reset_case
FAKE_UNAME_S=Linux FLAVOR=apple
status=$(run_build "$TEST_ROOT/out")
check "non-Darwin apple flavor fails" test "$status" != "0"
check "apple flavor error is actionable" grep -q "Apple flavor requires" "$TEST_ROOT/output"

# ---------------------------------------------------------------------------
# Case 7: scratch area is cleaned before building (no cross-run reuse).
# ---------------------------------------------------------------------------
reset_case
mkdir -p "$TEST_ROOT/scratch/.swift-build-osx-arm64/build/release"
echo "STALE" > "$TEST_ROOT/scratch/.swift-build-osx-arm64/build/release/trackdub-apple-worker"
FAKE_SWIFT_STATUS=0
status=$(run_build "$TEST_ROOT/out")
check "build with pre-existing scratch exits 0" test "$status" = "0"
check "pre-existing scratch binary replaced by fresh build" file_content_is "$WORKER" "FRESH"

# ---------------------------------------------------------------------------
# Case 8: an inherited APPLE_WORKER_DEST must not redirect packaging outside
# TEST_ROOT (regression: the run_build subshell unsets it before every build).
# ---------------------------------------------------------------------------
reset_case
mkdir -p "$TEST_ROOT/elsewhere"
echo "ORIGINAL" > "$TEST_ROOT/elsewhere/redirected-worker"
export APPLE_WORKER_DEST="$TEST_ROOT/elsewhere/redirected-worker"
status=$(run_build "$TEST_ROOT/out")
unset APPLE_WORKER_DEST
check "inherited APPLE_WORKER_DEST does not break the build (exit 0)" test "$status" = "0"
check "worker packaged under TEST_ROOT despite inherited dest" file_content_is "$WORKER" "FRESH"
check "inherited dest file left untouched" file_content_is "$TEST_ROOT/elsewhere/redirected-worker" "ORIGINAL"

echo
echo "passed: $PASS, failed: $FAIL"
[[ "$FAIL" == "0" ]]
