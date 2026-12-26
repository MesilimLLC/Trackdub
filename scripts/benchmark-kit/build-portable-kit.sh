#!/usr/bin/env bash
set -euo pipefail

RUNTIME="${1:-linux-x64}"
OUTPUT_ROOT="${2:-dist/benchmark-kit}"
CONFIGURATION="${3:-Release}"
VERSION="${4:-}"
FLAVOR="${5:-cpu}"

if [[ "$FLAVOR" != "cpu" && "$FLAVOR" != "cuda" ]]; then
  echo "ERROR: Unsupported flavor '${FLAVOR}' (expected cpu or cuda)." >&2
  exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
PROJECT="$REPO_ROOT/src/Trackdub.Benchmarks.DevHost/Trackdub.Benchmarks.DevHost.csproj"
PACKAGES_PROPS="$REPO_ROOT/Directory.Packages.props"
MANIFEST_SRC="$REPO_ROOT/src/Trackdub.Inference/Runtime/ModelManifest/bundled-models.manifest.json"
FIXTURE_SRC="$REPO_ROOT/tests/Fixtures/cloud-poc/source.wav"

GIT_REV="$(git -C "$REPO_ROOT" rev-parse HEAD 2>/dev/null || echo unknown)"
SHORT_SHA="${GIT_REV:0:8}"
if [[ -z "$VERSION" ]]; then
  VERSION="$(date -u +%Y%m%d)-${SHORT_SHA}"
fi
DOTNET_SDK="$(dotnet --version)"
ORT_VERSION="$(sed -n 's|.*<OnnxRuntimeVersion>\([^<]*\)</OnnxRuntimeVersion>.*|\1|p' "$PACKAGES_PROPS")"
GENAI_VERSION="$(sed -n 's/.*Include="Microsoft.ML.OnnxRuntimeGenAI" Version="\([^"]*\)".*/\1/p' "$PACKAGES_PROPS")"
GENAI_CUDA_VERSION="$(sed -n 's|.*<OnnxRuntimeGenAiCudaVersion>\([^<]*\)</OnnxRuntimeGenAiCudaVersion>.*|\1|p' "$PACKAGES_PROPS")"
NUGET_ROOT="$(dotnet nuget locals global-packages --list | sed 's/^global-packages:[[:space:]]*//')"

# Step 1: Strictly validate dependencies against tracked packages.lock.json files BEFORE publishing.
echo "Validating dependencies with locked-mode restore..."
dotnet restore "$PROJECT" --locked-mode -m:1

RELEASES_DIR="$REPO_ROOT/$OUTPUT_ROOT/releases"
mkdir -p "$RELEASES_DIR"

publish_kit() {
  local rid="$1"
  local flavor_suffix=""
  if [[ "$FLAVOR" != "cpu" ]]; then
    flavor_suffix="-${FLAVOR}"
  fi
  local out_dir="$REPO_ROOT/$OUTPUT_ROOT/${rid}${flavor_suffix}"
  rm -rf "$out_dir"
  mkdir -p "$out_dir"

  echo "Publishing portable ${FLAVOR} benchmark kit v${VERSION} for ${rid} (${CONFIGURATION})..."
  dotnet publish "$PROJECT" \
    --configuration "$CONFIGURATION" \
    --framework net11.0 \
    --runtime "$rid" \
    --self-contained true \
    --output "$out_dir" \
    -m:1 \
    /p:NuGetLockFilePath="obj/packages.${rid}${flavor_suffix}.lock.json" \
    /p:PublishTrimmed=false \
    /p:PublishReadyToRun=false \
    /p:DebugType=None \
    /p:DebugSymbols=false

  if [[ "$FLAVOR" == "cuda" ]]; then
    if [[ "$rid" != "linux-x64" ]]; then
      echo "ERROR: Linux CUDA kit flavor currently supports linux-x64 only (got ${rid})." >&2
      exit 1
    fi
    [[ -n "$GENAI_CUDA_VERSION" ]] || { echo "ERROR: Could not parse OnnxRuntimeGenAiCudaVersion from $PACKAGES_PROPS" >&2; exit 1; }
    local gpu_dir="$NUGET_ROOT/microsoft.ml.onnxruntime.gpu.linux/${ORT_VERSION}/runtimes/${rid}/native"
    local genai_cuda_dir="$NUGET_ROOT/microsoft.ml.onnxruntimegenai.cuda/${GENAI_CUDA_VERSION}/runtimes/${rid}/native"
    local genai_cpu_dir="$NUGET_ROOT/microsoft.ml.onnxruntimegenai/${GENAI_VERSION}/runtimes/${rid}/native"
    for f in libonnxruntime.so libonnxruntime_providers_cuda.so libonnxruntime_providers_shared.so; do
      [[ -f "$gpu_dir/$f" ]] || { echo "ERROR: Missing CUDA ORT native lib: $gpu_dir/$f" >&2; exit 1; }
      cp "$gpu_dir/$f" "$out_dir/$f"
    done
    if [[ -f "$genai_cuda_dir/libonnxruntime-genai.so" ]]; then
      cp "$genai_cuda_dir/libonnxruntime-genai.so" "$out_dir/libonnxruntime-genai.so"
    elif [[ -f "$genai_cpu_dir/libonnxruntime-genai.so" ]]; then
      cp "$genai_cpu_dir/libonnxruntime-genai.so" "$out_dir/libonnxruntime-genai.so"
    else
      echo "ERROR: Missing libonnxruntime-genai.so" >&2
      exit 1
    fi
    if [[ -f "$genai_cuda_dir/libonnxruntime-genai-cuda.so" ]]; then
      cp "$genai_cuda_dir/libonnxruntime-genai-cuda.so" "$out_dir/libonnxruntime-genai-cuda.so"
    fi
    rm -f "$out_dir"/*.lib "$out_dir"/*.dylib \
          "$out_dir/onnxruntime.dll" "$out_dir/onnxruntime-genai.dll" "$out_dir/onnxruntime_providers_shared.dll"
  elif [[ "$rid" == linux-* ]]; then
    local genai_lib="$NUGET_ROOT/microsoft.ml.onnxruntimegenai/${GENAI_VERSION}/runtimes/${rid}/native/libonnxruntime-genai.so"
    local ort_lib="$NUGET_ROOT/microsoft.ml.onnxruntime/${ORT_VERSION}/runtimes/${rid}/native/libonnxruntime.so"
    [[ -f "$genai_lib" ]] || { echo "ERROR: Missing GenAI native lib: $genai_lib" >&2; exit 1; }
    [[ -f "$ort_lib" ]] || { echo "ERROR: Missing CPU ORT native lib: $ort_lib" >&2; exit 1; }
    cp "$genai_lib" "$out_dir/libonnxruntime-genai.so"
    cp "$ort_lib" "$out_dir/libonnxruntime.so"
    rm -f "$out_dir"/*providers_cuda* "$out_dir"/*providers_tensorrt* "$out_dir"/*genai-cuda* \
          "$out_dir"/*.lib "$out_dir"/*.dylib \
          "$out_dir/onnxruntime.dll" "$out_dir/onnxruntime-genai.dll" "$out_dir/onnxruntime_providers_shared.dll"
  elif [[ "$rid" == osx-* ]]; then
    local genai_lib="$NUGET_ROOT/microsoft.ml.onnxruntimegenai/${GENAI_VERSION}/runtimes/${rid}/native/libonnxruntime-genai.dylib"
    local ort_lib="$NUGET_ROOT/microsoft.ml.onnxruntime/${ORT_VERSION}/runtimes/${rid}/native/libonnxruntime.dylib"
    [[ -f "$genai_lib" ]] || { echo "ERROR: Missing GenAI native lib: $genai_lib" >&2; exit 1; }
    [[ -f "$ort_lib" ]] || { echo "ERROR: Missing CPU ORT native lib: $ort_lib" >&2; exit 1; }
    cp "$genai_lib" "$out_dir/libonnxruntime-genai.dylib"
    cp "$ort_lib" "$out_dir/libonnxruntime.dylib"
    rm -f "$out_dir"/*providers_cuda* "$out_dir"/*providers_tensorrt* "$out_dir"/*genai-cuda* \
          "$out_dir"/*.lib "$out_dir"/*.so \
          "$out_dir/onnxruntime.dll" "$out_dir/onnxruntime-genai.dll" "$out_dir/onnxruntime_providers_shared.dll"
  elif [[ "$rid" == win-* ]]; then
    local genai_lib="$NUGET_ROOT/microsoft.ml.onnxruntimegenai/${GENAI_VERSION}/runtimes/${rid}/native/onnxruntime-genai.dll"
    local ort_lib="$NUGET_ROOT/microsoft.ml.onnxruntime/${ORT_VERSION}/runtimes/${rid}/native/onnxruntime.dll"
    [[ -f "$genai_lib" ]] && cp "$genai_lib" "$out_dir/onnxruntime-genai.dll"
    [[ -f "$ort_lib" ]] && cp "$ort_lib" "$out_dir/onnxruntime.dll"
    rm -f "$out_dir"/*providers_cuda* "$out_dir"/*providers_tensorrt* "$out_dir"/*genai-cuda* \
          "$out_dir"/*.lib "$out_dir"/*.so "$out_dir"/*.dylib
  fi

  mkdir -p "$out_dir/Runtime/ModelManifest" "$out_dir/fixtures"
  cp "$MANIFEST_SRC" "$out_dir/Runtime/ModelManifest/bundled-models.manifest.json"
  cp "$FIXTURE_SRC" "$out_dir/fixtures/source.wav"
  cat > "$out_dir/fixtures/eval-manifest.json" <<'EOF'
{
  "evalSetId": "cloud-poc-en-v1",
  "fixtures": [
    {
      "id": "clip-1",
      "audioPath": "source.wav",
      "sha256": "16352ac5560f521531351ab44febc794b9f937e73b10725b0306cf5c6addf5a7",
      "referenceTranscript": "The train leaves at noon. Please bring the blue bag. We will meet near the station.",
      "referenceTranslation": "El tren sale al mediodía. Por favor, trae la bolsa azul. Nos reuniremos cerca de la estación.",
      "targetLanguage": "es",
      "results": []
    }
  ]
}
EOF

  cp "$SCRIPT_DIR/run-cpu-asr-benchmark.sh" "$SCRIPT_DIR/run-cpu-asr-benchmark.ps1" \
     "$SCRIPT_DIR/upload-evidence-run.sh" "$SCRIPT_DIR/upload-evidence-run.ps1" \
     "$SCRIPT_DIR/rebuild-matrix-from-storage.sh" "$SCRIPT_DIR/rebuild-matrix-from-storage.ps1" \
     "$out_dir/"
  chmod +x "$out_dir/run-cpu-asr-benchmark.sh" "$out_dir/upload-evidence-run.sh" "$out_dir/rebuild-matrix-from-storage.sh"

  cat > "$out_dir/build-metadata.json" <<EOF
{
  "version": "${VERSION}",
  "gitRevision": "${GIT_REV}",
  "rid": "${rid}",
  "flavor": "${FLAVOR}",
  "configuration": "${CONFIGURATION}",
  "dotnetSdkVersion": "${DOTNET_SDK}",
  "onnxRuntimeVersion": "${ORT_VERSION}",
  "onnxRuntimeGenAiVersion": "${GENAI_VERSION}",
  "builtAtUtc": "$(date -u +%Y-%m-%dT%H:%M:%SZ)"
}
EOF
  cp "$out_dir/build-metadata.json" "$RELEASES_DIR/trackdub-benchmark-kit-${VERSION}-${rid}${flavor_suffix}.metadata.json"

  local archive_path="$RELEASES_DIR/trackdub-benchmark-kit-${VERSION}-${rid}${flavor_suffix}.tar.gz"
  rm -f "$archive_path"
  tar -czf "$archive_path" -C "$out_dir" .
  echo "Kit ready: $out_dir -> $archive_path"
}

case "$RUNTIME" in
  both) publish_kit "linux-x64"; publish_kit "win-x64" ;;
  all)  publish_kit "linux-x64"; publish_kit "linux-arm64"; publish_kit "win-x64"; publish_kit "win-arm64"; publish_kit "osx-arm64" ;;
  *)    publish_kit "$RUNTIME" ;;
esac

(
  cd "$RELEASES_DIR"
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum -- * | grep -v 'SHA256SUMS.txt$' > SHA256SUMS.txt
  else
    shasum -a 256 -- * | grep -v 'SHA256SUMS.txt$' > SHA256SUMS.txt
  fi
)
echo "Checksums written: $RELEASES_DIR/SHA256SUMS.txt"
