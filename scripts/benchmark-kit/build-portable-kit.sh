#!/usr/bin/env bash
set -euo pipefail

RUNTIME="${1:-linux-x64}"
OUTPUT_ROOT="${2:-dist/benchmark-kit}"
CONFIGURATION="${3:-Release}"
VERSION="${4:-}"
FLAVOR="${5:-cpu}"

if [[ "$FLAVOR" != "cpu" && "$FLAVOR" != "cuda" && "$FLAVOR" != "apple" ]]; then
  echo "ERROR: Unsupported flavor '${FLAVOR}' (expected cpu, cuda, or apple)." >&2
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
  rm -rf "${out_dir:?...}"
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

    # Stage self-contained espeak-ng runtime for Kokoro TTS on macOS (zero Homebrew path dependency at runtime).
    local espeak_dest="$out_dir/runtimes/${rid}/native/espeak-ng"
    if [[ -n "${ESPEAK_NG_BUNDLE_DIR:-}" && -d "${ESPEAK_NG_BUNDLE_DIR}" ]]; then
      mkdir -p "$espeak_dest"
      cp -R "${ESPEAK_NG_BUNDLE_DIR}/." "$espeak_dest/"
      chmod +x "$espeak_dest/espeak-ng" 2>/dev/null || true
    elif [[ "$(uname -s)" == "Darwin" ]] && { { [[ "$rid" == "osx-arm64" && "$(uname -m)" == "arm64" ]]; } || { [[ "$rid" == "osx-x64" && "$(uname -m)" == "x86_64" ]]; }; } && command -v espeak-ng >/dev/null 2>&1; then
      local espeak_bin espeak_prefix espeak_data=""
      espeak_bin="$(command -v espeak-ng)"
      if command -v brew >/dev/null 2>&1 && brew --prefix espeak-ng >/dev/null 2>&1; then
        espeak_prefix="$(brew --prefix espeak-ng)"
      else
        espeak_prefix="$(cd "$(dirname "$espeak_bin")/.." && pwd)"
      fi
      if [[ -d "$espeak_prefix/share/espeak-ng-data" ]]; then
        espeak_data="$espeak_prefix/share/espeak-ng-data"
      elif [[ -d "$espeak_prefix/espeak-ng-data" ]]; then
        espeak_data="$espeak_prefix/espeak-ng-data"
      fi
      if [[ -z "$espeak_data" ]]; then
        echo "ERROR: espeak-ng binary found at '$espeak_bin' but espeak-ng-data was not found under '$espeak_prefix'." >&2
        exit 1
      fi
      mkdir -p "$espeak_dest"
      cp "$espeak_bin" "$espeak_dest/espeak-ng"
      chmod 755 "$espeak_dest/espeak-ng"
      cp -R "$espeak_data" "$espeak_dest/espeak-ng-data"
      if [[ -d "$espeak_prefix/lib" ]]; then
        for dylib in "$espeak_prefix/lib"/libespeak-ng*.dylib; do
          [[ -f "$dylib" ]] || continue
          local dname
          dname="$(basename "$dylib")"
          cp -L "$dylib" "$espeak_dest/$dname"
          chmod 755 "$espeak_dest/$dname"
          if command -v install_name_tool >/dev/null 2>&1; then
            install_name_tool -id "@loader_path/$dname" "$espeak_dest/$dname"
            install_name_tool -change "$dylib" "@loader_path/$dname" "$espeak_dest/espeak-ng"
            local real_dylib
            real_dylib="$(python3 -c 'import os,sys; print(os.path.realpath(sys.argv[1]))' "$dylib" 2>/dev/null || true)"
            if [[ -n "$real_dylib" && "$real_dylib" != "$dylib" ]]; then
              install_name_tool -change "$real_dylib" "@loader_path/$dname" "$espeak_dest/espeak-ng"
            fi
          fi
        done
      fi
      if command -v otool >/dev/null 2>&1 && command -v install_name_tool >/dev/null 2>&1; then
        # Fixed-point relocation pass: inspect espeak-ng and every copied dylib so
        # transitive Homebrew dependencies (e.g., pcaudiolib) are copied and rewritten.
        local copied_new=1
        while [[ "$copied_new" -eq 1 ]]; do
          copied_new=0
          local macho_files=("$espeak_dest/espeak-ng")
          for dylib in "$espeak_dest"/*.dylib; do
            [[ -f "$dylib" ]] && macho_files+=("$dylib")
          done
          for macho in "${macho_files[@]}"; do
            while IFS= read -r dep; do
              [[ -n "$dep" ]] || continue
              if [[ "$dep" == *"/opt/homebrew/"* || "$dep" == *"/usr/local/opt/"* || "$dep" == *"/usr/local/Cellar/"* ]]; then
                local dep_name
                dep_name="$(basename "$dep")"
                if [[ -f "$dep" && ! -f "$espeak_dest/$dep_name" ]]; then
                  cp -L "$dep" "$espeak_dest/$dep_name"
                  chmod 755 "$espeak_dest/$dep_name"
                  install_name_tool -id "@loader_path/$dep_name" "$espeak_dest/$dep_name"
                  copied_new=1
                fi
                if [[ -f "$espeak_dest/$dep_name" ]]; then
                  install_name_tool -change "$dep" "@loader_path/$dep_name" "$macho"
                  local real_dep
                  real_dep="$(python3 -c 'import os,sys; print(os.path.realpath(sys.argv[1]))' "$dep" 2>/dev/null || true)"
                  if [[ -n "$real_dep" && "$real_dep" != "$dep" ]]; then
                    install_name_tool -change "$real_dep" "@loader_path/$dep_name" "$macho"
                  fi
                fi
              fi
            done < <(otool -L "$macho" | awk 'NR>1 {print $1}')
          done
        done
      fi
      if command -v codesign >/dev/null 2>&1; then
        # Ad-hoc re-sign after install_name_tool modifies Mach-O load commands;
        # Apple Silicon terminates unsigned or invalidated binaries with SIGKILL.
        for dylib in "$espeak_dest"/*.dylib; do
          [[ -f "$dylib" ]] && codesign --force --sign - "$dylib"
        done
        codesign --force --sign - "$espeak_dest/espeak-ng"
      fi
      if [[ "$(uname -s)" == "Darwin" ]]; then
        ESPEAK_DATA_PATH="$espeak_dest/espeak-ng-data" "$espeak_dest/espeak-ng" --version >/dev/null
      fi
    else
      echo "Note: skipping host espeak-ng auto-discovery when cross-building ${rid} on $(uname -s)/$(uname -m); set ESPEAK_NG_BUNDLE_DIR to bundle a target-compatible macOS espeak-ng."
    fi

    # Stage native Apple Swift worker (trackdub-apple-worker) alongside eSpeak-NG when building on matching Darwin host.
    local apple_worker_src="$REPO_ROOT/workers/apple"
    local apple_worker_dest="$out_dir/runtimes/${rid}/native/trackdub-apple-worker"
    if [[ -n "${APPLE_WORKER_BIN:-}" && -f "${APPLE_WORKER_BIN}" ]]; then
      mkdir -p "$(dirname "$apple_worker_dest")"
      cp "${APPLE_WORKER_BIN}" "$apple_worker_dest"
      chmod 755 "$apple_worker_dest"
      if command -v codesign >/dev/null 2>&1; then
        codesign --force --sign - "$apple_worker_dest"
      fi
    elif [[ -f "$apple_worker_src/Package.swift" ]] && [[ "$(uname -s)" == "Darwin" ]] && { { [[ "$rid" == "osx-arm64" && "$(uname -m)" == "arm64" ]]; } || { [[ "$rid" == "osx-x64" && "$(uname -m)" == "x86_64" ]]; }; } && command -v swift >/dev/null 2>&1; then
      echo "Building native Apple worker (trackdub-apple-worker) for ${rid}..."
      local swift_scratch="$REPO_ROOT/$OUTPUT_ROOT/.swift-build-${rid}"
      local swift_pkg_stage="$swift_scratch/package"
      rm -rf "${swift_pkg_stage:?...}"
      mkdir -p "$swift_pkg_stage"
      cp -R "$apple_worker_src/." "$swift_pkg_stage/"
      local apple_native_dir
      apple_native_dir="$(dirname "$apple_worker_dest")"
      mkdir -p "$apple_native_dir"
      local built_worker=""
      local built_products_dir=""
      if command -v xcodebuild >/dev/null 2>&1 && xcodebuild -version >/dev/null 2>&1; then
        echo "Building trackdub-apple-worker and MLX Metal shaders via xcodebuild..."
        (
          cd "$swift_pkg_stage"
          xcodebuild build \
            -scheme trackdub-apple-worker \
            -destination 'platform=OS X' \
            -configuration Release \
            -derivedDataPath "$swift_scratch/derived" \
            CODE_SIGNING_ALLOWED=NO >/dev/null
        ) || true
        if [[ -f "$swift_scratch/derived/Build/Products/Release/trackdub-apple-worker" ]]; then
          built_worker="$swift_scratch/derived/Build/Products/Release/trackdub-apple-worker"
          built_products_dir="$swift_scratch/derived/Build/Products/Release"
        fi
      fi
      if [[ -z "$built_worker" ]]; then
        swift build --package-path "$swift_pkg_stage" --scratch-path "$swift_scratch/build" -c release
        built_worker="$swift_scratch/build/release/trackdub-apple-worker"
        built_products_dir="$swift_scratch/build/release"
      fi
      [[ -f "$built_worker" ]] || { echo "ERROR: Expected built Apple worker at $built_worker" >&2; exit 1; }
      cp "$built_worker" "$apple_worker_dest"
      chmod 755 "$apple_worker_dest"
      if [[ -n "$built_products_dir" ]]; then
        for bundle_dir in "$built_products_dir"/*.bundle; do
          [[ -d "$bundle_dir" ]] || continue
          rm -rf "${apple_native_dir:?...}/$(basename "$bundle_dir")"
          cp -R "$bundle_dir" "$apple_native_dir/"
        done
        local built_metallib=""
        if [[ -f "$built_products_dir/mlx-swift_Cmlx.bundle/Contents/Resources/default.metallib" ]]; then
          built_metallib="$built_products_dir/mlx-swift_Cmlx.bundle/Contents/Resources/default.metallib"
        elif [[ -f "$built_products_dir/default.metallib" ]]; then
          built_metallib="$built_products_dir/default.metallib"
        elif [[ -n "${MLX_METALLIB:-}" && -f "${MLX_METALLIB}" ]]; then
          built_metallib="${MLX_METALLIB}"
        fi
        if [[ -n "$built_metallib" ]]; then
          cp "$built_metallib" "$apple_native_dir/mlx.metallib"
        fi
      fi
      if command -v codesign >/dev/null 2>&1; then
        codesign --force --sign - "$apple_worker_dest"
      fi
    elif [[ "$FLAVOR" == "apple" ]]; then
      echo "ERROR: Apple flavor requires a matching Darwin host with swift or APPLE_WORKER_BIN set." >&2
      exit 1
    fi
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

  local apple_worker_bundled="false"
  if [[ -x "$out_dir/runtimes/${rid}/native/trackdub-apple-worker" ]]; then
    apple_worker_bundled="true"
  fi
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
  "appleWorkerBundled": ${apple_worker_bundled},
  "appleWorkerProtocolVersion": "1.0",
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
