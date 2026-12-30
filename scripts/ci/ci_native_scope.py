#!/usr/bin/env python3
"""Conservative PR validation tiers. Unknown paths and failed diff discovery run full."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ci_path_policy as policy  # noqa: E402

# Primary x64 lanes run every change that portable code could reach; the
# arm64 and macOS lanes below run only for code that names their platform.
PRIMARY = ("windows", "linux")
PLATFORMS = ("windows_arm64", "linux_arm64", "macos")
LANES = PRIMARY + PLATFORMS
RANK = {"skip": 0, "smoke": 1, "full": 2}

# These modules cannot introduce a native provider change on their own.
CLOUD = (
    "src/trackdub.api/", "src/trackdub.cloud/", "src/trackdub.cloud.aws/",
    "src/trackdub.cloudjobadapter/", "tests/trackdub.api.tests/",
    "tests/trackdub.cloud.tests/", "tests/trackdub.cloud.aws.tests/",
    "tests/trackdub.cloudjobadapter.tests/", "tests/trackdub.cloudjobfixture/",
    "deploy/aws/",
)
PURE = (
    "src/trackdub.domain/", "src/trackdub.contracts/", "src/trackdub.licensing/",
    "src/trackdub.analyzers/", "tests/trackdub.domain.tests/",
    "tests/trackdub.licensing.tests/", "tests/trackdub.analyzers.tests/",
)
# Managed code with no native provider of its own. A file here reaches an
# arm64 or macOS lane only when its path or contents name that platform.
PORTABLE = (
    "src/trackdub.application/", "src/trackdub.cli/", "src/trackdub.benchmarks/",
    "src/trackdub.benchmarks.devhost/", "src/trackdub.benchmarks.micro/", "src/trackdub.sdk/",
    "src/trackdub.tools/", "src/dubbench/", "src/dubbench.devhost/", "src/trackdub.afxworker/",
    "tests/trackdub.application.tests/", "tests/trackdub.architecture.tests/",
    "tests/trackdub.benchmarks.tests/", "tests/trackdub.sdk.tests/", "tests/trackdub.testdoubles/",
)
# Built and checked by the Portable Benchmark Kit workflow, not by this one.
KIT_ONLY = (
    "scripts/benchmark-kit/", ".github/actions/build-portable-kit/",
    "dockerfile.benchmark-cpu", "dockerfile.benchmark-cuda",
)
APPLE = (
    "src/trackdub.inference.apple/", "tests/trackdub.inference.apple.tests/",
    "workers/apple/",
)
# Only directories with an explicit platform boundary qualify. Changes to shared
# backend, composition, media, infra or build logic default to all full.
WINDOWS = (
    "src/trackdub.inference.onnx/executionproviders/windows/", "src/trackdub.onnxruntime.dnnl.native/",
)
LINUX = ("src/trackdub.inference.onnx/executionproviders/linux/",)
MAC_NATIVE = ("src/trackdub.inference.onnx/executionproviders/mac/",)
SHARED_NATIVE_CONTRACTS = (
    "src/trackdub.contracts/hardware/", "src/trackdub.contracts/pipeline/",
    "src/trackdub.contracts/modeloptimization/", "src/trackdub.contracts/transcripts/",
    "src/trackdub.contracts/benchmarking/", "src/trackdub.domain/pipeline/",
    "src/trackdub.domain/stageruns/", "src/trackdub.domain/benchmarking/",
)
OPENVINO = (
    "src/trackdub.inference.openvino/", "tests/trackdub.inference.openvino.tests/",
    "tools/native/openvino-worker/",
)


def classify(paths: list[str], event: str, read: policy.Reader = policy.read_repo_text) -> dict[str, str]:
    if event != "pull_request" or not paths:
        return dict.fromkeys(LANES, "full")
    result = dict.fromkeys(LANES, "skip")

    def upgrade(lane: str, tier: str) -> None:
        if RANK[tier] > RANK[result[lane]]:
            result[lane] = tier

    def primary() -> None:
        for lane in PRIMARY:
            upgrade(lane, "full")

    def where_named(raw: str, tier: str) -> None:
        for lane, platform in (("windows_arm64", "windows"), ("linux_arm64", "linux"), ("macos", "macos")):
            if policy.mentions(raw, platform, read):
                upgrade(lane, tier)

    for raw in paths:
        path = policy.normalize(raw)
        if path == ".github/workflows/ci.yml":
            return dict.fromkeys(LANES, "full")
        path_kind = policy.kind(path)
        if path_kind == "neutral" or path.startswith(KIT_ONLY):
            continue
        if path_kind == "baseline":
            primary()
            continue
        # Shared portable contracts/domain get native smoke runs, not a duplicate
        # entire suite. Project/config/dependency changes always run full.
        if path.endswith((".csproj", ".props", ".targets", "packages.lock.json")):
            return dict.fromkeys(LANES, "full")
        if path.startswith(CLOUD):
            # Cloud modules and AWS helpers ship on Linux; build-linux runs their tests.
            upgrade("linux", "full")
        elif path.startswith(SHARED_NATIVE_CONTRACTS):
            return dict.fromkeys(LANES, "full")
        elif path.startswith(PURE):
            primary()
            where_named(raw, "smoke")
        elif path.startswith(PORTABLE):
            primary()
            where_named(raw, "full")
        elif path.startswith(APPLE):
            upgrade("macos", "full")
        elif path.startswith(MAC_NATIVE):
            # ExecutionProviders/Mac also compiles into the Windows-only TFM, which only the
            # Windows lanes build; smoke is enough to compile it there.
            upgrade("macos", "full")
            upgrade("windows", "smoke")
        elif path.startswith(WINDOWS) or path == "src/trackdub.inference.onnx/windowsml/windowsmlexecutionproviderbootstrapper.windows.cs":
            upgrade("windows", "full")
            upgrade("windows_arm64", "full")
        elif path.startswith(LINUX):
            upgrade("linux", "full")
            upgrade("linux_arm64", "full")
            # ExecutionProviders/Linux also compiles into the Windows-only TFM.
            upgrade("windows", "smoke")
        elif path.startswith(OPENVINO):
            primary()
            upgrade("windows_arm64", "full")
            upgrade("linux_arm64", "full")
            upgrade("macos", "smoke")
        else:
            return dict.fromkeys(LANES, "full")
    return result


def changed_paths(base: str) -> list[str]:
    # Compare the checked-out PR merge tree against its merge base; include deleted
    # paths and both sides of renames. A failed diff is never a skipped lane.
    if len(base) != 40 or any(c not in "0123456789abcdefABCDEF" for c in base) or set(base) == {"0"}:
        return []
    result = subprocess.run(
        ["git", "diff", "--name-only", "-z", "--no-renames", f"{base}...HEAD", "--"],
        check=True, stdout=subprocess.PIPE,
    )
    return [os.fsdecode(path) for path in result.stdout.split(b"\0") if path]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--event", required=True)
    parser.add_argument("--base", default="")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        paths = changed_paths(args.base) if args.event == "pull_request" else []
    except (OSError, subprocess.CalledProcessError) as error:
        print(f"Cannot determine changed paths; running full validation: {error}")
        paths = []
    tiers = classify(paths, args.event)
    print(f"Native CI tiers for {len(paths)} changed paths: {tiers}")
    with args.output.open("a", encoding="utf-8") as output:
        for lane, tier in tiers.items():
            output.write(f"{lane}={tier}\n")


if __name__ == "__main__":
    main()
