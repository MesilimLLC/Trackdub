#!/usr/bin/env python3
"""Conservative PR validation tiers. Unknown paths and failed diff discovery run full."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess

PLATFORMS = ("windows_arm64", "linux_arm64", "macos")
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
APPLE = (
    "src/trackdub.inference.apple/", "tests/trackdub.inference.apple.tests/",
    "workers/apple/",
)
# Only directories with an explicit platform boundary qualify. Changes to shared
# backend, composition, SDK, media, infra or build logic default to all full.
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


def classify(paths: list[str], event: str) -> dict[str, str]:
    if event != "pull_request" or not paths:
        return dict.fromkeys(PLATFORMS, "full")
    result = dict.fromkeys(PLATFORMS, "skip")

    def upgrade(platform: str, tier: str) -> None:
        if RANK[tier] > RANK[result[platform]]:
            result[platform] = tier

    for raw in paths:
        path = raw.replace("\\", "/").lower()
        if path.endswith(".md") or path.startswith("docs/"):
            continue
        # Shared portable contracts/domain get native smoke runs, not a duplicate
        # entire suite. Project/config/dependency changes always run full.
        if path.endswith((".csproj", ".props", ".targets", "packages.lock.json")):
            return dict.fromkeys(PLATFORMS, "full")
        if path.startswith(CLOUD):
            continue
        if path.startswith(SHARED_NATIVE_CONTRACTS):
            return dict.fromkeys(PLATFORMS, "full")
        if path.startswith(PURE):
            for platform in PLATFORMS:
                upgrade(platform, "smoke")
        elif path.startswith(APPLE + MAC_NATIVE):
            upgrade("macos", "full")
        elif path.startswith(WINDOWS) or path == "src/trackdub.inference.onnx/windowsml/windowsmlexecutionproviderbootstrapper.windows.cs":
            upgrade("windows_arm64", "full")
        elif path.startswith(LINUX):
            upgrade("linux_arm64", "full")
        elif path.startswith(OPENVINO):
            upgrade("windows_arm64", "full")
            upgrade("linux_arm64", "full")
            upgrade("macos", "smoke")
        else:
            return dict.fromkeys(PLATFORMS, "full")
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
        for platform, tier in tiers.items():
            output.write(f"{platform}={tier}\n")


if __name__ == "__main__":
    main()
