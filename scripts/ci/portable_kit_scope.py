"""Select portable-kit CI lanes from changed files; fail closed on unknown input."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ci_path_policy as policy  # noqa: E402

WINDOWS = frozenset(("win_x64", "win_arm64", "win_x64_winml", "win_arm64_winml", "win_x64_cuda"))
LINUX = frozenset(("linux_x64", "linux_arm64", "linux_x64_cuda"))
MAC = frozenset(("osx_arm64",))
DOCKER = frozenset(("docker_cpu", "docker_cuda"))
ARCHIVES = WINDOWS | LINUX | MAC
ALL = ARCHIVES | DOCKER
CUDA = frozenset(("win_x64_cuda", "linux_x64_cuda", "docker_cuda"))
# One Windows and one Linux archive prove a portable managed change; the other
# lanes build only when the file names their platform.
PRIMARY = frozenset(("win_x64", "linux_x64"))
NAMED_LANES = (("windows", WINDOWS), ("linux", LINUX | DOCKER), ("macos", MAC), ("cuda", CUDA))
# Projects the kit host references that carry no native provider of their own.
PORTABLE = (
    "src/Trackdub.Application/", "src/Trackdub.Benchmarks/", "src/Trackdub.Benchmarks.DevHost/",
    "src/Trackdub.Domain/", "src/Trackdub.Contracts/", "src/Trackdub.Licensing/",
    "src/Trackdub.AfxWorker/", "src/Trackdub.Analyzers/",
)
SHARED_NATIVE_CONTRACTS = (
    "src/Trackdub.Contracts/Hardware/", "src/Trackdub.Contracts/Pipeline/",
    "src/Trackdub.Contracts/ModelOptimization/", "src/Trackdub.Contracts/Transcripts/",
    "src/Trackdub.Contracts/Benchmarking/", "src/Trackdub.Domain/Pipeline/",
    "src/Trackdub.Domain/StageRuns/", "src/Trackdub.Domain/Benchmarking/",
)


def classify_path(path: str, read: policy.Reader = policy.read_repo_text) -> frozenset[str]:
    # Native-only source boundaries; project files/locks and cross-platform
    # inference glue deliberately fall through to ALL.
    if path.startswith("workers/apple/") or path == "scripts/benchmark-kit/build-apple-worker.sh":
        return MAC
    if path.startswith("src/Trackdub.Inference.Apple/") and path.endswith(".cs"):
        return MAC
    if path.startswith("src/Trackdub.Inference.Onnx/ExecutionProviders/Windows/") and path.endswith(".cs"):
        return WINDOWS
    if path == "src/Trackdub.Inference.Onnx/WindowsMl/WindowsMlExecutionProviderBootstrapper.Windows.cs":
        return WINDOWS
    if path.startswith("src/Trackdub.Inference.Onnx/ExecutionProviders/Linux/") and path.endswith(".cs"):
        return LINUX | DOCKER
    if path in ("Dockerfile.benchmark-cpu", "Dockerfile.benchmark-cpu.dockerignore"):
        return frozenset(("docker_cpu",))
    if path in ("Dockerfile.benchmark-cuda", "Dockerfile.benchmark-cuda.dockerignore"):
        return frozenset(("docker_cuda",))
    if path == "scripts/benchmark-kit/build-portable-kit.ps1":
        return WINDOWS
    if path == "scripts/benchmark-kit/build-portable-kit.sh":
        return LINUX | MAC
    if path.startswith("scripts/benchmark-kit/"):
        # Bootstrap/evidence scripts are copied to each portable archive.
        return ARCHIVES
    # API, cloud, CLI, SDK and desktop modules are not referenced by the benchmark-kit host.
    if path.startswith(("src/Trackdub.Api/", "src/Trackdub.Cloud/", "src/Trackdub.Cloud.Aws/",
                        "src/Trackdub.CloudJobAdapter/", "deploy/aws/", "src/Trackdub.Cli/",
                        "src/Trackdub.Sdk/", "src/Trackdub.Tools/", "src/Trackdub.Benchmarks.Micro/",
                        "src/DubBench/", "src/DubBench.DevHost/")):
        return frozenset()
    if path.startswith("docs/") or (
        path.startswith("tests/") and not path.casefold().startswith("tests/fixtures/")
    ):
        return frozenset()
    if path in ("AGENTS.md", "CLAUDE.md", "README.md", "CONTRIBUTING.md"):
        return frozenset()
    if path.startswith(".github/workflows/"):
        return ALL if path == ".github/workflows/portable-benchmark-kit.yml" else frozenset()
    if policy.kind(policy.normalize(path)) == "neutral":
        return frozenset()
    if path.startswith(PORTABLE) and path.endswith(".cs") and not path.startswith(SHARED_NATIVE_CONTRACTS):
        lanes = PRIMARY
        for platform, named in NAMED_LANES:
            if policy.mentions(path, platform, read):
                lanes |= named
        return lanes
    # Shared inference code, catalog data, dependencies, build configuration,
    # fixtures, unknown/new paths and the workflow/classifier itself: full matrix.
    return ALL


def select(paths: list[str] | None, event: str,
           read: policy.Reader = policy.read_repo_text) -> frozenset[str]:
    if event != "pull_request" or not paths:
        return ALL
    return frozenset().union(*(classify_path(path, read) for path in paths))


def changed_paths(base: str) -> list[str] | None:
    """Diff merge base to checked out PR; include both sides of renames."""
    if not base or not all(c in "0123456789abcdefABCDEF" for c in base) or len(base) != 40:
        return None
    try:
        result = subprocess.run(
            ["git", "diff", "--no-renames", "--name-only", "-z", base + "...HEAD", "--"],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        return [path.decode("utf-8") for path in result.stdout.split(b"\0") if path]
    except (subprocess.CalledProcessError, OSError, UnicodeDecodeError) as exc:
        print(f"Could not classify PR diff; selecting all kit lanes ({type(exc).__name__}).")
        return None


def main() -> None:
    event = os.environ.get("GITHUB_EVENT_NAME", "")
    paths = changed_paths(os.environ.get("PR_BASE_SHA", "")) if event == "pull_request" else None
    selected = select(paths, event)
    print("Selected kit lanes: " + (", ".join(sorted(selected)) or "none"))
    with Path(os.environ["GITHUB_OUTPUT"]).open("a", encoding="utf-8") as output:
        for lane in sorted(ALL):
            print(f"{lane}={'true' if lane in selected else 'false'}", file=output)


if __name__ == "__main__":
    main()
