#!/usr/bin/env python3
"""Run CI tests in isolated module groups without losing solution coverage."""
from __future__ import annotations

import argparse
import os
import re
from pathlib import Path
import subprocess
import shutil
import sys
import tempfile
import time

# Only reviewed CPU-only modules may overlap. Everything else (including newly
# added modules) remains serial: model caches, GPU providers, subprocesses,
# media and timing tests must never overlap another test group.
PARALLEL = {
    "Trackdub.Analyzers.Tests", "Trackdub.Architecture.Tests",
    "Trackdub.Domain.Tests", "Trackdub.Licensing.Tests",
}
SMOKE = {
    "windows_arm64": [
        # These assemblies actually build the Windows TFM in the solution.
        # Inference.Tests currently inherits a single portable TargetFramework,
        # despite declaring TargetFrameworks, so its Windows-only classes have
        # no executable after a normal solution build.
        ("Trackdub.Inference.Onnx.Tests", "*WindowsMlEnsureReadyProgressTests"),
        ("Trackdub.Composition.Tests", "*WindowsProcessGpuMemoryReaderTests"),
        ("Trackdub.Inference.Tests", "*DeviceEnumeratorPropertyTests"),
    ],
    "linux_arm64": [
        ("Trackdub.Inference.Tests", "*LinuxDeviceEnumeratorTests"),
        ("Trackdub.Inference.Tests", "*LinuxExecutionProviderBootstrapperTests"),
    ],
    "macos": [
        ("Trackdub.Inference.Tests", "*MacDeviceEnumeratorTests"),
        ("Trackdub.Inference.Tests", "*MacExecutionProviderBootstrapperTests"),
    ],
}
COMMON_SMOKE = [
    ("Trackdub.Composition.Tests", "*ResourceTelemetryRegistrationTests"),
    ("Trackdub.Inference.Tests", "*ModelManifestLoaderTests"),
]


def solution_projects(source: Path) -> list[str]:
    """Ask the pinned .NET SDK to parse the solution; do not parse PR XML in Python."""
    result = subprocess.run(
        ["dotnet", "sln", str(source), "list"],
        check=True, capture_output=True, text=True,
        env={**os.environ, "DOTNET_CLI_UI_LANGUAGE": "en"},
    )
    lines = result.stdout.strip().splitlines()
    if len(lines) < 3 or lines[0].strip() != "Project(s)" or set(lines[1].strip()) != {"-"}:
        raise ValueError(f"Unexpected dotnet sln list output for {source}")
    projects = [line.strip().replace("\\", "/") for line in lines[2:] if line.strip()]
    if not projects or len(projects) != len(set(projects)):
        raise ValueError(f"Missing or duplicate solution projects in {source}")
    root = source.resolve().parent
    for project in projects:
        candidate = (root / project).resolve()
        if (project.startswith("-") or Path(project).is_absolute()
                or not candidate.is_relative_to(root) or not candidate.is_file()):
            raise ValueError(f"Unsafe or missing solution project: {project}")
    return projects


def project_groups(projects: list[str]) -> tuple[list[str], list[str]]:
    safe = [p for p in projects if Path(p).stem in PARALLEL]
    serial = [p for p in projects if Path(p).stem not in PARALLEL]
    if not safe or not serial:
        raise ValueError("Both solution test groups must contain projects")
    return safe, serial


def split_solution(source: Path, safe: Path, serial: Path) -> None:
    # Copy the original solution and remove projects through the SDK, retaining
    # architecture-specific configuration/folder metadata and all project paths.
    projects = solution_projects(source)
    safe_projects, serial_projects = project_groups(projects)
    for target, remove, expected in (
        (safe, serial_projects, safe_projects), (serial, safe_projects, serial_projects),
    ):
        shutil.copyfile(source, target)
        subprocess.run(["dotnet", "sln", str(target), "remove", *remove], check=True)
        if set(solution_projects(target)) != set(expected):
            raise ValueError(f"Solution split lost or added projects in {target}")


def execute(arguments: list[str], windows: bool) -> None:
    # Match dotnet-test-with-retry.sh's narrow discovery-handshake retry, but
    # invoke the native SDK directly (Python on Windows must not resolve WSL bash).
    command = ["dotnet", *arguments]
    attempts = int(os.environ.get("DOTNET_TEST_MAX_ATTEMPTS", "2")) if windows else 1
    if not 1 <= attempts <= 5:
        raise ValueError("DOTNET_TEST_MAX_ATTEMPTS must be between 1 and 5")
    started = time.monotonic()
    print("::group::" + " ".join(command), flush=True)
    try:
        for attempt in range(1, attempts + 1):
            retryable = False
            assertion_failure = False
            with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                  text=True, encoding="utf-8", errors="replace") as process:
                assert process.stdout is not None
                for line in process.stdout:
                    print(line, end="", flush=True)
                    retryable |= ("Test process did not return valid JSON" in line
                                  or "Catastrophic failure" in line)
                    # Completed failing test summaries must never be hidden by
                    # replaying the group because of text emitted by a test.
                    summary = re.sub(r"\x1b\[[0-9;]*m", "", line).strip()
                    if summary.startswith("failed:"):
                        count = summary.split(":", 1)[1].strip()
                        assertion_failure |= count.isdecimal() and int(count) > 0
                code = process.wait()
            if code == 0:
                return
            if not retryable or assertion_failure or attempt == attempts:
                raise subprocess.CalledProcessError(code, command)
            print(f"Retrying Windows discovery handshake after attempt {attempt}/{attempts}", flush=True)
            time.sleep(15)
    finally:
        print(f"Elapsed: {time.monotonic() - started:.1f}s\n::endgroup::", flush=True)


def configure_console() -> None:
    # Hosted Windows Python defaults to cp1252 when stdout is redirected by
    # GitHub Actions. MTP emits UTF-8 (e.g. arrows in provider diagnostics):
    # preserve that text without crashing after the tests have started.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="backslashreplace")


def main() -> None:
    configure_console()
    parser = argparse.ArgumentParser()
    parser.add_argument("--tier", choices=("full", "smoke"), required=True)
    parser.add_argument("--platform", choices=("windows", "windows_arm64", "linux", "linux_arm64", "macos"), required=True)
    parser.add_argument("--parallel", type=int, choices=(1, 2, 4), default=2)
    args = parser.parse_args()
    windows = args.platform.startswith("windows")
    common = ["test", "-c", "Release", "--no-build", "--no-progress"]
    if args.tier == "smoke":
        if args.platform not in SMOKE:
            parser.error(f"Smoke tier is not defined for {args.platform}; use full")
        for project, pattern in COMMON_SMOKE + SMOKE[args.platform]:
            # Windows-only device binding/provider classes are not compiled
            # into the portable TFM, so select the Windows TFM for these.
            # Smoke runs each class only once; common tests use the portable
            # module and explicitly Windows-only tests use the Windows module.
            framework = ("net11.0-windows10.0.19041.0"
                         if pattern.startswith("*Windows") else "net11.0")
            flags = ["-f", framework]
            execute(common + ["--project", f"tests/{project}/{project}.csproj",
                              "--max-parallel-test-modules", "1", *flags,
                              "--filter-class", pattern, "--minimum-expected-tests", "1"], windows)
        if args.platform == "macos":
            execute(common + ["--project", "tests/Trackdub.Inference.Apple.Tests",
                              "--max-parallel-test-modules", "1",
                              "--minimum-expected-tests", "1"], windows)
        return

    if args.parallel == 1:
        execute(common + ["--solution", "Trackdub.slnx",
                          "--max-parallel-test-modules", "1"], windows)
        return

    # The temporary solution files must be beside Trackdub.slnx for relative
    # project references. Use unique names and remove only our own files.
    with tempfile.NamedTemporaryFile(dir=".", suffix=".slnx", prefix=".ci-safe-", delete=False) as f:
        safe = Path(f.name)
    with tempfile.NamedTemporaryFile(dir=".", suffix=".slnx", prefix=".ci-serial-", delete=False) as f:
        serial = Path(f.name)
    try:
        split_solution(Path("Trackdub.slnx"), safe, serial)
        execute(common + ["--solution", str(safe), "--max-parallel-test-modules",
                          str(args.parallel), "--minimum-expected-tests", "1"], windows)
        execute(common + ["--solution", str(serial), "--max-parallel-test-modules",
                          "1", "--minimum-expected-tests", "1"], windows)
    finally:
        safe.unlink(missing_ok=True)
        serial.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
