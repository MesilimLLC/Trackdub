#!/usr/bin/env python3
"""Run CI tests in isolated module groups without losing solution coverage."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import tempfile
import time
import xml.etree.ElementTree as ET

# Only reviewed CPU-only modules may overlap. Everything else (including newly
# added modules) remains serial: model caches, GPU providers, subprocesses,
# media and timing tests must never overlap another test group.
PARALLEL = {
    "Trackdub.Analyzers.Tests", "Trackdub.Architecture.Tests",
    "Trackdub.Domain.Tests", "Trackdub.Licensing.Tests",
}
SMOKE = {
    "windows_arm64": [
        ("Trackdub.Inference.Tests", "*WindowsMlProviderRegistrationPolicyTests"),
        ("Trackdub.Inference.Tests", "*WindowsDeviceBindingIdentityTests"),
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
    ("Trackdub.Inference.Tests", "*ModelManifestTests"),
]


def split_solution(source: Path, safe: Path, serial: Path) -> None:
    # Preserve solution folders and metadata. Only remove allowlisted projects
    # from the serial solution; all other projects remain in it.
    for destination, keep_safe in ((safe, True), (serial, False)):
        tree = ET.parse(source)
        for parent in tree.iter():
            for project in list(parent.findall("Project")):
                name = Path(project.attrib["Path"].replace("\\", "/")).stem
                if (name in PARALLEL) != keep_safe:
                    parent.remove(project)
        tree.write(destination, encoding="utf-8", xml_declaration=True)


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
            with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                  text=True, encoding="utf-8", errors="replace") as process:
                assert process.stdout is not None
                for line in process.stdout:
                    print(line, end="", flush=True)
                    retryable |= ("Test process did not return valid JSON" in line
                                  or "Catastrophic failure" in line)
                code = process.wait()
            if code == 0:
                return
            if not retryable or attempt == attempts:
                raise subprocess.CalledProcessError(code, command)
            print(f"Retrying Windows discovery handshake after attempt {attempt}/{attempts}", flush=True)
            time.sleep(15)
    finally:
        print(f"Elapsed: {time.monotonic() - started:.1f}s\n::endgroup::", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tier", choices=("full", "smoke"), required=True)
    parser.add_argument("--platform", choices=("windows", "windows_arm64", "linux", "linux_arm64", "macos"), required=True)
    parser.add_argument("--parallel", type=int, choices=(1, 2, 4), default=2)
    args = parser.parse_args()
    windows = args.platform.startswith("windows")
    common = ["test", "-c", "Release", "--no-build", "--no-progress"]
    if args.tier == "smoke":
        for project, pattern in COMMON_SMOKE + SMOKE[args.platform]:
            # Windows-only device binding/provider classes are not compiled
            # into the portable TFM, so select the Windows TFM for these.
            flags = (["-f", "net11.0-windows10.0.19041.0"]
                     if pattern.startswith("*Windows") else [])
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
