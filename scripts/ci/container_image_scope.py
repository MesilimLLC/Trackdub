#!/usr/bin/env python3
"""Decide whether a PR needs the Container Image job; fail closed on unknown input."""
from __future__ import annotations

import argparse
import fnmatch
import os
from pathlib import Path
import re
import subprocess
from typing import Callable, Optional

Reader = Callable[[str], Optional[str]]

# Same list as the pull_request paths in container-image.yml; a test keeps them equal.
TRIGGERS = (
    ".dockerignore", "Dockerfile", "Dockerfile.api", "Dockerfile.api.dockerignore",
    "Dockerfile.cloud-worker", "Dockerfile.cloud-worker.dockerignore", "docker-compose.yml",
    "docker-compose.aws.yml", "docker/**", "scripts/docker/**", "src/**", "build/**",
    "runtime/**", "Directory.Build.*", "Directory.Packages.props", "NuGet.config",
    "global.json", "BannedSymbols.txt", ".github/workflows/container-image.yml",
)
# The images publish these projects; Dockerfile, Dockerfile.api, Dockerfile.cloud-worker.
ENTRY_PROJECTS = ("Trackdub.Cli", "Trackdub.Api", "Trackdub.CloudJobAdapter")
# Files outside the projects that can pull a project into the build without a ProjectReference.
BUILD_FILES = (
    "Directory.Build.props", "Directory.Build.targets", "Directory.Packages.props",
    "Dockerfile", "Dockerfile.api", "Dockerfile.cloud-worker",
)
REFERENCE = re.compile(r'ProjectReference\s+Include="([^"]+)"')


def read_repo_text(path: str) -> str | None:
    try:
        return (Path.cwd() / path).read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return None


def source_projects() -> list[str]:
    return sorted(p.name for p in (Path.cwd() / "src").iterdir() if p.is_dir())


def names_path(project: str, text: str) -> bool:
    # A path, not a bare name: InternalsVisibleTo and comments name projects the build never reads.
    return re.search(rf"(?<![\w.-]){re.escape(project)}(?:[\\/]|\.csproj)", text) is not None


def image_projects(projects: list[str], read: Reader = read_repo_text) -> frozenset[str]:
    """Projects the images build: the ProjectReference closure of the entry projects, plus any
    project whose folder or project file a build file or a closure project file names by path."""
    found = set(ENTRY_PROJECTS)
    texts = [read(path) or "" for path in BUILD_FILES]
    pending = list(ENTRY_PROJECTS)
    while pending:
        name = pending.pop()
        text = read(f"src/{name}/{name}.csproj") or ""
        texts.append(text)
        named = {Path(ref.replace("\\", "/")).stem for ref in REFERENCE.findall(text)}
        named |= {other for other in projects if any(names_path(other, t) for t in texts)}
        for other in sorted(named - found):
            found.add(other)
            pending.append(other)
    return frozenset(found)


def triggers(path: str) -> bool:
    return any(
        path.startswith(pattern[:-2]) if pattern.endswith("/**") else fnmatch.fnmatchcase(path, pattern)
        for pattern in TRIGGERS
    )


def needs_image(paths: list[str] | None, event: str, projects: frozenset[str]) -> bool:
    if event != "pull_request" or not paths:
        return True
    for path in paths:
        if not triggers(path):
            continue  # Paths outside the workflow filter, such as docs or tests, never build the images.
        match = re.match(r"src/([^/]+)/", path)
        if match and match.group(1) not in projects:
            continue
        return True
    return False


def changed_paths(base: str) -> list[str] | None:
    # Merge tree against the merge base, deleted paths and both sides of renames included.
    if len(base) != 40 or any(c not in "0123456789abcdefABCDEF" for c in base) or set(base) == {"0"}:
        return None
    try:
        result = subprocess.run(
            ["git", "diff", "--name-only", "-z", "--no-renames", f"{base}...HEAD", "--"],
            check=True, stdout=subprocess.PIPE,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return [os.fsdecode(path) for path in result.stdout.split(b"\0") if path]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--event", required=True)
    parser.add_argument("--base", default="")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    paths = changed_paths(args.base) if args.event == "pull_request" else None
    build = needs_image(paths, args.event, image_projects(source_projects()))
    count = "unknown" if paths is None else len(paths)
    print(f"Container image build for {count} changed paths: {build}")
    with args.output.open("a", encoding="utf-8") as output:
        output.write(f"build={'true' if build else 'false'}\n")


if __name__ == "__main__":
    main()
