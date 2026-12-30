"""Path rules shared by the native CI and portable-kit PR selectors."""
from __future__ import annotations

from pathlib import Path
import re
from typing import Callable, Optional

Reader = Callable[[str], Optional[str]]

# Repository tooling and prose that no build, test or published artifact reads.
# test_ci_path_policy.py fails if a test or source file starts naming one of them.
NEUTRAL_PREFIXES = (
    "docs/", ".agents/", ".claude/", ".cursor/", ".opencode/", ".pi/", ".serena/",
    ".foundry/", ".freebuff/", ".entire/", ".github/issue_template/", ".github/skills/",
)
NEUTRAL_FILES = frozenset((
    ".gitignore", ".cfduplication.yml", ".mcp.json", "context7.json", "review_rules.yaml",
    "setup-kilo.sh", "skills-lock.json", ".github/actionlint.yaml", ".github/codeowners",
    ".github/dependabot.yml", ".github/funding.yml", ".github/pull_request_template.md",
))
# Workflows other tests parse; every other workflow file only configures its own runs.
WORKFLOWS_READ_BY_TESTS = frozenset((
    ".github/workflows/ci.yml", ".github/workflows/model-audit.yml",
    ".github/workflows/benchmark-report-validation.yml",
    ".github/workflows/resnet-walkthrough.yml", ".github/workflows/trt-rtx-smoke.yml",
))
# Prose that tests read; it only needs the primary Windows and Linux runs.
DOCS_READ_BY_TESTS = ("docs/legal/", "docs/benchmarks/evidence/")
FILES_READ_BY_TESTS = frozenset(("agents.md",))
SOURCE_ROOTS = ("src/", "tests/", "tools/", "workers/", "runtime/", "resources/", "assets/", "build/")

MARKERS = {
    "windows": re.compile(r"windows|\bwin(?:32|64|ml|rt)?\b|\bwin-|directml|arm64|aarch64", re.I),
    "linux": re.compile(r"linux|\bunix|posix|\bglibc|\bmusl|arm64|aarch64", re.I),
    "macos": re.compile(r"macos|\bosx|darwin|maccatalyst|\bapple|arm64|aarch64", re.I),
    "cuda": re.compile(r"cuda|tensorrt|\btrt|nvidia", re.I),
}


def normalize(path: str) -> str:
    return path.replace("\\", "/").lower()


def kind(path: str) -> str | None:
    """Return "neutral", "baseline" (read by x64 tests only) or None for a normalized path."""
    if path.startswith(DOCS_READ_BY_TESTS) or path in FILES_READ_BY_TESTS or path in WORKFLOWS_READ_BY_TESTS:
        return "baseline"
    if path.endswith(".md"):
        return "baseline" if path.startswith(SOURCE_ROOTS) else "neutral"
    if path.startswith(NEUTRAL_PREFIXES) or path in NEUTRAL_FILES:
        return "neutral"
    if path.startswith(".github/workflows/") and path.endswith((".yml", ".yaml")):
        return "neutral"
    return None


def read_repo_text(path: str) -> str | None:
    """PR-side contents from the checked-out merge tree; None when deleted or binary."""
    try:
        return (Path.cwd() / path).read_bytes().decode("utf-8")
    except (OSError, UnicodeDecodeError):
        return None


def mentions(path: str, platform: str, read: Reader) -> bool:
    """Whether a portable source file names a platform. Unreadable files count as yes."""
    text = read(path)
    if text is None:
        return True
    return MARKERS[platform].search(path + "\n" + text) is not None
