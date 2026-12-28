#!/usr/bin/env python3
"""Validate reuse against the repository's explicit SDK pin/patch policy."""
import argparse
import json
from pathlib import Path
import re


def compatible(selected: str, sdk: dict) -> bool:
    pinned = sdk.get("version", "")
    if not isinstance(pinned, str) or not pinned:
        return False
    if selected == pinned:
        return True
    # The current global.json explicitly allows latestPatch within the same
    # feature band, not an older SDK or a different feature band.
    if sdk.get("rollForward") != "latestPatch":
        return False
    if not re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+", pinned) or not re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+", selected):
        return False
    p = tuple(map(int, pinned.split(".")))
    s = tuple(map(int, selected.split(".")))
    return s[:2] == p[:2] and s[2] // 100 == p[2] // 100 and s[2] >= p[2]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("selected")
    parser.add_argument("--config", type=Path, default=Path("global.json"))
    args = parser.parse_args()
    sdk = json.loads(args.config.read_text(encoding="utf-8"))["sdk"]
    if not compatible(args.selected, sdk):
        raise SystemExit(f"Installed SDK {args.selected} does not meet {sdk}")
    print(f"Reuse compatible SDK {args.selected} for pin {sdk['version']}")


if __name__ == "__main__":
    main()
