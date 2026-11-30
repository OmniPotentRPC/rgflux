#!/usr/bin/env python3
# Copyright (c) rgflux developers
"""Set `[package] version` in Cargo.toml: the first pre-bump hook.

Usage: python3 ci/version/set_cargo_version.py X.Y.Z
Only the `version` key of the `[package]` table changes; the file is
parsed again afterwards to confirm it.
"""

import re
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main(argv: list[str]) -> int:
    if len(argv) != 1 or re.fullmatch(r"\d+\.\d+\.\d+", argv[0]) is None:
        print("usage: set_cargo_version.py X.Y.Z", file=sys.stderr)
        return 2
    path = ROOT / "Cargo.toml"
    text = path.read_text(encoding="utf-8")
    start = re.search(r"^\[package\]\s*$", text, re.MULTILINE)
    if start is None:
        print("Cargo.toml has no [package] table", file=sys.stderr)
        return 1
    end = re.search(r"^\[", text[start.end():], re.MULTILINE)
    stop = start.end() + end.start() if end else len(text)
    table, count = re.subn(
        r'^version\s*=\s*"[^"]*"', f'version = "{argv[0]}"', text[start.end():stop], count=1, flags=re.MULTILINE
    )
    if count != 1:
        print("[package] has no version key", file=sys.stderr)
        return 1
    updated = text[: start.end()] + table + text[stop:]
    if tomllib.loads(updated)["package"]["version"] != argv[0]:
        print("Cargo.toml did not take the new version", file=sys.stderr)
        return 1
    path.write_text(updated, encoding="utf-8")
    print(f"Cargo.toml version {argv[0]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
