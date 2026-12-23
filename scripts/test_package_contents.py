#!/usr/bin/env python3
# Copyright (c) rgflux developers
"""The crate ships every file that its sources and tests include.

A file that `include` in Cargo.toml leaves out is absent from the published
package, and the test that includes it does not compile there.
"""

from __future__ import annotations

import fnmatch
import re
import tomllib
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INCLUDE = re.compile(
    r"\binclude(?:_str|_bytes)?!\(\s*"
    r'(?:concat!\(\s*env!\("CARGO_MANIFEST_DIR"\),\s*"/(?P<root>[^"]+)"|"(?P<near>[^"]+)")'
)


def included(source: Path, root: Path) -> set[str]:
    """Paths under `root` that the Rust file `source` includes."""
    found = set()
    for match in INCLUDE.finditer(source.read_text(encoding="utf-8")):
        path = root / match["root"] if match["root"] else source.parent / match["near"]
        found.add(path.resolve().relative_to(root).as_posix())
    return found


def shipped(path: str, patterns: list[str]) -> bool:
    """Whether one of the anchored `patterns` (`/src/**`, `/build.rs`) takes `path`."""
    return any(fnmatch.fnmatchcase(f"/{path}", pattern) for pattern in patterns)


class PackageContentsTests(unittest.TestCase):
    def test_every_included_file_is_shipped(self) -> None:
        manifest = tomllib.loads((ROOT / "Cargo.toml").read_text(encoding="utf-8"))
        patterns = manifest["package"]["include"]
        files = {
            path
            for tree in ("src", "tests")
            for source in (ROOT / tree).rglob("*.rs")
            for path in included(source, ROOT)
        }
        self.assertIn("docs/orgmode/howto.org", files)
        self.assertIn("tests/common/ohtst_surfaces.rs", files)
        self.assertEqual([path for path in sorted(files) if not shipped(path, patterns)], [])

    def test_a_page_outside_the_list_is_not_shipped(self) -> None:
        patterns = ["/src/**", "/docs/orgmode/howto.org"]
        self.assertTrue(shipped("src/ohtst/mod.rs", patterns))
        self.assertTrue(shipped("docs/orgmode/howto.org", patterns))
        self.assertFalse(shipped("docs/orgmode/howto/c-abi.org", patterns))
        self.assertFalse(shipped("srcs/lib.rs", patterns))


if __name__ == "__main__":
    unittest.main()
