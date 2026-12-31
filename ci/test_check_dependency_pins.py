#!/usr/bin/env python3
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import check_dependency_pins
from check_dependency_pins import ROOT, check_duplicates, check_manifests


def stub_metadata(where: Path):
    def cargo(args: list[str], cwd: Path) -> str:
        return json.dumps({"packages": []})

    return mock.patch.object(check_dependency_pins, "cargo", cargo)


class PatchTableTest(unittest.TestCase):
    def test_patch_table_is_reported(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            where = Path(tmp)
            (where / "Cargo.toml").write_text(
                "[package]\nname = \"demo\"\nversion = \"0.1.0\"\n\n"
                "[patch.crates-io]\n"
                "rgsaddle = { git = \"https://github.com/OmniPotentRPC/rgsaddle\", branch = \"develop\" }\n"
            )
            (where / "Cargo.lock").write_text("version = 4\n")
            with stub_metadata(where):
                errors = check_manifests(where, "demo")
            self.assertTrue(
                any("remove the [patch] table" in line for line in errors),
                errors,
            )

    def test_current_manifest_patch_table_is_clean(self) -> None:
        errors = check_manifests(ROOT, ".")
        patch_lines = [line for line in errors if "[patch]" in line]
        self.assertEqual(patch_lines, [], patch_lines)


class DuplicateTest(unittest.TestCase):
    def duplicates(self, name: str, old: str = "0.12.1") -> list[str]:
        tree = f"{name} v{old}\n\n{name} v0.14.1\n"
        with mock.patch.object(check_dependency_pins, "cargo", lambda args, cwd: tree):
            return check_duplicates(ROOT, ".", [])

    def test_second_copy_is_reported(self) -> None:
        for name in ("eindir-core", "linkcell", "rgmin", "rgsafemath-core"):
            errors = self.duplicates(name)
            self.assertTrue(any(f"more than one copy of {name}" in e for e in errors), errors)

    def test_only_the_older_release_may_stand_beside(self) -> None:
        self.assertEqual(self.duplicates("linkcell", "0.9.0"), [])
        self.assertEqual(self.duplicates("minimage", "0.3.6"), [])
        self.assertEqual(self.duplicates("rgsafemath-core", "0.20.6"), [])
        self.assertTrue(self.duplicates("linkcell", "0.8.9"))
        self.assertTrue(self.duplicates("rgmin", "0.9.0"))
        self.assertTrue(self.duplicates("rgsafemath-core", "0.19.0"))


if __name__ == "__main__":
    unittest.main()
