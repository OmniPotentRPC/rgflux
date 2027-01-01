#!/usr/bin/env python3
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import check_dependency_pins
from check_dependency_pins import (
    ROOT,
    check_duplicates,
    check_manifests,
    pin_report,
)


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
        self.assertTrue(self.duplicates("rgsafemath-core", "0.25.0"))


class PinReportTest(unittest.TestCase):
    def test_another_crate_without_a_source_fails(self) -> None:
        errors, message = pin_report([{"name": "rgmin", "version": "2.4.0"}])
        self.assertEqual(
            errors,
            ["rgmin 2.4.0 is not locked from crates.io (no source)"],
        )
        self.assertEqual(message, "")

    def test_git_source_on_the_sampler_fails(self) -> None:
        errors, message = pin_report(
            [
                {
                    "name": "eindir-sample",
                    "version": "0.1.0",
                    "source": "git+https://github.com/HaoZeke/eindir",
                }
            ]
        )
        self.assertEqual(
            errors,
            [
                "eindir-sample 0.1.0 is not locked from crates.io "
                "(git+https://github.com/HaoZeke/eindir)"
            ],
        )
        self.assertEqual(message, "")

    def test_registry_sampler_is_a_normal_pin(self) -> None:
        errors, message = pin_report(
            [
                {
                    "name": "eindir-sample",
                    "version": "0.1.0",
                    "source": "registry+https://github.com/rust-lang/crates.io-index",
                }
            ]
        )
        self.assertEqual(errors, [])
        self.assertEqual(
            message,
            "dependency pins ok: eindir-sample 0.1.0 (all from crates.io)",
        )


if __name__ == "__main__":
    unittest.main()
