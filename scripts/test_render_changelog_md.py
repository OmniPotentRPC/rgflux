#!/usr/bin/env python3
# Copyright (c) rgflux developers
"""Tests for the inline markup of scripts/render_changelog_md.py."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import render_changelog_md  # noqa: E402


class InlineTests(unittest.TestCase):
    def test_a_one_letter_span_ends_at_its_own_mark(self) -> None:
        self.assertEqual(
            render_changelog_md.inline("trajectory =i= took =seed + i=, plane =i= on"),
            "trajectory `i` took `seed + i`, plane `i` on",
        )

    def test_a_span_may_hold_the_mark(self) -> None:
        self.assertEqual(
            render_changelog_md.inline("defaults =cap = 10.0= and =Config::default()=."),
            "defaults `cap = 10.0` and `Config::default()`.",
        )


if __name__ == "__main__":
    unittest.main()
