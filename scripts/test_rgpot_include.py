#!/usr/bin/env python3
"""Pin the rgpot how-to INCLUDE slices to the lines Org actually exports.

Org ``:lines "A-B"`` keeps lines A through B-1 and then drops blank lines
at both edges. The how-to slices have to keep the closing delimiter of
each included form: the brace that closes ``eval``, and the last argument
of the saddle ``println!``.
"""

from __future__ import annotations

import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "examples" / "rgpot_howto.rs"
HOWTO = ROOT / "docs" / "orgmode" / "howto" / "rgpot.org"
TABLE_EXAMPLE = ROOT / "examples" / "cu_vacancy_adaptive.rs"
INCLUDE_RE = re.compile(
    r'^#\+INCLUDE: "\.\./\.\./\.\./examples/rgpot_howto\.rs"'
    r' src rust :lines "(\d+)-(\d+)"\s*$',
    re.MULTILINE,
)
TABLE_INCLUDE_RE = re.compile(
    r'^#\+INCLUDE: "\.\./\.\./\.\./examples/cu_vacancy_adaptive\.rs"'
    r' src rust :lines "(\d+)-(\d+)"\s*$',
    re.MULTILINE,
)


def org_slice(lines: list[str], start: int, end: int) -> list[str]:
    """Return the lines Org exports for a ``:lines "start-end"`` range."""
    if start < 1 or end <= start or end - 1 > len(lines):
        raise AssertionError(f"range {start}-{end} outside {len(lines)} lines")
    chunk = list(lines[start - 1 : end - 1])
    while chunk and chunk[0].strip() == "":
        chunk.pop(0)
    while chunk and chunk[-1].strip() == "":
        chunk.pop()
    if not chunk:
        raise AssertionError(f"range {start}-{end} is empty after the blank trim")
    return chunk


def code_delimiters(line: str):
    """Yield brace, parenthesis, and bracket characters outside strings."""
    i = 0
    limit = len(line)
    while i < limit:
        char = line[i]
        if char == "/" and i + 1 < limit and line[i + 1] == "/":
            return
        if char == "'" and line[i + 1 : i + 2] != "\\" and line[i + 2 : i + 3] != "'":
            # A lifetime, not a character literal.
            i += 1
            continue
        if char in {'"', "'"}:
            quote = char
            i += 1
            while i < limit:
                if line[i] == "\\":
                    i += 2
                    continue
                if line[i] == quote:
                    i += 1
                    break
                i += 1
            continue
        if char in "{}()[]":
            yield char
        i += 1


def unmatched(chunk: list[str]) -> dict[str, int]:
    """Count delimiters still open at the end of an included slice."""
    counts = {"{": 0, "(": 0, "[": 0}
    closing = {"}": "{", ")": "(", "]": "["}
    for line in chunk:
        for char in code_delimiters(line):
            if char in counts:
                counts[char] += 1
            else:
                counts[closing[char]] -= 1
                if counts[closing[char]] < 0:
                    raise AssertionError(f"slice has an extra closing {char}")
    return counts


def line_index(lines: list[str], fragment: str, start: int = 0) -> int:
    for index in range(start, len(lines)):
        if fragment in lines[index]:
            return index
    raise AssertionError(fragment)


class RgpotIncludeTests(unittest.TestCase):
    def test_slices_keep_the_closing_delimiters(self) -> None:
        lines = EXAMPLE.read_text(encoding="utf-8").splitlines()
        specs = [
            (int(start), int(end))
            for start, end in INCLUDE_RE.findall(HOWTO.read_text(encoding="utf-8"))
        ]
        self.assertEqual(len(specs), 3)
        first, second, third = (org_slice(lines, start, end) for start, end in specs)

        doc = line_index(lines, "Half the A-C separation")
        eval_close = next(
            index
            for index in range(doc, len(lines))
            if lines[index] == "    }"
        )
        self.assertEqual(specs[0], (doc + 1, eval_close + 2))
        self.assertEqual(first[0].strip(), lines[doc].strip())
        self.assertEqual(first[-1].strip(), "}")
        self.assertEqual(lines[specs[0][1] - 1].strip(), "}")
        self.assertEqual(unmatched(first), {"{": 1, "(": 0, "[": 0})
        short_first = org_slice(lines, specs[0][0], specs[0][1] - 1)
        self.assertEqual(unmatched(short_first), {"{": 2, "(": 0, "[": 0})

        main = line_index(lines, "fn main() -> Result<(), SaddleError> {")
        energy = line_index(lines, "surface.eval(saddle.view())?.0", main)
        self.assertEqual(specs[1], (main + 1, energy + 2))
        self.assertEqual(second[0].strip(), lines[main].strip())
        self.assertIn("surface.eval(saddle.view())?.0", second[-1])
        self.assertEqual(lines[specs[1][1] - 1].strip(), ");")
        self.assertEqual(unmatched(second), {"{": 1, "(": 1, "[": 0})
        short_second = org_slice(lines, specs[1][0], specs[1][1] - 1)
        self.assertNotIn("surface.eval(saddle.view())?.0", short_second[-1])

        self.assertTrue(third[0].lstrip().startswith("let saddle_energy"))
        self.assertEqual(third[-1].strip(), ");")
        self.assertEqual(unmatched(third), {"{": 0, "(": 0, "[": 0})

    def test_the_table_slice_is_the_surface_and_its_gradient(self) -> None:
        lines = TABLE_EXAMPLE.read_text(encoding="utf-8").splitlines()
        specs = TABLE_INCLUDE_RE.findall(HOWTO.read_text(encoding="utf-8"))
        self.assertEqual(len(specs), 1)
        start, end = (int(bound) for bound in specs[0])

        doc = line_index(lines, "/// Copper atoms on a table")
        gradient = line_index(lines, "impl PointSurface for Copper {", doc)
        close = next(
            index for index in range(gradient, len(lines)) if lines[index] == "}"
        )
        self.assertEqual((start, end), (doc + 1, close + 2))
        chunk = org_slice(lines, start, end)
        self.assertEqual(chunk[-1], "}")
        self.assertEqual(unmatched(chunk), {"{": 0, "(": 0, "[": 0})


if __name__ == "__main__":
    unittest.main()
