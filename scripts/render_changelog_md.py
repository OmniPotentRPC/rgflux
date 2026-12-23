#!/usr/bin/env python3
# Copyright (c) rgflux developers
"""Write CHANGELOG.md from docs/orgmode/changelog.org.

towncrier writes the org changelog from docs/newsfragments; this renders
the same releases as Keep a Changelog Markdown, so the two never drift.
`--check` fails when CHANGELOG.md differs from the render.
"""

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ORG = ROOT / "docs" / "orgmode" / "changelog.org"
MD = ROOT / "CHANGELOG.md"
MARKER = "# towncrier release notes start"
HEADER = """# Changelog

All notable changes to `rgflux` will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).
"""
# The shortest span wins, so a one-letter span does not run into the next one.
VERBATIM = re.compile(r"(?<![\w=~])([=~])(\S(?:.*?\S)??)\1(?![\w=~])")
LINK = re.compile(r"\[\[([^\]]+)\]\[([^\]]+)\]\]")


def inline(line: str) -> str:
    line = LINK.sub(r"[\2](\1)", line)
    return VERBATIM.sub(lambda m: "`" + m.group(2) + "`", line)


def render(org: str) -> str:
    if MARKER not in org:
        raise ValueError(f"{ORG.name} has no '{MARKER}' line")
    body = org.split(MARKER, 1)[1]
    out = [HEADER]
    for line in body.strip("\n").splitlines():
        release = re.match(r"^\* (\S+) \((\d{4}-\d{2}-\d{2})\)\s*$", line)
        section = re.match(r"^\*\* (.+?)\s*$", line)
        if release:
            out.append(f"## [{release.group(1)}] - {release.group(2)}")
        elif section:
            out.append(f"### {section.group(1)}")
        else:
            out.append(inline(line))
    text = "\n".join(out)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.rstrip("\n") + "\n"


def main(argv: list[str]) -> int:
    if argv not in ([], ["--check"]):
        print("usage: render_changelog_md.py [--check]", file=sys.stderr)
        return 2
    rendered = render(ORG.read_text(encoding="utf-8"))
    if argv == ["--check"]:
        if MD.read_text(encoding="utf-8") != rendered:
            print("CHANGELOG.md differs from the render of docs/orgmode/changelog.org", file=sys.stderr)
            return 1
        print("CHANGELOG.md matches docs/orgmode/changelog.org")
        return 0
    MD.write_text(rendered, encoding="utf-8")
    print("wrote CHANGELOG.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
