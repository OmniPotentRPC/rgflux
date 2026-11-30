#!/usr/bin/env python3
# Copyright (c) rgflux developers
"""Write the release version into codemeta.json and .zenodo.json.

These are JSON, so they carry no cogapp markers (CodeMeta's JSON-LD check
refuses unknown keys). The version and date come from rgflux_version.py,
as for the cogapp copies. `--check` fails when either file differs.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rgflux_version as v  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
FIELDS = {
    "codemeta.json": {"version": v.VERSION, "datePublished": v.RELEASE_DATE},
    ".zenodo.json": {"version": v.VERSION},
}


def rendered(path: Path, fields: dict) -> str:
    data = json.loads(path.read_text(encoding="utf-8"))
    for key, value in fields.items():
        if key not in data:
            raise KeyError(f"{path.name} has no {key}")
        data[key] = value
    return json.dumps(data, indent=2, ensure_ascii=False) + "\n"


def main(argv: list[str]) -> int:
    if argv not in ([], ["--check"]):
        print("usage: sync_json_versions.py [--check]", file=sys.stderr)
        return 2
    stale = []
    for name, fields in FIELDS.items():
        path = ROOT / name
        text = rendered(path, fields)
        if path.read_text(encoding="utf-8") != text:
            if argv:
                stale.append(name)
            else:
                path.write_text(text, encoding="utf-8")
                print(f"wrote {name}")
    if stale:
        print("version or date differs in " + ", ".join(stale), file=sys.stderr)
        return 1
    if argv:
        print("codemeta.json and .zenodo.json match the release version")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
