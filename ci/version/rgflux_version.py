# Copyright (c) rgflux developers
"""The release version and date that cogapp copies into the metadata files.

`Cargo.toml` `[package] version` is the one source. The date is
`RGFLUX_RELEASE_DATE` when a release bump sets it, else the
`date-released` already in `CITATION.cff`, so a drift check is stable.
"""

import os
import re
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

VERSION = tomllib.loads((ROOT / "Cargo.toml").read_text(encoding="utf-8"))["package"]["version"]

_DATE = re.compile(r'^date-released:\s*"?(\d{4}-\d{2}-\d{2})"?', re.MULTILINE)
_found = _DATE.search((ROOT / "CITATION.cff").read_text(encoding="utf-8"))
if _found is None:
    raise RuntimeError("CITATION.cff has no date-released")
RELEASE_DATE = os.environ.get("RGFLUX_RELEASE_DATE", _found.group(1))
if re.fullmatch(r"\d{4}-\d{2}-\d{2}", RELEASE_DATE) is None:
    raise RuntimeError("RGFLUX_RELEASE_DATE must be YYYY-MM-DD")
