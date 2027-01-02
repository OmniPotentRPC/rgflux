"""Sphinx configuration for the rgflux project site."""

from __future__ import annotations

import os
import re

SITE_URL = "https://rgflux.rgoswami.me/"

extensions = [
    "sphinxcontrib.bibtex",
    "meerkat.sphinx_site",
]

html_logo = "_static/mark.svg"

html_theme_options = {
    "accent_color": "gold",
    "color_mode": "dark",
}

# Cargo writes rustdoc under CARGO_TARGET_DIR when that is set.
_target_dir = os.environ.get("CARGO_TARGET_DIR", "target")
meerkat_api_pages = {"rustdoc": os.path.join(_target_dir, "doc")}
meerkat_write_cf_pages = True

meerkat_nav_links = [
    {
        "title": "Rust API",
        "url": "rustdoc/rgflux/index.html",
        "resource": True,
    },
]

# Publisher landing pages behind doi.org redirects (ACS, AIP, APS, Wiley, OUP,
# Royal Society) return HTTP 403 to automated linkcheck clients; ci/check_links.py
# verifies every DOI directly against the Handle System REST API.
# The rustdoc tree is copied into the HTML output after the build, so its
# relative links have no source file for linkcheck to find. Links to the
# site itself point at the pages this build produces.
linkcheck_ignore = [
    r"^https://doi\.org/",
    r"^(\.\./)*rustdoc/",
    "^" + re.escape(SITE_URL),
]
