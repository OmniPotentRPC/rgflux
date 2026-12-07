"""Sphinx configuration for the rgflux project site."""

from __future__ import annotations

import re
import shutil
from pathlib import Path

from sphinx.util import logging

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[2]
SITE_URL = "https://rgflux.rgoswami.me/"

project = "rgflux"
copyright = "2026, Rohit Goswami"
author = "Rohit Goswami"
# [[[cog import rgflux_version as v; cog.outl(f'release = "{v.VERSION}"'); cog.outl(f'version = "{v.VERSION}"')]]]
release = "1.0.0"
version = "1.0.0"
# [[[end]]]

extensions = [
    "sphinx.ext.mathjax",
    "sphinxcontrib.bibtex",
    "sphinx_copybutton",
    "sphinx_design",
    "sphinx_sitemap",
]

templates_path = ["_templates"]
exclude_patterns: list[str] = []

html_theme = "shibuya"
html_static_path = ["_static"]
html_favicon = "_static/favicon.svg"
html_logo = "_static/mark.svg"
html_title = "rgflux"
html_css_files = ["custom.css"]
# Served from the site root beside the pages.
html_extra_path = ["robots.txt", "../../llms.txt", "../../llms-full.txt"]

# The canonical link of every page and the sitemap are built from this URL.
html_baseurl = SITE_URL
# Sphinx sets language to "en". The default sitemap scheme is
# {lang}{version}{link}, so every page would be published under /en/.
sitemap_url_scheme = "{link}"

html_context = {
    "source_type": "github",
    "source_user": "OmniPotentRPC",
    "source_repo": "rgflux",
    "source_version": "main",
    "source_docs_path": "/docs/orgmode/",
    "page_source_suffix": ".org",
}

html_theme_options = {
    "accent_color": "gold",
    "color_mode": "dark",
    "dark_code": True,
    "show_ai_links": False,
    "github_url": "https://github.com/OmniPotentRPC/rgflux",
    "nav_links": [
        {"title": "Get started", "url": "getting-started"},
        {"title": "How-to", "url": "howto"},
        {"title": "Reference", "url": "reference"},
        {"title": "Explanation", "url": "explanation"},
        {"title": "Rust API", "url": SITE_URL + "rustdoc/rgflux/", "external": True},
        {"title": "Source", "url": "https://github.com/OmniPotentRPC/rgflux/tree/develop/src", "external": True},
        {"title": "Search", "url": "search"},
    ],
}

intersphinx_mapping: dict = {}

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

copybutton_prompt_text = r"\$ "
copybutton_prompt_is_regexp = True

bibtex_bibfiles = ["references.bib"]


def _publish_rustdoc(app, exception):
    """Copy the `cargo doc` output into the HTML tree as rustdoc/."""
    if exception is not None or app.builder.name != "html":
        return
    source = REPO_ROOT / "target" / "doc"
    if not (source / "rgflux" / "index.html").is_file():
        logger.info("target/doc/rgflux is absent: the site is built without rustdoc/")
        return
    shutil.copytree(source, Path(app.outdir) / "rustdoc", dirs_exist_ok=True)
    logger.info("copied target/doc to rustdoc/")


def setup(app):
    app.connect("build-finished", _publish_rustdoc)
