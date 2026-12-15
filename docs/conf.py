# This code is part of Tergite
#
# (C) Copyright Chalmers Next Labs AB 2026
#
# This code is licensed under the Apache License, Version 2.0. You may
# obtain a copy of this license in the LICENSE.txt file in the root directory
# of this source tree or at http://www.apache.org/licenses/LICENSE-2.0.
#
# Any modifications or derivative works of this code must retain this
# copyright notice, and modified files need to carry a notice indicating
# that they have been altered from the originals.
"""The documentation site's Sphinx configuration.

    uv run --group docs sphinx-build -W -b html docs docs/_build

`DOCS_VERSION` names the version built, as the site's version menu lists it, and `DOCS_URL` where
the site is served.
"""

import inspect
import os
import re

from pydantic import BaseModel

REPOSITORY_URL = "https://github.com/tergite/tergite-twin"
_MODULE = re.compile(r"tergite_twin\.[a-z_.]+\.")
SITE_URL = os.environ.get("DOCS_URL", "https://tergite.github.io/tergite-twin")

project = "tergite-twin"
author = "Chalmers Next Labs AB"
copyright = "2026, Chalmers Next Labs AB"
release = version = os.environ.get("DOCS_VERSION", "dev")

extensions = [
    "myst_parser",
    "sphinx.ext.autodoc",
    "sphinx.ext.extlinks",
    "sphinx.ext.napoleon",
    "sphinx_copybutton",
]
exclude_patterns = ["_build"]
myst_heading_anchors = 3
# a release's pages link to its own code
_TAG = "main" if version == "dev" else f"v{version}"
extlinks = {"source": (f"{REPOSITORY_URL}/blob/{_TAG}/%s", "%s")}
autodoc_typehints = "description"
autodoc_typehints_description_target = "documented"
autodoc_member_order = "bysource"

html_theme = "pydata_sphinx_theme"
html_title = "tergite-twin"
html_baseurl = f"{SITE_URL}/stable/"
# pages of no section, which would leave the sidebar empty
html_sidebars = {
    page: [] for page in ("get-started", "how-it-works", "limits", "api", "changelog")
}
html_show_sourcelink = False
html_theme_options = {
    "github_url": REPOSITORY_URL,
    "navbar_align": "left",
    "navbar_end": ["version-switcher", "theme-switcher", "navbar-icon-links"],
    "secondary_sidebar_items": ["page-toc"],
    "switcher": {"json_url": f"{SITE_URL}/switcher.json", "version_match": version},
    # the site lists the versions published so far, which a build need not reach
    "check_switcher": False,
    "show_version_warning_banner": True,
    "footer_start": ["copyright"],
    "footer_end": [],
}


def setup(app) -> None:
    """Documents pydantic models by their fields, which autodoc does not read."""
    app.connect("autodoc-process-signature", _remove_model_signature)
    app.connect("autodoc-process-docstring", _add_model_fields)


def _remove_model_signature(_app, _what, _name, obj, _options, signature, returns):
    return ("", returns) if _is_model(obj) else (signature, returns)


def _add_model_fields(_app, _what, _name, obj, _options, lines) -> None:
    if not _is_model(obj):
        return
    lines.append("")
    for name, field in obj.model_fields.items():
        kind = _MODULE.sub("", inspect.formatannotation(field.annotation))
        default = "" if field.is_required() else " Optional."
        # |0> would be a substitution in reStructuredText
        description = (field.description or "").replace("|", r"\|")
        lines.append(f":param {name}: {description}{default}")
        lines.append(f":type {name}: {kind}")


def _is_model(obj) -> bool:
    return inspect.isclass(obj) and issubclass(obj, BaseModel)
