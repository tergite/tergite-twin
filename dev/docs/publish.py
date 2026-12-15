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
"""Adds a built version of the documentation to the site that GitHub Pages serves.

    python -m dev.docs.publish docs/_build ../site 2026.12.0

The site keeps a folder per release, `stable` for the newest of them and `dev` for the main
branch, and `switcher.json`, which each version's menu reads.
"""

import json
import shutil
import sys
from pathlib import Path

from packaging.version import Version

SITE_URL = "https://tergite.github.io/tergite-twin"
DEV = "dev"
STABLE = "stable"


def publish(build: Path, site: Path, version: str, url: str = SITE_URL) -> None:
    """Puts a built version on the site, in place of the one it had, and lists it.

    Args:
        build: The folder the version was built into.
        site: The site's folder, such as a checkout of its branch.
        version: The release, or `dev` for the main branch.
        url: Where the site is served.
    """
    _copy(build, site / version)
    releases = get_releases(site)
    if releases and version == releases[0]:
        _copy(build, site / STABLE)
    (site / "switcher.json").write_text(
        json.dumps(get_switcher(releases, (site / DEV).exists(), url), indent=2) + "\n"
    )
    home = STABLE if releases else DEV
    (site / "index.html").write_text(
        f'<!doctype html><meta http-equiv="refresh" content="0; url={home}/">\n'
    )
    # without it GitHub Pages leaves out the folders that start with an underscore
    (site / ".nojekyll").touch()


def get_releases(site: Path) -> list[str]:
    """Gets the releases on the site, the newest first."""
    folders = {path.name for path in site.iterdir() if path.is_dir()}
    releases = {name for name in folders if name[0].isdigit()}
    return sorted(releases, key=Version, reverse=True)


def get_switcher(releases: list[str], is_dev_listed: bool, url: str) -> list[dict]:
    """Gets the version menu's entries, in the PyData theme's format.

    Args:
        releases: The releases, the newest first.
        is_dev_listed: Whether the site has the main branch's version.
        url: Where the site is served.

    Returns:
        An entry per version.
    """
    entries = [{"version": release, "url": f"{url}/{release}/"} for release in releases]
    if entries:
        entries[0] |= {
            "name": f"{releases[0]} (stable)",
            "url": f"{url}/{STABLE}/",
            "preferred": True,
        }
    if is_dev_listed:
        entries.append({"version": DEV, "url": f"{url}/{DEV}/"})
    return entries


def _copy(build: Path, folder: Path) -> None:
    shutil.rmtree(folder, ignore_errors=True)
    shutil.copytree(build, folder, ignore=shutil.ignore_patterns(".doctrees"))


if __name__ == "__main__":
    publish(Path(sys.argv[1]), Path(sys.argv[2]), *sys.argv[3:])
