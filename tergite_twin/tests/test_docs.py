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
"""The documentation site: how its versions are laid out, listed and deployed."""

import json
import os
import subprocess
from pathlib import Path

import pytest

from dev.docs.publish import publish

ROOT = Path(__file__).resolve().parents[2]
DEPLOY = ROOT / "dev" / "docs" / "deploy.sh"
URL = "https://docs.test"


@pytest.fixture
def site(tmp_path) -> Path:
    folder = tmp_path / "site"
    folder.mkdir()
    return folder


@pytest.fixture
def clone(tmp_path) -> Path:
    """A clone with a commit, of an empty remote"""
    run_git(tmp_path, "init", "--quiet", "--bare", "origin")
    run_git(tmp_path, "clone", "--quiet", "origin", "clone")
    commit_file(tmp_path / "clone", "code.py")
    return tmp_path / "clone"


def test_the_menu_lists_the_newest_release_first_and_dev_last(tmp_path, site):
    for version in ("dev", "2026.12.0", "2026.12.10", "2026.12.9"):
        publish(get_build(tmp_path, version), site, version, URL)

    entries = json.loads((site / "switcher.json").read_text())
    assert [entry["version"] for entry in entries] == [
        "2026.12.10",
        "2026.12.9",
        "2026.12.0",
        "dev",
    ]
    assert [entry["url"] for entry in entries if entry.get("preferred")] == [
        f"{URL}/stable/"
    ]


def test_stable_stays_the_newest_release_when_an_older_one_is_published(tmp_path, site):
    for version in ("2027.1.0", "2026.12.1"):
        publish(get_build(tmp_path, version), site, version, URL)

    assert (site / "stable" / "index.html").read_text() == "2027.1.0"
    assert (site / "2026.12.1" / "index.html").read_text() == "2026.12.1"


def test_the_site_opens_on_dev_until_a_release(tmp_path, site):
    publish(get_build(tmp_path, "dev"), site, "dev", URL)
    assert "url=dev/" in (site / "index.html").read_text()

    publish(get_build(tmp_path, "2026.12.0"), site, "2026.12.0", URL)
    assert "url=stable/" in (site / "index.html").read_text()


def test_a_version_published_again_keeps_no_page_it_lost(tmp_path, site):
    build = get_build(tmp_path, "dev")
    (build / "old.html").touch()
    publish(build, site, "dev", URL)
    (build / "old.html").unlink()

    publish(build, site, "dev", URL)

    assert not (site / "dev" / "old.html").exists()


def test_deployments_add_their_version_to_the_pages_branch(tmp_path, clone):
    for version in ("dev", "2026.12.0", "2026.12.0"):
        deploy(clone, get_build(tmp_path, version), version)

    files = run_git(clone, "ls-tree", "-r", "--name-only", "origin/gh-pages").split()
    assert files == [
        ".nojekyll",
        "2026.12.0/index.html",
        "dev/index.html",
        "index.html",
        "stable/index.html",
        "switcher.json",
    ]
    assert run_git(clone, "rev-list", "--count", "origin/gh-pages").strip() == "3"
    assert run_git(clone, "status", "--porcelain") == ""
    assert len(run_git(clone, "branch").splitlines()) == 1


def test_a_deployment_overtaken_by_another_keeps_both_versions(tmp_path, clone):
    deploy(clone, get_build(tmp_path, "dev"), "dev")
    hook = clone / ".git" / "hooks" / "pre-push"
    # the other deployment pushes as this one is about to, once
    hook.write_text(
        f'#!/bin/sh\nrm "$0"\ncd {clone}\nunset GIT_DIR GIT_INDEX_FILE\n'
        f"{DEPLOY} {get_build(tmp_path, '2026.12.0')} 2026.12.0\n"
    )
    hook.chmod(0o755)

    deploy(clone, get_build(tmp_path, "2026.12.1"), "2026.12.1")

    switcher = json.loads(run_git(clone, "show", "origin/gh-pages:switcher.json"))
    assert [entry["version"] for entry in switcher] == ["2026.12.1", "2026.12.0", "dev"]


def get_build(folder: Path, version: str) -> Path:
    """Gets a folder as Sphinx builds one, whose only page is the version's name."""
    build = folder / f"build-{version}"
    build.mkdir(exist_ok=True)
    (build / "index.html").write_text(version)
    return build


def deploy(clone: Path, build: Path, version: str) -> None:
    """Deploys a version from a clone, and fetches what the remote then holds."""
    environment = os.environ | {"PYTHONPATH": str(ROOT)}
    subprocess.run([DEPLOY, build, version], cwd=clone, env=environment, check=True)
    run_git(
        clone, "fetch", "--quiet", "origin", "gh-pages:refs/remotes/origin/gh-pages"
    )


def commit_file(clone: Path, name: str) -> None:
    (clone / name).touch()
    run_git(clone, "add", name)
    identity = ("-c", "user.name=test", "-c", "user.email=test@docs.test")
    run_git(clone, *identity, "commit", "--quiet", "--message", "Add a file")


def run_git(folder: Path, *arguments: str) -> str:
    """Runs git in a folder and gets what it prints."""
    result = subprocess.run(
        ["git", *arguments], cwd=folder, capture_output=True, text=True, check=True
    )
    return result.stdout
