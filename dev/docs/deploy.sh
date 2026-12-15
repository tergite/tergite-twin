#!/usr/bin/env bash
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
# Puts a built version of the documentation on the gh-pages branch of origin, which GitHub Pages serves.
#
#     dev/docs/deploy.sh docs/_build 2026.12.0

set -euo pipefail

export GIT_AUTHOR_NAME="github-actions[bot]"
export GIT_AUTHOR_EMAIL="41898282+github-actions[bot]@users.noreply.github.com"
export GIT_COMMITTER_NAME=$GIT_AUTHOR_NAME
export GIT_COMMITTER_EMAIL=$GIT_AUTHOR_EMAIL

build=$1
version=$2
site=$(mktemp -d)/site
trap 'git worktree remove --force "$site" 2>/dev/null || true' EXIT

# another version's deployment may push in between: start over from what it pushed
for _ in 1 2 3 4 5; do
  git worktree remove --force "$site" 2>/dev/null || true
  if git fetch --quiet origin gh-pages 2>/dev/null; then
    git worktree add --quiet --detach "$site" FETCH_HEAD
  else
    empty=$(git commit-tree -m "Start the documentation site" "$(git mktree </dev/null)")
    git worktree add --quiet --detach "$site" "$empty"
  fi
  python -m dev.docs.publish "$build" "$site" "$version"
  # forced, as .gitignore and a user's own ignore list may match what Sphinx builds
  git -C "$site" add --all --force
  if git -C "$site" diff --cached --quiet; then
    echo "the site has this $version already"
    exit 0
  fi
  git -C "$site" commit --quiet --message "Publish the documentation of $version"
  if git -C "$site" push --quiet origin HEAD:refs/heads/gh-pages; then
    exit 0
  fi
done
echo "could not push the documentation of $version" >&2
exit 1
