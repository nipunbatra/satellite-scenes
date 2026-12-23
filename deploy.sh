#!/bin/sh
# Copy the site (page, images, labels) to the gh-pages branch and push it.
set -e
cd "$(dirname "$0")"; t=$(mktemp -d); git worktree add -q --detach "$t"
( cd "$t"; git checkout -q --orphan pages-tmp; git rm -rfq --cached . ; find . -mindepth 1 -maxdepth 1 ! -name .git -exec rm -rf {} + )
cp -r index.html img data CHANGELOG.md .nojekyll "$t/"
( cd "$t"; git add -A; git -c user.name="$(git log -1 --format=%an main)" -c user.email="$(git log -1 --format=%ae main)" commit -q -m "Site from $(git rev-parse --short main)"; git push -f origin HEAD:gh-pages )
git worktree remove --force "$t"; git branch -D pages-tmp >/dev/null
