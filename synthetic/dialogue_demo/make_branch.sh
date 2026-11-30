#!/usr/bin/env bash
# Make a throwaway coresoftware clone with one injected commit for the
# dialogue demo (see README.md in this folder).
#
#   synthetic/dialogue_demo/make_branch.sh [SOURCE_CHECKOUT]
#
# SOURCE_CHECKOUT defaults to $STDIAG_CORESOFTWARE, else ./coresoftware. The
# clone goes to runs/_demo_coresoftware (git-ignored). Its remote is removed
# so the injected branch cannot be pushed, and your checkout is not changed.
# The change itself is made by inject_change.py. Printed paths are relative
# to the repository root; run the demo commands from there.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
SOURCE="$(cd "${1:-${STDIAG_CORESOFTWARE:-$ROOT/coresoftware}}" && pwd)"
cd "$ROOT"
CLONE="runs/_demo_coresoftware"
BRANCH_NAME="demo-stave-shift"

if [[ -e "$CLONE" ]]; then
  echo "ERROR: $CLONE already exists; remove it first: rm -rf $CLONE" >&2
  exit 1
fi

git clone --quiet --template= "$SOURCE" "$CLONE"   # no hook templates
git -C "$CLONE" remote remove origin
BASE="$(git -C "$CLONE" rev-parse HEAD)"

git -C "$CLONE" switch --quiet -c "$BRANCH_NAME"
"${PYTHON:-python3}" "synthetic/dialogue_demo/inject_change.py" "$CLONE"
git -C "$CLONE" add offline/packages/trackbase/AlignmentTransformation.cc
GIT_AUTHOR_NAME="SAGA demo" GIT_AUTHOR_EMAIL="demo@example.invalid" \
GIT_COMMITTER_NAME="SAGA demo" GIT_COMMITTER_EMAIL="demo@example.invalid" \
  git -C "$CLONE" commit --quiet --no-verify --no-gpg-sign \
    -m "Tidy MVTX sensor transform construction"
BRANCH="$(git -C "$CLONE" rev-parse HEAD)"

echo "Demo clone: $CLONE (no remote)"
git -C "$CLONE" log --oneline "$BASE..$BRANCH"
echo
echo "Paste these lines in the repository root (the demo passes"
echo "--repo \$DEMO_REPO, so your STDIAG_CORESOFTWARE stays as it is):"
echo "DEMO_REPO=$CLONE"
echo "BASE=$BASE"
echo "BRANCH=$BRANCH"
