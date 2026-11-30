#!/usr/bin/env bash
# Make a throwaway coresoftware clone with the dialogue demo's injected
# commits (see README.md in this folder).
#
#   synthetic/dialogue_demo/make_branch.sh [--case stave|pcut] [SOURCE_CHECKOUT]
#
# --case stave (default): one commit, an MVTX stave misalignment.
# --case pcut: three commits, a decoy, the MakeMilleFiles p-instead-of-pT
# cut, and an out-of-scope TPC comment.
# SOURCE_CHECKOUT defaults to $STDIAG_CORESOFTWARE, else ./coresoftware. The
# clone goes to runs/_demo_coresoftware_<case> (git-ignored). Its remote is
# removed so the injected branch cannot be pushed, and your checkout is not
# changed. The changes themselves are made by inject_change.py. Printed
# paths are relative to the repository root; run the demo commands from
# there.
set -euo pipefail

CASE="stave"
if [[ "${1:-}" == "--case" ]]; then
  CASE="${2:?--case needs stave or pcut}"
  shift 2
fi
case "$CASE" in
  stave) BRANCH_NAME="demo-stave-shift" ;;
  pcut)  BRANCH_NAME="demo-pcut" ;;
  *) echo "ERROR: unknown case '$CASE' (stave or pcut)" >&2; exit 1 ;;
esac

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
SOURCE="$(cd "${1:-${STDIAG_CORESOFTWARE:-$ROOT/coresoftware}}" && pwd)"
cd "$ROOT"
CLONE="runs/_demo_coresoftware_$CASE"
PY="${PYTHON:-python3}"
INJECT="synthetic/dialogue_demo/inject_change.py"

if [[ -e "$CLONE" ]]; then
  echo "ERROR: $CLONE already exists; remove it first: rm -rf $CLONE" >&2
  exit 1
fi

PLAN="$("$PY" "$INJECT" --list "$CASE")"

git clone --quiet --template= "$SOURCE" "$CLONE"   # no hook templates
git -C "$CLONE" remote remove origin
BASE="$(git -C "$CLONE" rev-parse HEAD)"

git -C "$CLONE" switch --quiet -c "$BRANCH_NAME"
while IFS=$'\t' read -r index path subject; do
  "$PY" "$INJECT" "$CLONE" --case "$CASE" --commit "$index"
  git -C "$CLONE" add -- "$path"
  GIT_AUTHOR_NAME="SAGA demo" GIT_AUTHOR_EMAIL="demo@example.invalid" \
  GIT_COMMITTER_NAME="SAGA demo" GIT_COMMITTER_EMAIL="demo@example.invalid" \
    git -C "$CLONE" commit --quiet --no-verify --no-gpg-sign -m "$subject"
done <<< "$PLAN"
BRANCH="$(git -C "$CLONE" rev-parse HEAD)"

echo "Demo clone: $CLONE (no remote)"
git -C "$CLONE" log --oneline "$BASE..$BRANCH"
echo
echo "Paste these lines in the repository root (the demo passes"
echo "--repo \$DEMO_REPO, so your STDIAG_CORESOFTWARE stays as it is):"
echo "DEMO_REPO=$CLONE"
echo "BASE=$BASE"
echo "BRANCH=$BRANCH"
