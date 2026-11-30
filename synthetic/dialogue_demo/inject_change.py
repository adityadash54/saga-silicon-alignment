#!/usr/bin/env python3
"""Insert the dialogue demo's commits into a coresoftware clone.

  python3 synthetic/dialogue_demo/inject_change.py CLONE [--case CASE] [--commit N]
  python3 synthetic/dialogue_demo/inject_change.py --list CASE

Cases (make_branch.sh makes one git commit per entry, in order):
  stave  one commit: MVTX layer LAYER, stave STAVE moved by OFFSET_MM in
         global z in AlignmentTransformation.cc (the starter check).
  pcut   three commits: a harmless constant-field seed change in
         PHActsTrkFitter.cc (decoy), the MakeMilleFiles pT cut applied to
         the total momentum p (the bug), and a comment in a TPC file (out of
         the experts' scope).

Without --commit every commit of the case is applied (no git commits are
made); --list prints "index<TAB>path<TAB>subject" per commit for
make_branch.sh. Each edit is found by a single-line anchor; only these
anchors and the demo's own lines are kept here, no coresoftware code.
Standard library only, so it runs without the project on PYTHONPATH.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

# --- stave: MVTX stave misalignment (starter check) -----------------------
TARGET = "offline/packages/trackbase/AlignmentTransformation.cc"
LAYER = 1
STAVE = 4
OFFSET_MM = 0.010

# Where to insert: the first surface lookup after the MVTX case label, and
# the include list.
CASE_MARKER = "TrkrDefs::mvtxId"
SURFACE_LINE = "surf = surfMaps.getSiliconSurface(hitsetkey);"
INCLUDE_AFTER = '#include "ActsGeometry.h"'
INCLUDE = '#include "MvtxDefs.h"\n'
INJECTED = (
    "\n"
    f"      if (TrkrDefs::getLayer(hitsetkey) == {LAYER} && "
    f"MvtxDefs::getStaveId(hitsetkey) == {STAVE})\n"
    "      {\n"
    f"        millepedeTranslation(2) += {OFFSET_MM:.3f};  // mm\n"
    "      }\n")

# --- pcut: MakeMilleFiles momentum cut on p instead of pT -----------------
# Decoy: the constant-field seed momentum gets the exact speed of light
# (a 0.07% change, used only with a constant field; q/p is free in the fit).
FIELD_FILE = "offline/packages/trackreco/PHActsTrkFitter.cc"
FIELD_ANCHOR = ("float pt = fabs(1. / tpcseed->get_qOverR()) * (0.3 / 100)"
                " * fieldstrength;")
FIELD_NEW = ("float pt = fabs(1. / tpcseed->get_qOverR()) * "
             "(0.299792458 / 100) * fieldstrength;")
# The bug: the pT cut is applied to the total momentum, so forward tracks
# with pT below the cut but p = pT cosh(eta) above it now pass.
CUT_FILE = "offline/packages/TrackerMillepedeAlignment/MakeMilleFiles.cc"
CUT_ANCHOR = "const bool failsPt = track->get_pt() < m_minPt;"
CUT_NEW = "const bool failsPt = track->get_p() < m_minPt;"
# Out of scope: a comment in the TPC clusterizer.
TPC_FILE = "offline/packages/tpc/TpcClusterizer.cc"
TPC_ANCHOR = "// Terra incognita...."
TPC_NEW = "// Terra incognita.... (local helpers of the clusterizer)"


class InjectError(Exception):
    pass


def inject(text: str) -> str:
    """The AlignmentTransformation.cc text with the stave shift inserted."""
    lines = text.splitlines(keepends=True)
    case = next((n for n, line in enumerate(lines) if CASE_MARKER in line),
                None)
    if case is None:
        raise InjectError(f"no '{CASE_MARKER}' case found")
    surface = next((n for n in range(case, len(lines))
                    if lines[n].strip() == SURFACE_LINE), None)
    if surface is None:
        raise InjectError(f"no '{SURFACE_LINE}' after the MVTX case")
    lines.insert(surface + 1, INJECTED)
    if INCLUDE not in lines:
        include = next((n for n, line in enumerate(lines)
                        if line.strip() == INCLUDE_AFTER), None)
        if include is None:
            raise InjectError(f"no '{INCLUDE_AFTER}' line found")
        lines.insert(include + 1, INCLUDE)
    return "".join(lines)


def replace_line(text: str, anchor: str, new: str) -> str:
    """Replace the one line equal to anchor (ignoring indentation)."""
    lines = text.splitlines(keepends=True)
    found = [n for n, line in enumerate(lines) if line.strip() == anchor]
    if len(found) != 1:
        raise InjectError(f"expected one line '{anchor}', found {len(found)}")
    line = lines[found[0]]
    indent = line[:len(line) - len(line.lstrip())]
    ending = line[len(line.rstrip("\r\n")):]
    lines[found[0]] = indent + new + ending
    return "".join(lines)


@dataclass(frozen=True)
class Commit:
    path: str
    subject: str
    edit: Callable[[str], str]
    role: str


CASES = {
    "stave": [
        Commit(TARGET, "Tidy MVTX sensor transform construction", inject,
               f"MVTX layer {LAYER} stave {STAVE} z offset "
               f"{OFFSET_MM * 1000:.0f} um"),
    ],
    "pcut": [
        Commit(FIELD_FILE,
               "Use the exact speed of light in the constant-field seed "
               "momentum",
               lambda text: replace_line(text, FIELD_ANCHOR, FIELD_NEW),
               "decoy: constant-field seed momentum"),
        Commit(CUT_FILE, "Tidy the MakeMilleFiles track selection",
               lambda text: replace_line(text, CUT_ANCHOR, CUT_NEW),
               "bug: momentum cut on p instead of pT"),
        Commit(TPC_FILE, "Clarify a comment in the TPC clusterizer",
               lambda text: replace_line(text, TPC_ANCHOR, TPC_NEW),
               "out of scope: TPC comment"),
    ],
}


def apply(clone: Path, commit: Commit) -> None:
    path = clone / commit.path
    if not path.is_file():
        sys.exit(f"ERROR: {path} not found")
    try:
        path.write_text(commit.edit(path.read_text()))
    except InjectError as error:
        sys.exit(f"ERROR: {path}: {error}. The file differs from what the "
                 "demo expects; make the change by hand (see README.md).")
    print(f"Injected ({commit.role}) into {commit.path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("clone", nargs="?", type=Path,
                        help="coresoftware clone to edit")
    parser.add_argument("--case", choices=sorted(CASES), default="stave")
    parser.add_argument("--commit", type=int,
                        help="apply only this commit (0-based)")
    parser.add_argument("--list", metavar="CASE", choices=sorted(CASES),
                        help="print index, path and subject per commit")
    args = parser.parse_args()

    if args.list:
        for index, commit in enumerate(CASES[args.list]):
            print(f"{index}\t{commit.path}\t{commit.subject}")
        return
    if args.clone is None:
        parser.error("CLONE is required unless --list is given")
    commits = CASES[args.case]
    if args.commit is not None:
        if not 0 <= args.commit < len(commits):
            parser.error(f"--commit must be 0-{len(commits) - 1} for "
                         f"case '{args.case}'")
        commits = [commits[args.commit]]
    for commit in commits:
        apply(args.clone, commit)


if __name__ == "__main__":
    main()
