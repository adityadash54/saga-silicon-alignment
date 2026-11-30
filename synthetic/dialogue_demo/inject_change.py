#!/usr/bin/env python3
"""Insert the dialogue demo's stave misalignment into a coresoftware clone.

  python3 synthetic/dialogue_demo/inject_change.py CORESOFTWARE_CLONE

Edits TARGET in place (make_branch.sh then commits it): after the line
that gets the MVTX sensor surface, the translation of MVTX layer LAYER,
stave STAVE is moved by OFFSET_MM in global z, and MvtxDefs.h is included.
Only the lines below are written; no coresoftware code is kept in this
repository. Standard library only, so it runs without the project on
PYTHONPATH.
"""

from __future__ import annotations

import sys
from pathlib import Path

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


class InjectError(Exception):
    pass


def inject(text: str) -> str:
    """The file text with the change inserted."""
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


def main() -> None:
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    path = Path(sys.argv[1]) / TARGET
    if not path.is_file():
        sys.exit(f"ERROR: {path} not found")
    try:
        path.write_text(inject(path.read_text()))
    except InjectError as error:
        sys.exit(f"ERROR: {path}: {error}. The file differs from what the "
                 "demo expects; add the lines by hand (see README.md).")
    print(f"Injected MVTX layer {LAYER} stave {STAVE} z offset "
          f"{OFFSET_MM * 1000:.0f} um into {TARGET}")


if __name__ == "__main__":
    main()
