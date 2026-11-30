#!/usr/bin/env python3
"""Fit tables for the dialogue demo: one injected stave misalignment.

Iter0 is the reference; Iter1 has every chip of MVTX layer 1 stave 4
shifted by +10 um in local z, the signature of the commit that
inject_change.py makes (a global z translation of that stave's sensors).
Layer, stave and offset are taken from inject_change.py.

Usage:
  python -m synthetic.dialogue_demo.make_demo_tables [--out-dir DIR] [--seed N]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from synthetic.dialogue_demo.inject_change import LAYER, OFFSET_MM, STAVE
from synthetic.make_synthetic_fit_tables import build_tables

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
LABELS = {"Iter0": "ntuple_list1.txt", "Iter1": "ntuple_list2.txt"}
INJECTIONS = [
    dict(name="stave_shift_z", labels=["Iter1"], detector="MVTX",
         layer=LAYER, staves=[STAVE], chips=None, coord="z",
         offset_mm=OFFSET_MM,
         description=f"MVTX layer {LAYER} stave {STAVE} displaced "
                     f"+{OFFSET_MM * 1000:.0f} um in global z (= local z) "
                     "by the injected coresoftware commit"),
]


def shown(path: Path) -> Path:
    """The path relative to the repository root, so no local path prints."""
    try:
        return path.resolve().relative_to(REPO_ROOT)
    except ValueError:
        return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out-dir", type=Path, default=HERE / "output")
    # Seed 5: only the injected stave is flagged (other seeds add a few
    # entries-test flags from Poisson fluctuations, which is realistic noise
    # but gives the triage extra findings).
    parser.add_argument("--seed", type=int, default=5)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for label, table in build_tables(args.seed, INJECTIONS, LABELS).items():
        path = args.out_dir / f"residual_fits_{label}.csv"
        table.to_csv(path, index=False)
        print(f"Wrote {shown(path)} ({len(table)} rows)")
    injections = pd.DataFrame([{key: value for key, value in injection.items()
                                if key != "labels"}
                               | {"labels": ";".join(injection["labels"])}
                               for injection in INJECTIONS])
    injections.to_csv(args.out_dir / "injections.csv", index=False)
    print(f"Wrote {shown(args.out_dir / 'injections.csv')}")


if __name__ == "__main__":
    main()
