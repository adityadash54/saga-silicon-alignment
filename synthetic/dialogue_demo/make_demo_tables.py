#!/usr/bin/env python3
"""Fit tables for the dialogue demo cases (see inject_change.py).

stave: Iter0 is the reference; Iter1 has every chip of MVTX layer 1
       stave 4 shifted by +10 um in local z, the signature of the stave
       commit (a global z translation of that stave's sensors). Layer,
       stave and offset are taken from inject_change.py.
pcut:  Iter1 has the MakeMilleFiles momentum cut applied to p instead of
       pT (MACRO_PT_CUT_GEV, the value the macro sets). Entries and widths
       per chip come from the toy model in pcut_scales(): a predicted
       signature, not a measurement.

Usage:
  python -m synthetic.dialogue_demo.make_demo_tables [--case stave|pcut]
      [--out-dir DIR] [--seed N]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from synthetic.dialogue_demo.inject_change import LAYER, OFFSET_MM, STAVE
from synthetic.make_synthetic_fit_tables import (GEOMETRY, NOMINAL_SIGMA_MM,
                                                 build_tables)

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

# --- pcut toy model --------------------------------------------------------
# Tracks: dN/dpT ~ pT exp(-pT / 0.2 GeV) (mean 0.4 GeV), eta flat in
# |eta| < 2.5, vertex z Gaussian with sigma 10 cm, straight lines in r-z.
# A track counts if it crosses MVTX layers 0 and 2 and INTT layers 3 and 6
# inside their half-lengths. The reference keeps pT >= cut, the comparison
# p = pT cosh(eta) >= cut. Width per chip: intrinsic (NOMINAL_SIGMA_MM)
# plus multiple scattering in quadrature, theta0 from the PDG formula
# for pions; r-phi gets lever * theta0 / sin(theta), z gets
# lever * theta0 / sin^2(theta); the width is a +-2 sigma core fit of the
# track mixture, like the real fits. Radii and lengths are approximate
# public values; the INTT sensor order along z is assumed.
MACRO_PT_CUT_GEV = 0.65
TOY_TRACKS = 1_000_000
PION_MASS_GEV = 0.13957
PT_SLOPE_GEV = 0.2
ETA_MAX = 2.5
VERTEX_SIGMA_CM = 10.0
RADIUS_CM = {0: 2.46, 1: 3.23, 2: 3.99, 3: 7.19, 4: 7.75, 5: 9.68, 6: 10.26}
HALF_LENGTH_CM = {"MVTX": 13.5, "INTT": 22.8}
MVTX_CHIP_LENGTH_CM = 3.0
INTT_INNER_SENSOR_CM = 12.8  # |z| < this: inner sensors (chips 1, 2)
# x/X0 per layer and an effective lever arm (mm) for the biased residual.
MATERIAL = {"MVTX": (0.003, 4.0), "INTT": (0.011, 10.0)}
CORE_SIGMAS = 2.0
CORE_STD_RATIO = 0.8796  # std of a Gaussian cut at +-2 sigma


def core_sigma(widths: np.ndarray, rng: np.random.Generator) -> float:
    """Sigma of a +-2 sigma iterative core fit to a Gaussian mixture."""
    residuals = rng.normal(0.0, 1.0, widths.size) * widths
    sigma = residuals.std()
    for _ in range(20):
        core = residuals[np.abs(residuals) < CORE_SIGMAS * sigma]
        sigma = core.std() / CORE_STD_RATIO
    return float(sigma)


def chip_mask(detector: str, chip: int, z_hit: np.ndarray) -> np.ndarray:
    if detector == "MVTX":
        centre = (chip - 4) * MVTX_CHIP_LENGTH_CM
        return np.abs(z_hit - centre) < MVTX_CHIP_LENGTH_CM / 2
    inner = abs(z_hit) < INTT_INNER_SENSOR_CM
    positive = z_hit > 0
    return ((np.abs(z_hit) < HALF_LENGTH_CM["INTT"])
            & (positive == (chip >= 2)) & (inner == (chip in (1, 2))))


def pcut_scales(seed: int = 1) -> dict:
    """(detector, layer, chip) -> (entries scale, {coord: width scale})."""
    rng = np.random.default_rng(seed)
    pt = rng.gamma(2.0, PT_SLOPE_GEV, TOY_TRACKS)
    eta = rng.uniform(-ETA_MAX, ETA_MAX, TOY_TRACKS)
    z_vertex = rng.normal(0.0, VERTEX_SIGMA_CM, TOY_TRACKS)
    p = pt * np.cosh(eta)
    beta = p / np.sqrt(p * p + PION_MASS_GEV ** 2)
    sin_theta = 1.0 / np.cosh(eta)
    accepted = np.ones(TOY_TRACKS, dtype=bool)
    for layer, detector in ((0, "MVTX"), (2, "MVTX"), (3, "INTT"),
                            (6, "INTT")):
        z_hit = z_vertex + RADIUS_CM[layer] * np.sinh(eta)
        accepted &= np.abs(z_hit) < HALF_LENGTH_CM[detector]
    selected = {"reference": accepted & (pt >= MACRO_PT_CUT_GEV),
                "comparison": accepted & (p >= MACRO_PT_CUT_GEV)}

    scales = {}
    for detector, (layers, _, chips) in GEOMETRY.items():
        thickness, lever_mm = MATERIAL[detector]
        path = thickness / sin_theta
        theta0 = (0.0136 / (beta * p) * np.sqrt(path)
                  * (1 + 0.038 * np.log(path)))
        scattering = {"rphi": lever_mm * theta0 / sin_theta,
                      "z": lever_mm * theta0 / sin_theta ** 2}
        for layer in layers:
            z_hit = z_vertex + RADIUS_CM[layer] * np.sinh(eta)
            for chip in range(chips):
                on_chip = chip_mask(detector, chip, z_hit)
                reference = on_chip & selected["reference"]
                comparison = on_chip & selected["comparison"]
                widths = {}
                for coord, term in scattering.items():
                    intrinsic2 = NOMINAL_SIGMA_MM[(detector, coord)] ** 2
                    width = {name: core_sigma(
                                 np.sqrt(intrinsic2 + term[mask] ** 2), rng)
                             for name, mask in (("reference", reference),
                                                ("comparison", comparison))}
                    widths[coord] = width["comparison"] / width["reference"]
                scales[(detector, layer, chip)] = (
                    comparison.sum() / reference.sum(), widths)
    return scales


def pcut_injections() -> list[dict]:
    injections = []
    for (detector, layer, chip), (entries, widths) in pcut_scales().items():
        for coord, width in widths.items():
            injections.append(dict(
                name=f"pcut_{detector}_L{layer}_chip{chip}_{coord}",
                labels=["Iter1"], detector=detector, layer=layer,
                staves=None, chips=[chip], coord=coord,
                entries_scale=round(float(entries), 3),
                sigma_scale=round(float(width), 3),
                description=f"momentum cut on p instead of pT >= "
                            f"{MACRO_PT_CUT_GEV} GeV (toy model)"))
    return injections


def shown(path: Path) -> Path:
    """The path relative to the repository root, so no local path prints."""
    try:
        return path.resolve().relative_to(REPO_ROOT)
    except ValueError:
        return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--case", choices=("stave", "pcut"), default="stave")
    parser.add_argument("--out-dir", type=Path,
                        help="default: output/ (stave), output/pcut/ (pcut)")
    # Seed 5: for the stave case only the injected stave is flagged (other
    # seeds add a few entries-test flags from Poisson fluctuations, which is
    # realistic noise but gives the triage extra findings).
    parser.add_argument("--seed", type=int, default=5)
    args = parser.parse_args()

    out_dir = args.out_dir or (HERE / "output" if args.case == "stave"
                               else HERE / "output" / "pcut")
    injections = INJECTIONS if args.case == "stave" else pcut_injections()
    out_dir.mkdir(parents=True, exist_ok=True)
    for label, table in build_tables(args.seed, injections, LABELS).items():
        path = out_dir / f"residual_fits_{label}.csv"
        table.to_csv(path, index=False)
        print(f"Wrote {shown(path)} ({len(table)} rows)")
    frame = pd.DataFrame([{key: value for key, value in injection.items()
                           if key != "labels"}
                          | {"labels": ";".join(injection["labels"])}
                          for injection in injections])
    frame.to_csv(out_dir / "injections.csv", index=False)
    print(f"Wrote {shown(out_dir / 'injections.csv')}")


if __name__ == "__main__":
    main()
