#!/usr/bin/env python3
"""Cross-match the flags of three inputs compared pairwise (no AI).

compare_runs.py compares two inputs at a time. For three inputs A, B and C
give this script the three pairwise flags tables (A vs B, A vs C, B vs C,
each in either orientation). It matches every row on (detector, layer,
stave, chip, coord) and decides which input differs from the other two:

  pairs flagged               attribution
  none                        unchanged
  X-Y and X-Z, not Y-Z        X differs
  all three                   all differ
  only X-Y                    only X_vs_Y   (not consistent: e.g. a change
                                             near the thresholds, or one
                                             split over two steps)
  any pair unknown            undetermined

A pair is unknown for a row when the row is not flagged there and not
comparable (a fit failed or the row is missing in one input), so its mean
and width were not tested. An unknown pair could change the attribution,
so the row is reported as undetermined, not guessed.

Checks before anything is written: three distinct labels with every pair
given once; each label's fit values agree in the two tables that contain
it (the same residual_fits CSV was used); VERTEX bin edges agree; and, if
the summary_<A>_vs_<B>.json files sit next to the flags files, the three
comparisons used the same criteria. Failed agreement checks are warnings.

Runs entirely locally: reads the flags CSVs (and summary JSONs) only,
imports no network libraries and sends nothing anywhere.

Usage:
  python -m stdiag.cross_pairs runs/A_vs_B/flags_A_vs_B.csv \\
      runs/A_vs_C/flags_A_vs_C.csv runs/B_vs_C/flags_B_vs_C.csv \\
      [--out-dir DIR] [--ignore-entries]
Labels A, B, C are taken in order of appearance (reference and comparison
of the first file, then the remaining label). Writes cross_<A>_<B>_<C>.csv
(one row per key) and cross_<A>_<B>_<C>.md (counts and per-stave groups)
to DIR, default runs/cross_<A>_<B>_<C> (created if needed; only these two
files are replaced, nothing is deleted).
--ignore-entries counts only the mean and width tests, e.g. when the inputs
have very different statistics and the raw entries test flags almost every
row (or rerun compare_runs with --entries-normalization detector).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from stdiag import paths
from stdiag.compare_runs import (BIN_COLUMNS, KEY_COLUMNS, markdown_table,
                                 row_level, sanitize_for_filename)

REQUIRED_COLUMNS = ["reference_label", "comparison_label", *KEY_COLUMNS,
                    "comparable", "flag_mean", "flag_width", "flag_entries",
                    "reason"]
# Per-input fit values that must be identical wherever the same input
# appears (flags column = f"{name}_{side}" or f"{name}_{side}_mm").
CHECKED_FIT_VALUES = ["entries", "fit_status", "mu", "sigma"]
LEVELS = ["chip", "stave", "vertex"]
MAX_GROUPS = 300  # per-stave groups listed in the Markdown report


def load_flags(path: Path) -> pd.DataFrame:
    """Read one compare_runs flags table and check it is a single pair."""
    if not path.is_file():
        sys.exit(f"ERROR: {path} does not exist")
    flags = pd.read_csv(path, dtype={
        "reference_label": str, "comparison_label": str, "detector": str,
        "coord": str, "reason": str, "fit_status_1": str,
        "fit_status_2": str})
    missing = [column for column in REQUIRED_COLUMNS
               if column not in flags.columns]
    if missing:
        sys.exit(f"ERROR: {path} is not a compare_runs flags table "
                 f"(missing columns {missing})")
    if flags.empty:
        sys.exit(f"ERROR: {path} has no rows")
    if len(flags[["reference_label", "comparison_label"]]
           .drop_duplicates()) != 1:
        sys.exit(f"ERROR: {path} holds more than one comparison")
    if flags.duplicated(KEY_COLUMNS).any():
        sys.exit(f"ERROR: {path} has duplicate (detector, layer, stave, "
                 "chip, coord) rows")
    for column in ["comparable", "flag_mean", "flag_width", "flag_entries"]:
        flags[column] = flags[column].astype(bool)
    flags["reason"] = flags["reason"].fillna("")
    return flags


def pair_of(flags: pd.DataFrame) -> tuple[str, str]:
    return (flags["reference_label"].iloc[0], flags["comparison_label"].iloc[0])


def pair_stem(pair: tuple[str, str]) -> str:
    return f"{pair[0]}_vs_{pair[1]}"


def order_labels(pairs: list[tuple[str, str]]) -> list[str]:
    """The three labels in order of appearance; exit unless the pairs are
    exactly A-B, A-C and B-C (each once, either orientation)."""
    labels: list[str] = []
    for pair in pairs:
        for label in pair:
            if label not in labels:
                labels.append(label)
    unordered = {frozenset(pair) for pair in pairs}
    if (len(pairs) != 3 or len(labels) != 3 or len(unordered) != 3
            or any(len(pair) != 2 for pair in unordered)):
        sys.exit("ERROR: give the three pairwise flags tables of exactly three "
                 "inputs (A vs B, A vs C, B vs C, each once); got "
                 + ", ".join(pair_stem(pair) for pair in pairs))
    return labels


def pair_states(flags: pd.DataFrame, ignore_entries: bool) -> pd.Series:
    """flagged / unchanged / unknown for every row of one pair."""
    tests = ["flag_mean", "flag_width"] + ([] if ignore_entries
                                           else ["flag_entries"])
    flagged = flags[tests].any(axis=1)
    return pd.Series(np.select([flagged, flags["comparable"]],
                               ["flagged", "unchanged"], default="unknown"),
                     index=flags.index)


def attribute(states: dict[tuple[str, str], str]) -> str:
    """Attribution of one row from its state in each of the three pairs."""
    if any(state == "unknown" for state in states.values()):
        return "undetermined"
    flagged = [pair for pair, state in states.items() if state == "flagged"]
    if not flagged:
        return "unchanged"
    if len(flagged) == 3:
        return "all differ"
    if len(flagged) == 1:
        return f"only {pair_stem(flagged[0])}"
    (label,) = set(flagged[0]) & set(flagged[1])
    return f"{label} differs"


def side_columns(flags: pd.DataFrame, side: str) -> dict[str, str]:
    """Flags column of each checked fit value for side '1' or '2'."""
    columns = {}
    for name in CHECKED_FIT_VALUES:
        for column in (f"{name}_{side}_mm", f"{name}_{side}"):
            if column in flags.columns:
                columns[name] = column
                break
    return columns


def label_consistency(label: str, tables: list[pd.DataFrame]) -> str | None:
    """Warn if one input's fit values differ between the two tables that
    contain it (they should come from the same residual_fits CSV)."""
    views = []
    for flags in tables:
        side = "1" if flags["reference_label"].iloc[0] == label else "2"
        columns = side_columns(flags, side)
        views.append(flags[KEY_COLUMNS + list(columns.values())].rename(
            columns={column: name for name, column in columns.items()}))
    merged = views[0].merge(views[1], on=KEY_COLUMNS, suffixes=("_a", "_b"))
    mismatch = pd.Series(False, index=merged.index)
    for name in CHECKED_FIT_VALUES:
        if f"{name}_a" not in merged or f"{name}_b" not in merged:
            continue
        a, b = merged[f"{name}_a"], merged[f"{name}_b"]
        if name == "fit_status":
            mismatch |= a.fillna("missing") != b.fillna("missing")
        else:
            a, b = a.astype(float), b.astype(float)
            mismatch |= ~np.isclose(a, b, rtol=1e-9, atol=0.0, equal_nan=True)
    if mismatch.any():
        return (f"{label}: {int(mismatch.sum())} of {len(merged)} rows have "
                "different fit values in its two comparisons; were they made "
                "from the same residual_fits CSV?")
    return None


def summary_path_for(flags_path: Path) -> Path:
    name = flags_path.name
    if name.startswith("flags_"):
        name = "summary_" + name[len("flags_"):]
    return flags_path.with_name(Path(name).with_suffix(".json").name)


def criteria_consistency(flags_paths: list[Path]) -> list[str]:
    """Compare the criteria of the three comparisons, where summaries exist."""
    criteria = {}
    notes = []
    for path in flags_paths:
        summary = summary_path_for(path)
        if not summary.is_file():
            notes.append(f"no {summary.name} next to {path.name}: its criteria "
                         "could not be checked")
            continue
        criteria[path.name] = json.loads(summary.read_text()).get("criteria", {})
    values = list(criteria.values())
    if len(values) > 1 and any(value != values[0] for value in values[1:]):
        keys = sorted({key for value in values for key in value
                       if len({json.dumps(other.get(key), sort_keys=True)
                               for other in values}) > 1})
        notes.append("the comparisons used different criteria ("
                     + ", ".join(keys) + "); their flags are not on the "
                     "same footing")
    return notes


def cross_table(tables: list[pd.DataFrame], ignore_entries: bool
                ) -> tuple[pd.DataFrame, list[str]]:
    """One row per key with each pair's state and the attribution."""
    pairs = [pair_of(flags) for flags in tables]
    merged = None
    for pair, flags in zip(pairs, tables):
        stem = pair_stem(pair)
        part = flags[KEY_COLUMNS].copy()
        part[f"state_{stem}"] = pair_states(flags, ignore_entries)
        part[f"reason_{stem}"] = flags["reason"]
        for column in ("delta_mu_mm", "sigma_rel"):
            if column in flags.columns:
                part[f"{column}_{stem}"] = flags[column]
        for column in BIN_COLUMNS:
            part[f"{column}_{stem}"] = flags.get(column, np.nan)
        merged = part if merged is None else merged.merge(
            part, on=KEY_COLUMNS, how="outer")

    warnings = []
    for pair in pairs:
        stem = pair_stem(pair)
        absent = merged[f"state_{stem}"].isna()
        merged.loc[absent, f"state_{stem}"] = "unknown"
        merged.loc[absent, f"reason_{stem}"] = "absent from this comparison"
        if absent.any():
            warnings.append(f"{int(absent.sum())} rows are absent from "
                            f"{stem}; they are undetermined")

    for column in BIN_COLUMNS:
        edges = merged[[f"{column}_{pair_stem(pair)}" for pair in pairs]]
        spread = edges.max(axis=1) - edges.min(axis=1)
        conflicting = spread.fillna(0.0).abs() > 1e-9
        if conflicting.any():
            warnings.append(f"{int(conflicting.sum())} rows have different "
                            f"{column} in the three comparisons: the same "
                            "chip number is not the same bin")
        merged[column] = edges.bfill(axis=1).iloc[:, 0]
        merged = merged.drop(columns=list(edges.columns))

    state_columns = [f"state_{pair_stem(pair)}" for pair in pairs]
    merged["attribution"] = [
        attribute(dict(zip(pairs, states)))
        for states in merged[state_columns].itertuples(index=False)]
    merged.insert(len(KEY_COLUMNS), "level", row_level(merged))
    leading = KEY_COLUMNS + ["level"] + BIN_COLUMNS + ["attribution"]
    merged = merged[leading + [column for column in merged.columns
                               if column not in leading]]
    return merged.sort_values(KEY_COLUMNS).reset_index(drop=True), warnings


def attribution_order(labels: list[str], pairs: list[tuple[str, str]]
                      ) -> list[str]:
    return ([f"{label} differs" for label in labels] + ["all differ"]
            + [f"only {pair_stem(pair)}" for pair in pairs]
            + ["undetermined", "unchanged"])


def compress(numbers: list[int]) -> str:
    """[0, 1, 2, 5] -> '0-2, 5'."""
    numbers = sorted(set(numbers))
    ranges = []
    for number in numbers:
        if ranges and number == ranges[-1][1] + 1:
            ranges[-1][1] = number
        else:
            ranges.append([number, number])
    return ", ".join(str(low) if low == high else f"{low}-{high}"
                     for low, high in ranges)


def build_report(cross: pd.DataFrame, labels: list[str],
                 pairs: list[tuple[str, str]], flags_paths: list[Path],
                 ignore_entries: bool, warnings: list[str]) -> str:
    order = attribution_order(labels, pairs)
    tests = "mean, width" + ("" if ignore_entries else ", entries")
    lines = [f"# Cross-pair comparison: {', '.join(labels)}", "",
             f"Tests counted as a flag: {tests}. No AI; made by "
             "stdiag/cross_pairs.py from the flags tables below.", ""]

    pair_rows = []
    for pair, path in zip(pairs, flags_paths):
        states = cross[f"state_{pair_stem(pair)}"].value_counts()
        pair_rows.append([pair_stem(pair), path.name,
                          int(states.get("flagged", 0)),
                          int(states.get("unchanged", 0)),
                          int(states.get("unknown", 0))])
    lines += ["## Comparisons", "",
              markdown_table(["pair", "flags file", "flagged", "unchanged",
                              "unknown"], pair_rows), ""]

    lines += ["## Rule", "",
              markdown_table(["pairs flagged", "attribution"], [
                  ["none", "unchanged"],
                  ["X-Y and X-Z, not Y-Z", "X differs"],
                  ["all three", "all differ"],
                  ["only X-Y", "only X_vs_Y (not consistent)"],
                  ["any pair unknown (not comparable, not flagged)",
                   "undetermined"]]), ""]

    counts = (cross.groupby(["attribution", "level"]).size()
              .unstack(fill_value=0).reindex(columns=LEVELS, fill_value=0))
    by_detector = (cross.groupby(["attribution", "detector"]).size()
                   .unstack(fill_value=0))
    detectors = list(by_detector.columns)
    rows = []
    for attribution in order:
        if attribution not in counts.index:
            continue
        rows.append([attribution, *(int(counts.loc[attribution, level])
                                    for level in LEVELS),
                     *(int(by_detector.loc[attribution, detector])
                       for detector in detectors),
                     int(counts.loc[attribution].sum())])
    lines += ["## Attribution counts", "",
              markdown_table(["attribution", *LEVELS, *detectors, "total"],
                             rows), ""]

    changed = cross.loc[cross["attribution"] != "unchanged"]
    groups = []
    for (detector, layer, stave, coord, attribution), group in changed.groupby(
            ["detector", "layer", "stave", "coord", "attribution"]):
        groups.append([order.index(attribution), detector, int(layer),
                       int(stave), coord, attribution, len(group),
                       compress(group["chip"].astype(int).tolist())])
    groups.sort()
    lines += ["## Groups (detector, layer, stave, coord)", "",
              "Rows other than unchanged, grouped per stave/ladder and "
              "coordinate; chip -1 is the whole-stave row, VERTEX rows use "
              "chip as the bin number.", ""]
    if groups:
        lines.append(markdown_table(
            ["attribution", "detector", "layer", "stave", "coord", "rows",
             "chips"],
            [[attribution, detector, layer, stave, coord, rows, chips]
             for _, detector, layer, stave, coord, attribution, rows, chips
             in groups[:MAX_GROUPS]]))
        if len(groups) > MAX_GROUPS:
            lines += ["", f"... {len(groups) - MAX_GROUPS} more groups in the "
                      "CSV."]
    else:
        lines.append("None.")
    lines.append("")

    lines += ["## Warnings", ""]
    lines += [f"- {warning}" for warning in warnings] or ["None."]
    lines += ["", "## Next step", "",
              "For rows attributed to `X differs`, triage either comparison "
              "that contains X (both flag it) and ask the experts about the "
              "finding there; the other flagged comparison is a cross-check. "
              "`only X_vs_Y` rows are not consistent across the three "
              "comparisons: look at the numbers in the CSV before sending "
              "them on. `undetermined` rows had a fit that could not be "
              "compared in at least one pair.", ""]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("flags", nargs="+", type=Path,
                        help="the three flags_<X>_vs_<Y>.csv files")
    parser.add_argument("--out-dir", type=Path,
                        help="output folder (default runs/cross_<A>_<B>_<C>)")
    parser.add_argument("--ignore-entries", action="store_true",
                        help="count only the mean and width tests")
    args = parser.parse_args()
    if len(args.flags) != 3:
        sys.exit("ERROR: give exactly three flags tables "
                 "(A vs B, A vs C, B vs C)")

    tables = [load_flags(path) for path in args.flags]
    pairs = [pair_of(flags) for flags in tables]
    labels = order_labels(pairs)

    warnings = criteria_consistency(args.flags)
    for label in labels:
        containing = [flags for flags, pair in zip(tables, pairs)
                      if label in pair]
        warning = label_consistency(label, containing)
        if warning:
            warnings.append(warning)
    cross, table_warnings = cross_table(tables, args.ignore_entries)
    warnings += table_warnings

    stem = "cross_" + "_".join(sanitize_for_filename(label) for label in labels)
    out_dir = args.out_dir or paths.RUNS_DIR / stem
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / f"{stem}.csv"
    report_path = out_dir / f"{stem}.md"
    cross.to_csv(csv_path, index=False)
    report_path.write_text(build_report(cross, labels, pairs, args.flags,
                                        args.ignore_entries, warnings))

    for warning in warnings:
        print(f"Warning: {warning}")
    counts = cross["attribution"].value_counts()
    print(", ".join(f"{attribution}: {int(counts[attribution])}"
                    for attribution in attribution_order(labels, pairs)
                    if attribution in counts.index)
          + f" -> {csv_path}, {report_path}")


if __name__ == "__main__":
    main()
