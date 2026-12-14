"""Cross-pair attribution of three inputs (stdiag/cross_pairs.py, no AI)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from stdiag.cross_pairs import attribute
from tests.conftest import run_module

AB, AC, BC = ("A", "B"), ("A", "C"), ("B", "C")


@pytest.mark.parametrize("states, expected", [
    (("unchanged", "unchanged", "unchanged"), "unchanged"),
    (("flagged", "flagged", "unchanged"), "A differs"),
    (("flagged", "unchanged", "flagged"), "B differs"),
    (("unchanged", "flagged", "flagged"), "C differs"),
    (("flagged", "flagged", "flagged"), "all differ"),
    (("unchanged", "flagged", "unchanged"), "only A_vs_C"),
    (("flagged", "flagged", "unknown"), "undetermined"),
    (("unknown", "unchanged", "unchanged"), "undetermined"),
])
def test_attribution_rule(states, expected):
    assert attribute(dict(zip((AB, AC, BC), states))) == expected


@pytest.fixture(scope="module")
def three_pairs(synthetic_outputs, tmp_path_factory) -> dict[str, Path]:
    """The synthetic Iter0/1/2 flags of all three pairs; Iter1 vs Iter2 is
    also written reversed (Iter2 vs Iter1) to test the orientation."""
    out = tmp_path_factory.mktemp("cross_pairs")
    tables = {label: str(synthetic_outputs / f"residual_fits_{label}.csv")
              for label in ("Iter0", "Iter1", "Iter2")}
    run_module("stdiag.compare_runs", tables["Iter0"], tables["Iter1"],
               tables["Iter2"], "--out-dir", str(out))
    run_module("stdiag.compare_runs", tables["Iter1"], tables["Iter2"],
               "--out-dir", str(out))
    run_module("stdiag.compare_runs", tables["Iter2"], tables["Iter1"],
               "--out-dir", str(out))
    return {stem: out / f"flags_{stem}.csv" for stem in (
        "Iter0_vs_Iter1", "Iter0_vs_Iter2", "Iter1_vs_Iter2",
        "Iter2_vs_Iter1")}


def cross(three_pairs, tmp_path, *extra: str,
          order=("Iter0_vs_Iter1", "Iter0_vs_Iter2", "Iter1_vs_Iter2")
          ) -> tuple[pd.DataFrame, str]:
    stdout = run_module("stdiag.cross_pairs",
                        *(str(three_pairs[stem]) for stem in order),
                        "--out-dir", str(tmp_path), *extra)
    (table,) = tmp_path.glob("cross_*.csv")
    return pd.read_csv(table, dtype={"detector": str, "coord": str}), stdout


def attributions(table: pd.DataFrame, query: str) -> set[str]:
    return set(table.query(query)["attribution"])


def test_injected_changes_are_attributed(three_pairs, tmp_path):
    """Injections of synthetic/make_synthetic_fit_tables.py: a change in one
    label is that label; one in Iter1 and Iter2 is Iter0 differing."""
    table, stdout = cross(three_pairs, tmp_path)
    assert "Warning" not in stdout
    expected = {
        # stave_shift_rphi, intt_sensor_shift, missing_ladder: Iter1 only
        "detector == 'MVTX' and layer == 1 and stave == 4 and coord == 'rphi'":
            "Iter1 differs",
        "detector == 'INTT' and layer == 4 and stave == 6 and chip == 1 "
        "and coord == 'rphi'": "Iter1 differs",
        "detector == 'INTT' and layer == 5 and stave == 9": "Iter1 differs",
        # chip_broadened, chip_shift_z: Iter1 and Iter2
        "detector == 'MVTX' and layer == 0 and stave == 2 and chip == 5":
            "Iter0 differs",
        "detector == 'MVTX' and layer == 2 and stave == 10 and chip == 3 "
        "and coord == 'z'": "Iter0 differs",
        # half_layer_shift_z: Iter2 only
        "detector == 'MVTX' and layer == 2 and stave < 10 and coord == 'z'":
            "Iter2 differs",
        # low_stats_ladder: 5 entries in every input, never comparable
        "detector == 'INTT' and layer == 3 and stave == 3": "undetermined",
        # sub_threshold_shift: significant but below the minimum shift
        "detector == 'MVTX' and layer == 2 and stave == 7 and chip == 0 "
        "and coord == 'rphi'": "unchanged",
    }
    for query, attribution in expected.items():
        assert attributions(table, query) == {attribution}, query
    report = next(tmp_path.glob("cross_*.md")).read_text()
    assert "| Iter1 differs | MVTX | 1 | 4 | rphi | 9 | 0-8 |" in report


def test_missing_ladder_is_undetermined_without_entries(three_pairs, tmp_path):
    table, _ = cross(three_pairs, tmp_path, "--ignore-entries")
    assert attributions(
        table, "detector == 'INTT' and layer == 5 and stave == 9"
    ) == {"undetermined"}
    assert attributions(
        table, "detector == 'MVTX' and layer == 1 and stave == 4 "
               "and coord == 'rphi'") == {"Iter1 differs"}


def unordered(attribution: str) -> str:
    """'only Iter2_vs_Iter1' -> 'only Iter1_vs_Iter2': an 'only' pair is
    named as in its flags file, so its orientation follows the input."""
    if attribution.startswith("only "):
        return "only " + "_vs_".join(sorted(attribution[5:].split("_vs_")))
    return attribution


def test_file_order_and_orientation_do_not_matter(three_pairs, tmp_path):
    first, _ = cross(three_pairs, tmp_path / "first")
    second, _ = cross(three_pairs, tmp_path / "second",
                      order=("Iter2_vs_Iter1", "Iter0_vs_Iter2",
                             "Iter0_vs_Iter1"))
    keys = ["detector", "layer", "stave", "chip", "coord"]
    merged = first[keys + ["attribution"]].merge(
        second[keys + ["attribution"]], on=keys, suffixes=("_1", "_2"))
    assert len(merged) == len(first) == len(second)
    assert (merged["attribution_1"].map(unordered)
            == merged["attribution_2"].map(unordered)).all()


def test_refuses_a_missing_pair(three_pairs, tmp_path):
    result = run_module("stdiag.cross_pairs",
                        str(three_pairs["Iter0_vs_Iter1"]),
                        str(three_pairs["Iter0_vs_Iter2"]),
                        str(three_pairs["Iter0_vs_Iter1"]),
                        "--out-dir", str(tmp_path), check=False)
    assert result.returncode != 0
    assert "each once" in result.stderr
    assert not list(tmp_path.glob("cross_*"))


def test_warns_when_an_input_differs_between_its_pairs(three_pairs, tmp_path):
    """Iter1's fit values in Iter0_vs_Iter1 must equal those in
    Iter1_vs_Iter2; a changed value means two different CSVs were used."""
    changed = pd.read_csv(three_pairs["Iter0_vs_Iter1"])
    changed.loc[0, "mu_2_mm"] += 0.001
    path = tmp_path / "flags_Iter0_vs_Iter1.csv"
    changed.to_csv(path, index=False)
    stdout = run_module("stdiag.cross_pairs", str(path),
                        str(three_pairs["Iter0_vs_Iter2"]),
                        str(three_pairs["Iter1_vs_Iter2"]),
                        "--out-dir", str(tmp_path / "out"))
    assert "Iter1: 1 of" in stdout
    # The copy has no summary JSON next to it, so its criteria are unchecked.
    assert "could not be checked" in stdout
