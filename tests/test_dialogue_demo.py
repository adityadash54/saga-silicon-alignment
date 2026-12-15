"""Dialogue demo: the tables flag only the injected stave, and the injected
change lands where the coresoftware expert searches (no AI, no
coresoftware checkout needed)."""

from __future__ import annotations

import pandas as pd
import pytest

from stdiag.coresoftware_expert import TRACE_SCOPE
from synthetic.dialogue_demo import inject_change
from synthetic.dialogue_demo.make_demo_tables import INJECTIONS, pcut_scales
from tests.conftest import run_module


def test_only_injected_stave_is_flagged(tmp_path):
    run_module("synthetic.dialogue_demo.make_demo_tables",
               "--out-dir", str(tmp_path))
    run_module("stdiag.compare_runs", str(tmp_path / "residual_fits_Iter0.csv"),
               str(tmp_path / "residual_fits_Iter1.csv"),
               "--out-dir", str(tmp_path / "run"))
    flags = pd.read_csv(next((tmp_path / "run").glob("flags_*.csv")))
    flagged = flags[flags["flagged"]]
    (injection,) = INJECTIONS
    assert set(flagged["detector"]) == {injection["detector"]}
    assert set(flagged["layer"]) == {injection["layer"]}
    assert set(flagged["stave"]) == set(injection["staves"])
    assert set(flagged["coord"]) == {injection["coord"]}
    assert sorted(flagged["chip"]) == list(range(9))
    assert flagged["reason"].str.startswith("mean shift").all()


def test_target_is_in_expert_scope():
    scope = [entry for entries in TRACE_SCOPE.values()
             for entry, _ in entries]
    assert any(inject_change.TARGET == entry
               or inject_change.TARGET.startswith(entry + "/")
               for entry in scope)


# A stand-in file with only the lines inject_change.py looks for.
STAND_IN = "\n".join([
    inject_change.INCLUDE_AFTER,
    "  case TrkrDefs::inttId:",
    "      " + inject_change.SURFACE_LINE,  # not the MVTX case: skipped
    "  case " + inject_change.CASE_MARKER + ":",
    "      " + inject_change.SURFACE_LINE,
    "      next_line();",
    ""])


def test_inject_places_lines_in_mvtx_case():
    lines = inject_change.inject(STAND_IN).splitlines()
    assert lines[1] == inject_change.INCLUDE.strip()
    mvtx = lines.index("  case " + inject_change.CASE_MARKER + ":")
    assert lines[mvtx + 1].strip() == inject_change.SURFACE_LINE
    block = "\n".join(lines[mvtx + 2:mvtx + 7])
    assert (f"getLayer(hitsetkey) == {inject_change.LAYER} && "
            f"MvtxDefs::getStaveId(hitsetkey) == {inject_change.STAVE}"
            in block)
    assert "millepedeTranslation(2) += 0.010" in block
    assert lines[-1] == "      next_line();"
    # The INTT surface lookup before the MVTX case is left alone.
    assert "getLayer" not in "\n".join(lines[:mvtx])


def test_inject_refuses_unknown_file():
    with pytest.raises(inject_change.InjectError):
        inject_change.inject("int main() {}\n")


# --- pcut case -------------------------------------------------------------

def in_scope(path: str) -> bool:
    return any(path == entry or path.startswith(entry + "/")
               for entries in TRACE_SCOPE.values() for entry, _ in entries)


def test_pcut_commits_land_in_and_out_of_scope():
    decoy, bug, outside = inject_change.CASES["pcut"]
    assert in_scope(decoy.path) and in_scope(bug.path)
    assert bug.path.startswith(TRACE_SCOPE["tier 1"][0][0] + "/")
    assert not in_scope(outside.path)


def test_pcut_edits_replace_only_their_anchor_line():
    for commit, anchor, new in (
            (0, inject_change.FIELD_ANCHOR, inject_change.FIELD_NEW),
            (1, inject_change.CUT_ANCHOR, inject_change.CUT_NEW),
            (2, inject_change.TPC_ANCHOR, inject_change.TPC_NEW)):
        text = f"before();\n    {anchor}\nafter();\n"
        edited = inject_change.CASES["pcut"][commit].edit(text)
        assert edited == f"before();\n    {new}\nafter();\n"


@pytest.mark.parametrize("text", ["nothing here\n",
                                  inject_change.CUT_ANCHOR + "\n" * 2
                                  + inject_change.CUT_ANCHOR + "\n"])
def test_pcut_edit_refuses_missing_or_repeated_anchor(text):
    with pytest.raises(inject_change.InjectError):
        inject_change.CASES["pcut"][1].edit(text)


def test_pcut_tables_show_the_p_cut_signature(tmp_path):
    run_module("synthetic.dialogue_demo.make_demo_tables", "--case", "pcut",
               "--out-dir", str(tmp_path))
    run_module("stdiag.compare_runs", str(tmp_path / "residual_fits_Iter0.csv"),
               str(tmp_path / "residual_fits_Iter1.csv"),
               "--out-dir", str(tmp_path / "run"))
    flags = pd.read_csv(next((tmp_path / "run").glob("flags_*.csv")))
    assert not flags["flag_mean"].any()
    assert flags["flag_entries"].all() and (flags["entries_rel"] > 0.3).all()
    intt_z = flags[(flags["detector"] == "INTT") & (flags["coord"] == "z")]
    assert not intt_z["flag_width"].any()
    # Width flags follow the toy model's width change: with the 20% cut
    # (significance > 3) a chip widened by 25% or more is flagged, one
    # widened by less than 15% is not.
    chips = flags[flags["chip"] >= 0]
    model = pd.Series([pcut_scales()[(detector, layer, chip)][1][coord]
                       for detector, layer, chip, coord in zip(
                           chips["detector"], chips["layer"], chips["chip"],
                           chips["coord"])], index=chips.index)
    assert chips.loc[model >= 1.25, "flag_width"].mean() > 0.95
    assert not chips.loc[model < 1.15, "flag_width"].any()
    # INTT: the outer sensors (largest |z|) gain more tracks than the inner.
    intt = flags[flags["detector"] == "INTT"]
    outer = intt[intt["chip"].isin([0, 3])]["entries_rel"].median()
    inner = intt[intt["chip"].isin([1, 2])]["entries_rel"].median()
    assert outer > inner + 0.5
