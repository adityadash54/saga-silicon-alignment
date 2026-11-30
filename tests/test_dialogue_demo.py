"""Dialogue demo: the tables flag only the injected stave, and the injected
change lands where the coresoftware expert searches (no AI, no
coresoftware checkout needed)."""

from __future__ import annotations

import pandas as pd
import pytest

from stdiag.coresoftware_expert import TRACE_SCOPE
from synthetic.dialogue_demo import inject_change
from synthetic.dialogue_demo.make_demo_tables import INJECTIONS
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
